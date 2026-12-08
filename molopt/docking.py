"""AutoDock Vina 3D protein-ligand docking engine for MolOpt-Agent (B1).

Features:
- Pure-Python RDKit 3D conformer generation (ETKDGv3 + MMFF94) + PDBQT export
  (uses `meeko` when installed for full rotatable-bond torsion trees, with a
  clean RDKit fallback so unit tests and offline environments work seamlessly).
- Invokes native AutoDock Vina CLI (`bin/vina` or `vina` on PATH) in isolated
  temp directories with strict timeouts (zero GIL contention, true multi-core
  concurrency when awaited via `asyncio.to_thread`).
- Thread-safe in-memory result cache keyed by `(target_name, canonical_smiles)`
  so repeated candidates across GRPO groups or reward scoring return in < 0.1ms.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import AllChem, rdPartialCharges

from molopt.chemistry import parse_mol

_VINA_RESULT_RE = re.compile(r"^\s*1\s+(-?\d+\.\d+)\s+", re.MULTILINE)
_REMARK_RESULT_RE = re.compile(r"REMARK VINA RESULT:\s+(-?\d+\.\d+)")


@dataclass(frozen=True)
class DockingTargetConfig:
    """Receptor PDBQT + 3D binding-pocket box specification."""

    name: str
    pdb_id: str
    receptor_pdbqt: Path
    receptor_pdb: Path | None
    center: tuple[float, float, float]
    size: tuple[float, float, float]
    exhaustiveness: int = 4
    cpu_per_dock: int = 2
    timeout_seconds: int = 25
    description: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "DockingTargetConfig":
        cfg_path = Path(path)
        if cfg_path.is_dir():
            cfg_path = cfg_path / "target.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Docking target config not found: {cfg_path}. "
                "Run `uv run python scripts/setup_docking_target.py` first."
            )
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        base = cfg_path.parent
        rec_pdbqt = Path(data["receptor_pdbqt"])
        if not rec_pdbqt.is_absolute():
            rec_pdbqt = (base / rec_pdbqt).resolve()
        rec_pdb_raw = data.get("receptor_pdb")
        rec_pdb: Path | None = None
        if rec_pdb_raw:
            p = Path(rec_pdb_raw)
            rec_pdb = p if p.is_absolute() else (base / p).resolve()

        center = tuple(float(x) for x in data["center"])
        size = tuple(float(x) for x in data["size"])
        assert len(center) == 3 and len(size) == 3
        return cls(
            name=str(data["name"]),
            pdb_id=str(data.get("pdb_id", "")),
            receptor_pdbqt=rec_pdbqt,
            receptor_pdb=rec_pdb,
            center=(center[0], center[1], center[2]),
            size=(size[0], size[1], size[2]),
            exhaustiveness=int(data.get("exhaustiveness", 4)),
            cpu_per_dock=int(data.get("cpu_per_dock", 2)),
            timeout_seconds=int(data.get("timeout_seconds", 25)),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class DockingResult:
    """Outcome of 3D protein-ligand docking for one SMILES string."""

    valid: bool
    target_name: str
    canonical_smiles: str | None = None
    affinity_kcal: float | None = None
    ligand_efficiency: float | None = None
    heavy_atoms: int | None = None
    docked_pdbqt: str | None = None
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None

    def to_dict(self, include_pose: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_pose:
            data.pop("docked_pdbqt", None)
        return data


def find_vina_binary(explicit_path: str | Path | None = None) -> Path | None:
    """Locate the AutoDock Vina executable (`explicit`, `./bin/vina`, or `PATH`)."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    env_bin = os.environ.get("MOLOPT_VINA_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(Path("bin/vina"))
    candidates.append(Path(__file__).resolve().parent.parent / "bin" / "vina")

    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand.resolve()

    which_path = shutil.which("vina")
    if which_path:
        return Path(which_path).resolve()
    return None


def _ad4_atom_type(atom: Chem.Atom) -> str:
    """Assign AutoDock4/Vina atom type for rigid PDBQT fallback & receptor prep."""
    sym = atom.GetSymbol()
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "H":
        neighbors = atom.GetNeighbors()
        if neighbors and neighbors[0].GetSymbol() in ("N", "O", "S"):
            return "HD"
        return "H"
    if sym == "O":
        return "OA"
    if sym == "N":
        # sp2/aromatic or lone-pair acceptors vs protonated quaternary N
        if atom.GetFormalCharge() <= 0 and atom.GetTotalNumHs() < 3:
            return "NA"
        return "N"
    if sym == "S":
        return "SA" if atom.GetTotalNumHs() == 0 else "S"
    if sym in ("F", "Cl", "Br", "I", "P"):
        return sym
    return sym


def smiles_to_3d_mol(smiles: str, seed: int = 42) -> tuple[Chem.Mol | None, str | None]:
    """Generate a single sanitized 3D conformer with explicit Hs (ETKDGv3 + MMFF94)."""
    mol, err = parse_mol(smiles)
    if mol is None or err is not None:
        return None, err

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        # Fallback with random coords for strained polycyclic rings
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        return None, "RDKit 3D conformer embedding (ETKDGv3) failed."

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    return mol_h, None


def mol_to_ligand_pdbqt(mol_h: Chem.Mol) -> tuple[str | None, str | None]:
    """Convert an RDKit 3D molecule (with explicit Hs) to AutoDock Vina ligand PDBQT.

    Prefers `meeko` (official Scripps Scripps/Vina torsion-tree builder) and falls back
    to a rigid PDBQT writer if `meeko` is unavailable.
    """
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy  # type: ignore[import-not-found]

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol_h)
        if not mol_setups:
            return None, "Meeko produced no ligand setups."
        pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
        if not is_ok or not pdbqt_str:
            return None, f"Meeko PDBQT export failed: {err_msg}"
        return str(pdbqt_str), None
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        return None, f"Meeko preparation failed: {exc}"

    # Pure-RDKit rigid ligand PDBQT fallback (keeps polar Hs only, AutoDock4 atom types)
    try:
        rdPartialCharges.ComputeGasteigerCharges(mol_h)
    except Exception:  # noqa: BLE001
        pass

    conf = mol_h.GetConformer()
    lines = ["ROOT"]
    serial = 1
    for atom in mol_h.GetAtoms():
        ad_type = _ad4_atom_type(atom)
        if atom.GetSymbol() == "H" and ad_type != "HD":
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        try:
            charge = float(atom.GetProp("_GasteigerCharge"))
            if charge != charge:  # NaN guard
                charge = 0.0
        except Exception:  # noqa: BLE001
            charge = 0.0
        name = f"{atom.GetSymbol()}{serial % 100}"[:4]
        lines.append(
            f"ATOM  {serial:5d} {name:<4s} LIG A   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {charge:+6.3f} {ad_type:<2s}"
        )
        serial += 1
    lines.append("ENDROOT")
    lines.append("TORSDOF 0")
    return "\n".join(lines) + "\n", None


def parse_vina_affinity(stdout_text: str, out_pdbqt_text: str | None = None) -> float | None:
    """Extract best binding affinity (kcal/mol) from Vina output PDBQT or stdout."""
    if out_pdbqt_text:
        m = _REMARK_RESULT_RE.search(out_pdbqt_text)
        if m:
            return float(m.group(1))
    m2 = _VINA_RESULT_RE.search(stdout_text)
    if m2:
        return float(m2.group(1))
    return None


class VinaDockingEngine:
    """Thread-safe, cached AutoDock Vina docking engine for one target protein pocket."""

    def __init__(
        self,
        target: DockingTargetConfig,
        *,
        vina_binary: str | Path | None = None,
        exhaustiveness: int | None = None,
        cpu_per_dock: int | None = None,
        timeout_seconds: int | None = None,
    ) -> None:
        self.target = target
        self.vina_binary = find_vina_binary(vina_binary)
        self.exhaustiveness = exhaustiveness if exhaustiveness is not None else target.exhaustiveness
        self.cpu_per_dock = cpu_per_dock if cpu_per_dock is not None else target.cpu_per_dock
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else target.timeout_seconds
        self._cache: dict[str, DockingResult] = {}
        self._lock = threading.Lock()

    def dock_smiles(self, smiles: str) -> DockingResult:
        """Dock a SMILES string into the configured protein pocket (cached by canonical SMILES)."""
        t0 = time.perf_counter()
        mol, err = parse_mol(smiles)
        if mol is None or err is not None:
            return DockingResult(
                valid=False,
                target_name=self.target.name,
                error=err or "Invalid SMILES.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        heavy_atoms = int(mol.GetNumHeavyAtoms())

        with self._lock:
            cached = self._cache.get(canonical)
        if cached is not None:
            return DockingResult(
                valid=cached.valid,
                target_name=cached.target_name,
                canonical_smiles=cached.canonical_smiles,
                affinity_kcal=cached.affinity_kcal,
                ligand_efficiency=cached.ligand_efficiency,
                heavy_atoms=cached.heavy_atoms,
                docked_pdbqt=cached.docked_pdbqt,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                cached=True,
                error=cached.error,
            )

        if self.vina_binary is None:
            return DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=(
                    "AutoDock Vina binary not found. Run `uv run python scripts/setup_docking_target.py` "
                    "or install `vina` on PATH."
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        if not self.target.receptor_pdbqt.exists():
            return DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=f"Receptor PDBQT not found: {self.target.receptor_pdbqt}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        mol_h, err_3d = smiles_to_3d_mol(canonical)
        if mol_h is None or err_3d is not None:
            res = DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=err_3d or "3D conformer generation failed.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            with self._lock:
                self._cache[canonical] = res
            return res

        lig_pdbqt, err_pdbqt = mol_to_ligand_pdbqt(mol_h)
        if lig_pdbqt is None or err_pdbqt is not None:
            res = DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=err_pdbqt or "Ligand PDBQT conversion failed.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            with self._lock:
                self._cache[canonical] = res
            return res

        try:
            with tempfile.TemporaryDirectory(prefix="molopt_vina_") as tmp_dir:
                tmp = Path(tmp_dir)
                lig_path = tmp / "ligand.pdbqt"
                out_path = tmp / "out.pdbqt"
                lig_path.write_text(lig_pdbqt, encoding="utf-8")

                cx, cy, cz = self.target.center
                sx, sy, sz = self.target.size
                cmd = [
                    str(self.vina_binary),
                    "--receptor",
                    str(self.target.receptor_pdbqt),
                    "--ligand",
                    str(lig_path),
                    "--center_x",
                    f"{cx:.3f}",
                    "--center_y",
                    f"{cy:.3f}",
                    "--center_z",
                    f"{cz:.3f}",
                    "--size_x",
                    f"{sx:.2f}",
                    "--size_y",
                    f"{sy:.2f}",
                    "--size_z",
                    f"{sz:.2f}",
                    "--exhaustiveness",
                    str(self.exhaustiveness),
                    "--num_modes",
                    "1",
                    "--cpu",
                    str(self.cpu_per_dock),
                    "--seed",
                    "42",
                    "--out",
                    str(out_path),
                ]
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
                out_pdbqt = out_path.read_text(encoding="utf-8") if out_path.exists() else None
                affinity = parse_vina_affinity(proc.stdout, out_pdbqt)
                if proc.returncode != 0 or affinity is None:
                    stderr_snippet = (proc.stderr or proc.stdout or "").strip()[-240:]
                    res = DockingResult(
                        valid=False,
                        target_name=self.target.name,
                        canonical_smiles=canonical,
                        heavy_atoms=heavy_atoms,
                        error=f"AutoDock Vina failed (code={proc.returncode}): {stderr_snippet}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                else:
                    le = round(-affinity / max(heavy_atoms, 1), 4)
                    res = DockingResult(
                        valid=True,
                        target_name=self.target.name,
                        canonical_smiles=canonical,
                        affinity_kcal=round(affinity, 3),
                        ligand_efficiency=le,
                        heavy_atoms=heavy_atoms,
                        docked_pdbqt=out_pdbqt,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
        except subprocess.TimeoutExpired:
            res = DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=f"AutoDock Vina timed out after {self.timeout_seconds}s.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:  # noqa: BLE001
            res = DockingResult(
                valid=False,
                target_name=self.target.name,
                canonical_smiles=canonical,
                heavy_atoms=heavy_atoms,
                error=f"Docking execution error: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        with self._lock:
            self._cache[canonical] = res
        return res


_ENGINE_REGISTRY_LOCK = threading.Lock()
_ENGINE_REGISTRY: dict[str, VinaDockingEngine] = {}


def get_docking_engine(
    target_path: str | Path,
    *,
    vina_binary: str | Path | None = None,
    exhaustiveness: int | None = None,
    cpu_per_dock: int | None = None,
) -> VinaDockingEngine:
    """Return a shared cached `VinaDockingEngine` instance for `target_path`."""
    resolved = str(Path(target_path).resolve())
    cache_key = f"{resolved}|e={exhaustiveness}|c={cpu_per_dock}"
    with _ENGINE_REGISTRY_LOCK:
        if cache_key not in _ENGINE_REGISTRY:
            target = DockingTargetConfig.from_json(resolved)
            _ENGINE_REGISTRY[cache_key] = VinaDockingEngine(
                target,
                vina_binary=vina_binary,
                exhaustiveness=exhaustiveness,
                cpu_per_dock=cpu_per_dock,
            )
        return _ENGINE_REGISTRY[cache_key]
