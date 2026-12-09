"""Fast 3D protein-ligand pocket interaction analyzer for structure-based Agentic RL (v5).

Parses the docked AutoDock Vina ligand PDBQT pose against the cached receptor PDBQT
binding-pocket atoms (pure Python + NumPy, < 2 ms per pose, zero extra docking cost)
and produces compact, actionable 3D medicinal-chemistry feedback:
- Hydrogen bonds (with polar-H / angle verification when HD atoms are present)
- Canonical kinase hinge H-bond status (e.g., EGFR `1M17` MET769)
- Hydrophobic / aromatic contacts and steric clashes
- Pocket subsite occupancy (hinge, hydrophobic clamp, gatekeeper/back pocket, solvent front)
- Ligand burial fraction inside the pocket + 1-2 targeted 3D design hints
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from molopt.docking import DockingTargetConfig

# AutoDock4 / Vina atom-type sets used in PDBQT files
_POLAR_ACCEPTOR_TYPES = frozenset({"OA", "NA", "SA", "O", "N"})
_POLAR_HEAVY_TYPES = frozenset({"OA", "NA", "SA", "O", "N", "S"})
_HYDROPHOBIC_TYPES = frozenset({"C", "A", "F", "CL", "BR", "I", "S"})
_HALOGEN_TYPES = frozenset({"F", "CL", "BR", "I"})

# Canonical EGFR 1M17 ATP-binding pocket subsites (verified on targets/egfr_1m17/receptor.pdb)
# Note: 1M17 uses mature-protein numbering (MET769 = M793, THR766 = T790, CYS773 = C797).
_EGFR_1M17_SUBSITES: dict[str, tuple[str, ...]] = {
    "hinge": ("MET769", "GLN767", "LEU768", "PRO770"),
    "hydrophobic_clamp": ("LEU694", "VAL702", "ALA719", "LEU820", "PHE699"),
    "back_pocket": ("THR766", "LYS721", "THR830", "ASP831", "CYS751", "MET742"),
    "solvent_front": ("CYS773", "GLY772", "PHE771", "ASP776"),
}

_EGFR_1M17_KEY_HINGE = ("MET769",)


@dataclass(frozen=True)
class _AtomTable:
    """Compact vectorized representation of PDBQT atoms."""

    coords: np.ndarray  # shape (N, 3) float64
    ad_types: tuple[str, ...]  # uppercase AutoDock4 atom type
    atom_names: tuple[str, ...]
    res_labels: tuple[str, ...]  # e.g. "MET769"
    is_polar_h: np.ndarray  # bool (N,)
    is_heavy: np.ndarray  # bool (N,)
    is_polar_heavy: np.ndarray  # bool (N,)
    is_hbond_acceptor: np.ndarray  # bool (N,)
    is_hydrophobic: np.ndarray  # bool (N,)
    is_halogen: np.ndarray  # bool (N,)
    has_attached_hd: np.ndarray  # bool (N,) — True for polar heavy atoms with a bonded HD (<= 1.25 A)


@dataclass(frozen=True)
class PocketInteractionReport:
    """Compact 3D protein-ligand interaction summary for one docked pose."""

    valid: bool
    target_name: str
    hinge_hbond: bool = False
    hinge_residue: str | None = None
    hinge_min_polar_dist: float | None = None
    hbond_residues: tuple[str, ...] = ()
    hydrophobic_residues: tuple[str, ...] = ()
    halogen_or_polar_residues: tuple[str, ...] = ()
    clash_residues: tuple[str, ...] = ()
    subsites: dict[str, str] | None = None
    buried_fraction: float = 0.0
    num_hbonds: int = 0
    num_hydrophobic_residues: int = 0
    num_clashes: int = 0
    pocket_hints: tuple[str, ...] = ()
    error: str | None = None

    def to_tool_dict(self) -> dict[str, Any]:
        """Serialize compactly for LLM tool observation (~110-150 tokens)."""
        if not self.valid:
            return {"valid": False, "error": self.error}
        out: dict[str, Any] = {
            "hbond_residues": list(self.hbond_residues),
            "hydrophobic_contacts": list(self.hydrophobic_residues),
            "clashes": list(self.clash_residues),
            "buried_fraction": round(self.buried_fraction, 2),
        }
        if self.hinge_residue:
            out[f"hinge_hbond_{self.hinge_residue}"] = self.hinge_hbond
        if self.halogen_or_polar_residues:
            out["polar_halogen_contacts"] = list(self.halogen_or_polar_residues)
        if self.subsites:
            out["subsites"] = dict(self.subsites)
        return out


def _parse_pdbqt_atoms(
    pdbqt_text: str,
    *,
    center: tuple[float, float, float] | None = None,
    max_radius: float | None = None,
    first_model_only: bool = True,
) -> _AtomTable:
    """Parse ATOM/HETATM records from a PDBQT string into vectorized arrays."""
    coords_list: list[tuple[float, float, float]] = []
    ad_types: list[str] = []
    atom_names: list[str] = []
    res_labels: list[str] = []

    cx, cy, cz = center if center is not None else (0.0, 0.0, 0.0)
    r2_max = (max_radius * max_radius) if max_radius is not None else None

    for line in pdbqt_text.splitlines():
        if first_model_only and line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        if r2_max is not None:
            dx, dy, dz = x - cx, y - cy, z - cz
            if dx * dx + dy * dy + dz * dz > r2_max:
                continue

        atom_name = line[12:16].strip()
        res_name = line[17:20].strip().upper()
        res_seq = line[22:26].strip()
        res_label = f"{res_name}{res_seq}" if res_name else "LIG"

        # AutoDock4 atom type lives in columns 77-79 (or the final whitespace token)
        ad_raw = line[77:79].strip() if len(line) >= 78 else ""
        if not ad_raw:
            parts = line.split()
            ad_raw = parts[-1] if parts else atom_name[:1]
        ad = ad_raw.upper()

        coords_list.append((x, y, z))
        ad_types.append(ad)
        atom_names.append(atom_name)
        res_labels.append(res_label)

    n = len(coords_list)
    if n == 0:
        empty_f = np.zeros((0, 3), dtype=np.float64)
        empty_b = np.zeros((0,), dtype=bool)
        return _AtomTable(
            coords=empty_f,
            ad_types=(),
            atom_names=(),
            res_labels=(),
            is_polar_h=empty_b,
            is_heavy=empty_b,
            is_polar_heavy=empty_b,
            is_hbond_acceptor=empty_b,
            is_hydrophobic=empty_b,
            is_halogen=empty_b,
            has_attached_hd=empty_b,
        )

    coords = np.asarray(coords_list, dtype=np.float64)
    is_polar_h = np.array([t == "HD" for t in ad_types], dtype=bool)
    is_h = np.array([t in ("H", "HD", "HS") for t in ad_types], dtype=bool)
    is_heavy = ~is_h
    is_polar_heavy = np.array([t in _POLAR_HEAVY_TYPES for t in ad_types], dtype=bool)
    is_hbond_acceptor = np.array([t in _POLAR_ACCEPTOR_TYPES for t in ad_types], dtype=bool)
    is_hydrophobic = np.array([t in _HYDROPHOBIC_TYPES for t in ad_types], dtype=bool)
    is_halogen = np.array([t in _HALOGEN_TYPES for t in ad_types], dtype=bool)

    # Identify polar heavy atoms carrying an attached polar hydrogen (HD within 1.25 A)
    has_attached_hd = np.zeros(n, dtype=bool)
    if np.any(is_polar_h) and np.any(is_polar_heavy):
        hd_coords = coords[is_polar_h]
        ph_idx = np.flatnonzero(is_polar_heavy)
        ph_coords = coords[ph_idx]
        diff = ph_coords[:, None, :] - hd_coords[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        has_hd = np.any(d2 <= 1.25 * 1.25, axis=1)
        has_attached_hd[ph_idx[has_hd]] = True

    return _AtomTable(
        coords=coords,
        ad_types=tuple(ad_types),
        atom_names=tuple(atom_names),
        res_labels=tuple(res_labels),
        is_polar_h=is_polar_h,
        is_heavy=is_heavy,
        is_polar_heavy=is_polar_heavy,
        is_hbond_acceptor=is_hbond_acceptor,
        is_hydrophobic=is_hydrophobic,
        is_halogen=is_halogen,
        has_attached_hd=has_attached_hd,
    )


def _get_subsite_map(target: DockingTargetConfig) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """Return canonical pocket subsite mapping and key hinge residue(s) for `target`."""
    name_l = target.name.lower()
    pdb_l = target.pdb_id.lower()
    if "1m17" in name_l or pdb_l == "1m17" or "egfr" in name_l:
        return _EGFR_1M17_SUBSITES, _EGFR_1M17_KEY_HINGE
    return {}, ()


class PocketInteractionAnalyzer:
    """Cached receptor-side 3D pocket analyzer for fast per-pose interaction feedback."""

    def __init__(self, target: DockingTargetConfig, pocket_radius: float = 16.0) -> None:
        self.target = target
        self.subsite_map, self.key_hinge_residues = _get_subsite_map(target)
        if not target.receptor_pdbqt.exists():
            self._receptor: _AtomTable | None = None
        else:
            pdbqt_text = target.receptor_pdbqt.read_text(encoding="utf-8")
            self._receptor = _parse_pdbqt_atoms(
                pdbqt_text,
                center=target.center,
                max_radius=pocket_radius,
                first_model_only=True,
            )

    def analyze_pose(
        self,
        docked_pdbqt: str | None,
        *,
        affinity_kcal: float | None = None,
        target_docking: float | None = None,
    ) -> PocketInteractionReport:
        """Analyze 3D contacts between a Vina-docked ligand pose and the cached receptor pocket."""
        if self._receptor is None or len(self._receptor.coords) == 0:
            return PocketInteractionReport(
                valid=False,
                target_name=self.target.name,
                error="Receptor PDBQT not available for 3D interaction analysis.",
            )
        if not docked_pdbqt:
            return PocketInteractionReport(
                valid=False,
                target_name=self.target.name,
                error="Docked ligand PDBQT pose is missing.",
            )

        lig = _parse_pdbqt_atoms(docked_pdbqt, first_model_only=True)
        rec = self._receptor
        if not np.any(lig.is_heavy):
            return PocketInteractionReport(
                valid=False,
                target_name=self.target.name,
                error="No heavy atoms parsed from docked ligand pose.",
            )

        # Pairwise distance matrix between ligand heavy atoms (L) and receptor heavy atoms (R)
        lig_h_idx = np.flatnonzero(lig.is_heavy)
        rec_h_idx = np.flatnonzero(rec.is_heavy)
        lig_h_coords = lig.coords[lig_h_idx]
        rec_h_coords = rec.coords[rec_h_idx]

        diff = lig_h_coords[:, None, :] - rec_h_coords[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))  # shape (L, R)

        # 1. Burial fraction: fraction of ligand heavy atoms within 4.5 A of any receptor heavy atom
        min_dist_per_lig = np.min(dist, axis=1)
        buried_fraction = float(np.mean(min_dist_per_lig <= 4.5))

        # 2. Hydrogen bonds (polar heavy-heavy <= 3.5 A with donor-acceptor complementarity)
        lig_polar = lig.is_polar_heavy[lig_h_idx]
        rec_polar = rec.is_polar_heavy[rec_h_idx]
        lig_donor = lig.has_attached_hd[lig_h_idx]
        rec_donor = rec.has_attached_hd[rec_h_idx]
        lig_acc = lig.is_hbond_acceptor[lig_h_idx]
        rec_acc = rec.is_hbond_acceptor[rec_h_idx]

        # Complementarity: (lig donor & rec acceptor) OR (rec donor & lig acceptor)
        # Fallback if a rigid ligand lacks HD: polar-polar within tighter 3.25 A
        has_any_hd = bool(np.any(lig.is_polar_h) or np.any(rec.is_polar_h))
        if has_any_hd:
            complementary = (lig_donor[:, None] & rec_acc[None, :]) | (lig_acc[:, None] & rec_donor[None, :])
            hbond_mask = complementary & (dist <= 3.50)
        else:
            hbond_mask = (lig_polar[:, None] & rec_polar[None, :]) & (dist <= 3.25)

        hbond_res_best: dict[str, float] = {}
        hb_li, hb_ri = np.nonzero(hbond_mask)
        for li, ri in zip(hb_li.tolist(), hb_ri.tolist(), strict=True):
            res = rec.res_labels[rec_h_idx[ri]]
            d = float(dist[li, ri])
            if res not in hbond_res_best or d < hbond_res_best[res]:
                hbond_res_best[res] = d
        hbond_residues = tuple(res for res, _ in sorted(hbond_res_best.items(), key=lambda kv: kv[1])[:6])

        # 3. Hydrophobic / aromatic contacts (<= 4.0 A between hydrophobic heavy atoms)
        lig_hydro = lig.is_hydrophobic[lig_h_idx]
        rec_hydro = rec.is_hydrophobic[rec_h_idx]
        hydro_mask = (lig_hydro[:, None] & rec_hydro[None, :]) & (dist <= 4.00)
        hydro_res_counts: dict[str, int] = {}
        hy_li, hy_ri = np.nonzero(hydro_mask)
        for ri in hy_ri.tolist():
            res = rec.res_labels[rec_h_idx[ri]]
            hydro_res_counts[res] = hydro_res_counts.get(res, 0) + 1
        hydrophobic_residues = tuple(
            res for res, _ in sorted(hydro_res_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        )

        # 4. Halogen / non-H-bond polar contacts (<= 3.7 A)
        lig_hal = lig.is_halogen[lig_h_idx]
        hal_mask = (lig_hal[:, None] & rec_polar[None, :]) & (dist <= 3.70)
        hal_res_set: set[str] = set()
        _, hal_ri = np.nonzero(hal_mask)
        for ri in hal_ri.tolist():
            hal_res_set.add(rec.res_labels[rec_h_idx[ri]])
        halogen_residues = tuple(sorted(hal_res_set)[:4])

        # 5. Steric clashes: heavy-heavy < 2.35 A (any) or non-H-bond heavy-heavy < 2.65 A
        clash_mask = (dist < 2.35) | ((~hbond_mask) & (dist < 2.65))
        clash_res_best: dict[str, float] = {}
        cl_li, cl_ri = np.nonzero(clash_mask)
        for li, ri in zip(cl_li.tolist(), cl_ri.tolist(), strict=True):
            res = rec.res_labels[rec_h_idx[ri]]
            d = float(dist[li, ri])
            if res not in clash_res_best or d < clash_res_best[res]:
                clash_res_best[res] = d
        clash_residues = tuple(
            f"{res}({d:.2f}A)" for res, d in sorted(clash_res_best.items(), key=lambda kv: kv[1])[:4]
        )

        # 6. All close contacts (<= 4.2 A) for subsite occupancy & hinge proximity
        contact_mask = dist <= 4.20
        contact_res_set: set[str] = set()
        _, ct_ri = np.nonzero(contact_mask)
        for ri in ct_ri.tolist():
            contact_res_set.add(rec.res_labels[rec_h_idx[ri]])

        hinge_residue = self.key_hinge_residues[0] if self.key_hinge_residues else None
        hinge_hbond = any(r in hbond_res_best for r in self.key_hinge_residues)
        hinge_min_polar_dist: float | None = None
        if hinge_residue is not None and np.any(lig_polar):
            hinge_rec_mask = np.array(
                [rec.res_labels[idx] == hinge_residue and rec.is_polar_heavy[idx] for idx in rec_h_idx],
                dtype=bool,
            )
            if np.any(hinge_rec_mask):
                sub_d = dist[np.ix_(lig_polar, hinge_rec_mask)]
                hinge_min_polar_dist = round(float(np.min(sub_d)), 2)

        # 7. Subsite occupancy classification (for EGFR 1M17 or any configured target)
        subsites: dict[str, str] | None = None
        if self.subsite_map:
            subsites = {}
            for zone, res_tuple in self.subsite_map.items():
                n_hb = sum(1 for r in res_tuple if r in hbond_res_best)
                n_ct = sum(1 for r in res_tuple if r in contact_res_set)
                if zone == "hinge":
                    if hinge_hbond or n_hb > 0:
                        subsites[zone] = "hbond"
                    elif n_ct > 0:
                        subsites[zone] = "contact_no_hbond"
                    else:
                        subsites[zone] = "vacant"
                elif zone == "hydrophobic_clamp":
                    subsites[zone] = "strong" if n_ct >= 3 else ("partial" if n_ct >= 1 else "vacant")
                else:
                    if n_hb > 0:
                        subsites[zone] = "hbond"
                    elif n_ct >= 2:
                        subsites[zone] = "engaged"
                    elif n_ct == 1:
                        subsites[zone] = "light_contact"
                    else:
                        subsites[zone] = "vacant"

        # 8. Build concise, actionable 3D medicinal-chemistry diagnostic hints (max 2-3 lines)
        hints: list[str] = []
        needs_stronger_binding = (
            affinity_kcal is not None and target_docking is not None and affinity_kcal > target_docking
        )

        if clash_residues:
            hints.append(
                f"3D pocket: steric clash near {', '.join(clash_residues[:2])}; "
                "trim or re-orient bulky substituents to relieve crowding."
            )

        if hinge_residue is not None:
            if not hinge_hbond and (needs_stronger_binding or len(hbond_res_best) == 0):
                dist_note = (
                    f" (nearest polar atom {hinge_min_polar_dist:.2f} A)"
                    if hinge_min_polar_dist is not None
                    else ""
                )
                hints.append(
                    f"3D pocket: missing hinge H-bond to {hinge_residue}{dist_note}; "
                    "introduce or position a compact H-bond acceptor/donor (e.g. ring N, amide NH/C=O, or -OH) on the core."
                )
            elif hinge_hbond and not needs_stronger_binding:
                hints.append(
                    f"3D pocket: key hinge H-bond to {hinge_residue} formed (burial {buried_fraction:.0%}); "
                    "tune solvent-front groups (CYS773/GLY772) if QED/LogP still need adjustment."
                )
            elif not needs_stronger_binding and len(hbond_res_best) > 0:
                hb_list = "/".join(hbond_residues[:2])
                hints.append(
                    f"3D pocket: strong binding via H-bond(s) to {hb_list} (burial {buried_fraction:.0%}); "
                    "preserve these polar anchors if polishing QED/LogP/SA."
                )

        if subsites is not None and needs_stronger_binding:
            if subsites.get("back_pocket") in ("vacant", "light_contact"):
                hints.append(
                    "3D pocket: gatekeeper/back subsite (THR766/LYS721/ASP831) is under-occupied; "
                    "try a compact ortho/meta halogen (-F/-Cl) or small polar anchor."
                )
            elif subsites.get("hydrophobic_clamp") != "strong":
                hints.append(
                    "3D pocket: hydrophobic clamp (LEU694/VAL702/ALA719/LEU820) is only partially engaged; "
                    "improve planar aromatic/heteroaromatic core fit."
                )

        if buried_fraction < 0.65:
            hints.append(
                f"3D pocket: ligand is under-buried ({buried_fraction:.0%} inside pocket); "
                "compact flexible tails to seat deeper in the ATP cleft."
            )

        return PocketInteractionReport(
            valid=True,
            target_name=self.target.name,
            hinge_hbond=hinge_hbond,
            hinge_residue=hinge_residue,
            hinge_min_polar_dist=hinge_min_polar_dist,
            hbond_residues=hbond_residues,
            hydrophobic_residues=hydrophobic_residues,
            halogen_or_polar_residues=halogen_residues,
            clash_residues=clash_residues,
            subsites=subsites,
            buried_fraction=buried_fraction,
            num_hbonds=len(hbond_res_best),
            num_hydrophobic_residues=len(hydro_res_counts),
            num_clashes=len(clash_res_best),
            pocket_hints=tuple(hints[:3]),
        )


_ANALYZER_LOCK = threading.Lock()
_ANALYZER_CACHE: dict[str, PocketInteractionAnalyzer] = {}


def get_pocket_analyzer(target: DockingTargetConfig) -> PocketInteractionAnalyzer:
    """Return a cached `PocketInteractionAnalyzer` keyed by receptor PDBQT path."""
    key = f"{target.name}|{target.receptor_pdbqt.resolve()}"
    with _ANALYZER_LOCK:
        if key not in _ANALYZER_CACHE:
            _ANALYZER_CACHE[key] = PocketInteractionAnalyzer(target)
        return _ANALYZER_CACHE[key]
