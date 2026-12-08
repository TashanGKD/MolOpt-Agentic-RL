"""One-command setup for the EGFR Kinase (PDB: 1M17) AutoDock Vina docking target.

Downloads:
1. Official AutoDock Vina 1.2.7 pre-compiled binary for macOS Apple Silicon (arm64)
   or Linux x86_64 into `./bin/vina` (skipped if `vina` is already installed).
2. Real EGFR Kinase crystal structure `1M17.pdb` (co-crystallized with FDA-approved
   Erlotinib, residue `AQ4`) from RCSB PDB into `targets/egfr_1m17/`.

Prepares:
- `targets/egfr_1m17/receptor.pdb` (cleaned protein chain A, waters & ligand removed)
- `targets/egfr_1m17/receptor.pdbqt` (AutoDock4 atom types for Vina scoring)
- `targets/egfr_1m17/target.json` (exact active-site box centered on co-crystallized AQ4)
- Runs an immediate redocking validation with Erlotinib to verify binding affinity!

Usage:
    uv run python scripts/setup_docking_target.py
"""

from __future__ import annotations

import json
import os
import platform
import stat
import urllib.request
from pathlib import Path

from molopt.docking import DockingTargetConfig, VinaDockingEngine, find_vina_binary

VINA_VERSION = "1.2.7"
VINA_URLS = {
    ("Darwin", "arm64"): f"https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v{VINA_VERSION}/vina_{VINA_VERSION}_mac_aarch64",
    ("Darwin", "x86_64"): f"https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v{VINA_VERSION}/vina_{VINA_VERSION}_mac_x86_64",
    ("Linux", "x86_64"): f"https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v{VINA_VERSION}/vina_{VINA_VERSION}_linux_x86_64",
    ("Linux", "aarch64"): f"https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v{VINA_VERSION}/vina_{VINA_VERSION}_linux_aarch64",
}

EGFR_PDB_ID = "1M17"
EGFR_LIGAND_RESNAME = "AQ4"
ERLOTINIB_SMILES = "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"

# Standard amino-acid aromatic carbons for AutoDock4 atom typing (`A`)
_AROMATIC_CARBONS: dict[str, set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "CD2", "CE1"},
    "HID": {"CG", "CD2", "CE1"},
    "HIE": {"CG", "CD2", "CE1"},
    "HIP": {"CG", "CD2", "CE1"},
}

# Standard amino-acid H-bond acceptor nitrogens (`NA`); others are `N`
_ACCEPTOR_NITROGENS: dict[str, set[str]] = {
    "HIS": {"ND1", "NE2"},
    "HID": {"NE2"},
    "HIE": {"ND1"},
}


def _protein_ad4_type(resname: str, atom_name: str, element: str) -> str:
    res = resname.strip().upper()
    aname = atom_name.strip().upper()
    elem = element.strip().upper() or aname[0]

    if elem == "C":
        if aname in _AROMATIC_CARBONS.get(res, ()):
            return "A"
        return "C"
    if elem == "O":
        return "OA"
    if elem == "N":
        if aname in _ACCEPTOR_NITROGENS.get(res, ()):
            return "NA"
        return "N"
    if elem == "S":
        return "SA" if res == "MET" else "S"
    if elem == "H":
        return "HD"
    return elem[:2]


def download_vina(dest: Path = Path("bin/vina")) -> Path:
    existing = find_vina_binary()
    if existing is not None:
        print(f"Found existing AutoDock Vina binary: {existing}")
        return existing

    sys_name = platform.system()
    mach = platform.machine()
    url = VINA_URLS.get((sys_name, mach))
    if url is None:
        raise RuntimeError(
            f"Unsupported platform ({sys_name}, {mach}) for auto-downloading Vina. "
            "Please install `vina` manually on PATH."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading AutoDock Vina {VINA_VERSION} ({sys_name}/{mach}) -> {dest}...")
    urllib.request.urlretrieve(url, dest)  # noqa: S310
    dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed AutoDock Vina binary: {dest.resolve()}")
    return dest.resolve()


def prepare_egfr_1m17(target_dir: Path = Path("targets/egfr_1m17")) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_pdb = target_dir / "1M17_raw.pdb"
    if not raw_pdb.exists():
        url = f"https://files.rcsb.org/download/{EGFR_PDB_ID}.pdb"
        print(f"Downloading EGFR crystal structure ({url})...")
        urllib.request.urlretrieve(url, raw_pdb)  # noqa: S310

    receptor_pdb_lines: list[str] = []
    receptor_pdbqt_lines: list[str] = []
    ligand_coords: list[tuple[float, float, float]] = []

    for line in raw_pdb.read_text(encoding="utf-8").splitlines():
        rec = line[:6].strip()
        if rec == "HETATM" and line[17:20].strip() == EGFR_LIGAND_RESNAME:
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                ligand_coords.append((x, y, z))
            except ValueError:
                pass
            continue

        if rec != "ATOM":
            continue
        # Keep only chain A and primary altloc (' ' or 'A')
        chain = line[21:22].strip()
        altloc = line[16:17]
        if chain and chain != "A":
            continue
        if altloc not in (" ", "A"):
            continue

        atom_name = line[12:16]
        resname = line[17:20]
        element = line[76:78].strip() if len(line) >= 78 else atom_name.strip()[0]
        if element.upper() == "H":
            continue  # Skip crystal non-polar Hs; Vina uses heavy-atom AD4 types cleanly

        clean_pdb = line[:16] + " " + line[17:66] + f"{' ':10s}{element:>2s}"
        receptor_pdb_lines.append(clean_pdb)

        ad_type = _protein_ad4_type(resname, atom_name, element)
        prefix = line[:16] + " " + line[17:54]
        occ_bfac = line[54:66] if len(line) >= 66 else "  1.00  0.00"
        receptor_pdbqt_lines.append(f"{prefix}{occ_bfac}    +0.000 {ad_type:<2s}")

    if not receptor_pdbqt_lines:
        raise RuntimeError(f"Failed to extract protein atoms from {raw_pdb}")
    if not ligand_coords:
        raise RuntimeError(f"Failed to locate co-crystallized ligand {EGFR_LIGAND_RESNAME} in {raw_pdb}")

    cx = sum(p[0] for p in ligand_coords) / len(ligand_coords)
    cy = sum(p[1] for p in ligand_coords) / len(ligand_coords)
    cz = sum(p[2] for p in ligand_coords) / len(ligand_coords)

    rec_pdb = target_dir / "receptor.pdb"
    rec_pdbqt = target_dir / "receptor.pdbqt"
    rec_pdb.write_text("\n".join(receptor_pdb_lines) + "\nEND\n", encoding="utf-8")
    rec_pdbqt.write_text("\n".join(receptor_pdbqt_lines) + "\n", encoding="utf-8")

    # Add polar hydrogens via RDKit on receptor if needed? Note: AutoDock Vina scores
    # donor-acceptor H-bonds using HD atoms on receptor polar N/O as well. Let's add
    # polar Hs cleanly via RDKit MolFromPDBFile when sanitization succeeds!
    _try_add_polar_hs_to_receptor_pdbqt(rec_pdb, rec_pdbqt)

    target_meta = {
        "name": "egfr_1m17",
        "pdb_id": EGFR_PDB_ID,
        "description": "Human EGFR Tyrosine Kinase Domain (PDB: 1M17) ATP-binding pocket (Erlotinib site, hinge Met769)",
        "receptor_pdb": "receptor.pdb",
        "receptor_pdbqt": "receptor.pdbqt",
        "center": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "size": [22.0, 22.0, 22.0],
        "exhaustiveness": 4,
        "cpu_per_dock": 2,
        "timeout_seconds": 25,
        "native_ligand_name": "Erlotinib (AQ4)",
        "native_ligand_smiles": ERLOTINIB_SMILES,
    }
    target_json = target_dir / "target.json"
    target_json.write_text(json.dumps(target_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Prepared EGFR 1M17 receptor ({len(receptor_pdb_lines)} heavy atoms) | "
        f"pocket center=({cx:.3f}, {cy:.3f}, {cz:.3f}), box=22x22x22 A"
    )
    return target_json


def _try_add_polar_hs_to_receptor_pdbqt(rec_pdb: Path, rec_pdbqt: Path) -> None:
    """Attach polar hydrogens (HD) on receptor N/O/S atoms via RDKit so Vina H-bonding is accurate."""
    from rdkit import Chem

    mol = Chem.MolFromPDBFile(str(rec_pdb), removeHs=True, sanitize=True)
    if mol is None:
        return
    mol_h = Chem.AddHs(mol, addCoords=True)
    conf = mol_h.GetConformer()

    lines: list[str] = []
    serial = 1
    for atom in mol_h.GetAtoms():
        sym = atom.GetSymbol()
        info = atom.GetPDBResidueInfo()
        resname = info.GetResidueName().strip() if info else "UNK"
        chain = info.GetChainId().strip() if info else "A"
        resnum = info.GetResidueNumber() if info else 1

        if sym == "H":
            neighbors = atom.GetNeighbors()
            if not neighbors or neighbors[0].GetSymbol() not in ("N", "O", "S"):
                continue  # Keep ONLY polar Hs as HD
            ad_type = "HD"
            aname = "H"
            n_info = neighbors[0].GetPDBResidueInfo()
            if n_info:
                resname = n_info.GetResidueName().strip()
                chain = n_info.GetChainId().strip()
                resnum = n_info.GetResidueNumber()
        else:
            aname = info.GetName().strip() if info else sym
            ad_type = _protein_ad4_type(resname, aname, sym)

        pos = conf.GetAtomPosition(atom.GetIdx())
        aname_fmt = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
        lines.append(
            f"ATOM  {serial:5d} {aname_fmt} {resname:>3s} {chain or 'A':1s}{resnum:4d}    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    +0.000 {ad_type:<2s}"
        )
        serial += 1

    if lines:
        rec_pdbqt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Added polar hydrogens (HD) to {rec_pdbqt} ({len(lines)} total atoms)")


def main() -> None:
    vina_bin = download_vina()
    target_json = prepare_egfr_1m17()

    print("\nRunning redocking sanity check with FDA-approved Erlotinib into EGFR 1M17...")
    target_cfg = DockingTargetConfig.from_json(target_json)
    engine = VinaDockingEngine(target_cfg, vina_binary=vina_bin, exhaustiveness=4, cpu_per_dock=2)
    res = engine.dock_smiles(ERLOTINIB_SMILES)
    print("Redocking result:", json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    if not res.valid or res.affinity_kcal is None:
        raise RuntimeError(f"Erlotinib redocking failed: {res.error}")
    print(
        f"\nSUCCESS! Erlotinib docked into EGFR 1M17 with affinity = {res.affinity_kcal:.3f} kcal/mol "
        f"(LE = {res.ligand_efficiency:.3f}) in {res.latency_ms:.0f} ms!"
    )


if __name__ == "__main__":
    main()
