"""RDKit cheminformatics engine for MolOpt-Agent.

Provides deterministic, sub-5ms molecular validation, canonicalization,
physicochemical property calculation (QED, LogP, SA Score, Lipinski Ro5),
PAINS/Brenk structural alert screening, Morgan Tanimoto similarity, and
Maximum Common Substructure (MCS) diff analysis.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import (
    Crippen,
    Descriptors,
    FilterCatalog,
    QED,
    RDConfig,
    rdFingerprintGenerator,
    rdFMCS,
    rdMolDescriptors,
)

# Silence noisy RDKit C++ stderr messages when the LLM proposes invalid SMILES.
RDLogger.DisableLog("rdApp.*")


@lru_cache(maxsize=1)
def _load_sascorer() -> Any:
    """Load RDKit's bundled Ertl & Schuffenhauer SA Score module."""
    sa_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
    if sa_dir not in sys.path:
        sys.path.append(sa_dir)
    import sascorer  # type: ignore[import-not-found]

    return sascorer


@lru_cache(maxsize=1)
def _get_morgan_generator() -> Any:
    """Morgan fingerprint generator (ECFP4 equivalent: radius=2, 2048 bits)."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@lru_cache(maxsize=1)
def _get_filter_catalog() -> FilterCatalog.FilterCatalog:
    """Combined PAINS + Brenk medicinal chemistry structural alert catalog."""
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


@dataclass(frozen=True)
class MoleculeProfile:
    """Full cheminformatics profile of a candidate SMILES string."""

    input_smiles: str
    valid: bool
    canonical_smiles: str | None = None
    error: str | None = None
    qed: float | None = None
    logp: float | None = None
    sa_score: float | None = None
    mw: float | None = None
    tpsa: float | None = None
    hbd: int | None = None
    hba: int | None = None
    rotatable_bonds: int | None = None
    ring_count: int | None = None
    heavy_atoms: int | None = None
    lipinski_violations: int | None = None
    alerts: tuple[str, ...] = ()
    scaffold_smiles: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["alerts"] = list(self.alerts)
        return data


@dataclass(frozen=True)
class MoleculeComparison:
    """Pairwise comparison between a seed molecule and a modified candidate."""

    valid: bool
    error: str | None = None
    seed_canonical: str | None = None
    candidate_canonical: str | None = None
    is_identical: bool = False
    tanimoto_similarity: float | None = None
    scaffold_similarity: float | None = None
    delta_qed: float | None = None
    delta_logp: float | None = None
    delta_sa: float | None = None
    delta_mw: float | None = None
    mcs_smarts: str | None = None
    mcs_atom_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_mol(smiles: str) -> tuple[Chem.Mol | None, str | None]:
    """Parse and sanitize a SMILES string, returning (mol, error_message)."""
    cleaned = (smiles or "").strip()
    if not cleaned:
        return None, "Empty SMILES string."
    if any(ch.isspace() for ch in cleaned):
        return None, "SMILES must not contain whitespace."

    mol = Chem.MolFromSmiles(cleaned, sanitize=False)
    if mol is None:
        return None, f"Invalid SMILES syntax: '{cleaned}'."
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:  # noqa: BLE001
        return None, f"Chemical sanitization failed (valence/aromaticity error): {exc}"

    # Reject disconnected multi-fragment mixtures/salts for clean lead optimization.
    if len(Chem.GetMolFrags(mol)) > 1:
        return (
            None,
            "Disconnected fragments/salts ('.' in SMILES) are not allowed; provide a single molecule.",
        )

    if mol.GetNumHeavyAtoms() < 3:
        return None, "Molecule is too small (< 3 heavy atoms)."

    return mol, None


def canonicalize_smiles(smiles: str) -> str | None:
    """Return canonical isomeric SMILES if valid, else None."""
    mol, err = parse_mol(smiles)
    if mol is None or err is not None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def compute_sa_score(mol: Chem.Mol) -> float:
    """Compute synthetic accessibility score in [1.0, 10.0] (lower is easier)."""
    sascorer = _load_sascorer()
    return float(sascorer.calculateScore(mol))


def check_structural_alerts(mol: Chem.Mol) -> list[str]:
    """Screen molecule against PAINS and Brenk medicinal chemistry alert filters."""
    catalog = _get_filter_catalog()
    matches = catalog.GetMatches(mol)
    seen: list[str] = []
    for entry in matches:
        desc = entry.GetDescription()
        if desc and desc not in seen:
            seen.append(desc)
    return seen


def get_murcko_scaffold(mol: Chem.Mol) -> str:
    """Extract Bemis-Murcko scaffold SMILES (empty string for acyclic molecules).

    Uses iterative pruning of non-ring terminal sidechains (degree <= 1), which
    implements the Bemis-Murcko ring-and-linker framework while avoiding a C++
    `bad any cast` issue in some RDKit builds' `MurckoDecompose`.
    """
    try:
        rw = Chem.RWMol(mol)
        while True:
            to_remove = [
                atom.GetIdx()
                for atom in rw.GetAtoms()
                if (not atom.IsInRing()) and atom.GetDegree() <= 1
            ]
            if not to_remove:
                break
            for idx in sorted(to_remove, reverse=True):
                rw.RemoveAtom(idx)
        if rw.GetNumAtoms() == 0:
            return ""
        scaffold_mol = rw.GetMol()
        Chem.SanitizeMol(scaffold_mol)
        return Chem.MolToSmiles(scaffold_mol, canonical=True, isomericSmiles=False)
    except Exception:  # noqa: BLE001
        return ""


def analyze_molecule(smiles: str) -> MoleculeProfile:
    """Compute full cheminformatics profile for a SMILES string."""
    mol, error = parse_mol(smiles)
    if mol is None or error is not None:
        return MoleculeProfile(input_smiles=smiles, valid=False, error=error)

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    qed_val = float(QED.qed(mol))
    logp_val = float(Crippen.MolLogP(mol))
    sa_val = compute_sa_score(mol)
    mw_val = float(Descriptors.MolWt(mol))
    tpsa_val = float(rdMolDescriptors.CalcTPSA(mol))
    hbd_val = int(rdMolDescriptors.CalcNumLipinskiHBD(mol))
    hba_val = int(rdMolDescriptors.CalcNumLipinskiHBA(mol))
    rot_val = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    rings_val = int(rdMolDescriptors.CalcNumRings(mol))
    heavy_val = int(mol.GetNumHeavyAtoms())

    lipinski_violations = int(mw_val > 500.0) + int(logp_val > 5.0) + int(hbd_val > 5) + int(hba_val > 10)
    alerts = tuple(check_structural_alerts(mol))
    scaffold = get_murcko_scaffold(mol)

    return MoleculeProfile(
        input_smiles=smiles,
        valid=True,
        canonical_smiles=canonical,
        error=None,
        qed=round(qed_val, 4),
        logp=round(logp_val, 4),
        sa_score=round(sa_val, 4),
        mw=round(mw_val, 2),
        tpsa=round(tpsa_val, 2),
        hbd=hbd_val,
        hba=hba_val,
        rotatable_bonds=rot_val,
        ring_count=rings_val,
        heavy_atoms=heavy_val,
        lipinski_violations=lipinski_violations,
        alerts=alerts,
        scaffold_smiles=scaffold,
    )


def compute_tanimoto(mol_a: Chem.Mol, mol_b: Chem.Mol) -> float:
    """Compute ECFP4 (Morgan r=2, 2048-bit) Tanimoto similarity in [0, 1]."""
    gen = _get_morgan_generator()
    fp_a = gen.GetFingerprint(mol_a)
    fp_b = gen.GetFingerprint(mol_b)
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


def compare_molecules(seed_smiles: str, candidate_smiles: str, compute_mcs: bool = True) -> MoleculeComparison:
    """Compare a candidate molecule against its starting seed molecule."""
    seed_mol, seed_err = parse_mol(seed_smiles)
    if seed_mol is None or seed_err is not None:
        return MoleculeComparison(valid=False, error=f"Invalid seed SMILES: {seed_err}")

    cand_mol, cand_err = parse_mol(candidate_smiles)
    if cand_mol is None or cand_err is not None:
        return MoleculeComparison(valid=False, error=f"Invalid candidate SMILES: {cand_err}")

    seed_prof = analyze_molecule(seed_smiles)
    cand_prof = analyze_molecule(candidate_smiles)
    assert seed_prof.canonical_smiles is not None and cand_prof.canonical_smiles is not None

    tanimoto = compute_tanimoto(seed_mol, cand_mol)

    # Scaffold similarity (1.0 if both acyclic and identical, else Morgan similarity of scaffolds)
    scaf_sim = 0.0
    if seed_prof.scaffold_smiles and cand_prof.scaffold_smiles:
        s_mol = Chem.MolFromSmiles(seed_prof.scaffold_smiles)
        c_mol = Chem.MolFromSmiles(cand_prof.scaffold_smiles)
        if s_mol is not None and c_mol is not None:
            scaf_sim = compute_tanimoto(s_mol, c_mol)
    elif seed_prof.scaffold_smiles == cand_prof.scaffold_smiles:
        scaf_sim = 1.0

    mcs_smarts: str | None = None
    mcs_atom_ratio: float | None = None
    if compute_mcs:
        mcs = rdFMCS.FindMCS(
            [seed_mol, cand_mol],
            timeout=1,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
        mcs_smarts = mcs.smartsString or ""
        denom = max(cand_mol.GetNumHeavyAtoms(), 1)
        mcs_atom_ratio = round(mcs.numAtoms / denom, 4)

    assert seed_prof.qed is not None and cand_prof.qed is not None
    assert seed_prof.logp is not None and cand_prof.logp is not None
    assert seed_prof.sa_score is not None and cand_prof.sa_score is not None
    assert seed_prof.mw is not None and cand_prof.mw is not None

    return MoleculeComparison(
        valid=True,
        error=None,
        seed_canonical=seed_prof.canonical_smiles,
        candidate_canonical=cand_prof.canonical_smiles,
        is_identical=seed_prof.canonical_smiles == cand_prof.canonical_smiles,
        tanimoto_similarity=round(tanimoto, 4),
        scaffold_similarity=round(scaf_sim, 4),
        delta_qed=round(cand_prof.qed - seed_prof.qed, 4),
        delta_logp=round(cand_prof.logp - seed_prof.logp, 4),
        delta_sa=round(cand_prof.sa_score - seed_prof.sa_score, 4),
        delta_mw=round(cand_prof.mw - seed_prof.mw, 2),
        mcs_smarts=mcs_smarts,
        mcs_atom_ratio=mcs_atom_ratio,
    )


def find_modified_atom_and_bond_indices(
    seed_mol: Chem.Mol,
    candidate_mol: Chem.Mol,
) -> tuple[list[int], list[int]]:
    """Return atom and bond indices in `candidate_mol` NOT part of the MCS with `seed_mol`.

    Used by visualization to highlight newly added/edited functional groups.
    """
    mcs = rdFMCS.FindMCS(
        [seed_mol, candidate_mol],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
    )
    if not mcs.smartsString:
        return list(range(candidate_mol.GetNumAtoms())), list(range(candidate_mol.GetNumBonds()))

    mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
    if mcs_mol is None:
        return [], []

    match_atoms = set(candidate_mol.GetSubstructMatch(mcs_mol))
    if not match_atoms:
        return [], []

    changed_atoms = [idx for idx in range(candidate_mol.GetNumAtoms()) if idx not in match_atoms]
    changed_bonds = [
        bond.GetIdx()
        for bond in candidate_mol.GetBonds()
        if bond.GetBeginAtomIdx() not in match_atoms or bond.GetEndAtomIdx() not in match_atoms
    ]
    return changed_atoms, changed_bonds
