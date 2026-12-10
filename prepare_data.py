"""Prepare train / dev / test datasets for MolOpt-Agent.

Supports four sources:
1. `--source zinc` (default in `auto` when ModelScope or HuggingFace is reachable):
   Downloads ZINC-250k (prefers the verbatim ModelScope mirror `testUser/zinc250k`
   and automatically falls back to HuggingFace `edmanft/zinc250k` / `yairschiff/zinc250k`),
   scans across the full distribution (default `--max-scan 0` = all rows), filters for genuine
   lead-optimization seeds with optimization headroom, optionally applies QED
   stratification and per-scaffold diversity caps, and splits into train / dev / test.
2. `--source guacamol`:
   Downloads a GuacaMol SMILES dataset from HuggingFace (override via `--hf-dataset`)
   or use `--smiles-file path/to/guacamol_v1_all.smiles`.
3. `--smiles-file path/to/library.{smi,smiles,csv,tsv}`:
   Reads SMILES strings from a local SMILES/CSV/TSV file (e.g. GuacaMol or a
   target-specific lead compound library from ChEMBL / TDC).
4. `--source curated`:
   Uses a built-in, RDKit-verified medicinal chemistry seed compound library
   (zero network required) — ideal for air-gapped environments or instant smoke tests.

Leakage-free splitting:
- `--split-method scaffold` (default): groups all molecules by their canonical
  Bemis-Murcko scaffold and guarantees ZERO scaffold overlap between train, dev,
  and test splits, writing full verification metrics to `dataset_stats.json`.
- `--split-method random`: legacy random split (v1 compatibility).

Examples:
    # v2 large-scale ZINC-250k dataset with Bemis-Murcko scaffold split (zero leakage)
    uv run python prepare_data.py --source zinc --output-dir data/v2 \
      --train-size 3000 --dev-size 100 --test-size 200 \
      --max-scan 0 --split-method scaffold --max-per-scaffold 5 --stratify-qed

    # Custom target-specific lead library (CSV/TSV/SMI)
    uv run python prepare_data.py --smiles-file my_kinase_leads.csv --output-dir data/kinase \
      --train-size 2000 --dev-size 100 --test-size 200 --split-method scaffold

    # Offline curated smoke dataset
    uv run python prepare_data.py --source curated --output-dir data/curated
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import urllib.request
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, QED
from tqdm import tqdm

from molopt.chemistry import (
    MoleculeProfile,
    analyze_molecule,
    check_structural_alerts,
    compute_sa_score,
    get_murcko_scaffold,
    parse_mol,
)
from molopt.config import parse_args_with_config
from molopt.data import MolOptTask, save_tasks_jsonl
from molopt.docking import DockingTargetConfig, VinaDockingEngine

DEFAULT_MS_ZINC_DATASET = "testUser/zinc250k"
DEFAULT_MS_ZINC_FILE = "zinc250k_selfies.csv"
DEFAULT_ZINC_DATASETS: tuple[str, ...] = ("edmanft/zinc250k", "yairschiff/zinc250k")
DEFAULT_GUACAMOL_DATASETS: tuple[str, ...] = ("alxfgh/guacamol", "MolGen/GuacaMol")
_SMILES_COLUMN_CANDIDATES: tuple[str, ...] = (
    "smiles",
    "SMILES",
    "canonical_smiles",
    "Canonical_SMILES",
    "isomeric_smiles",
    "mol",
    "Mol",
)

# Curated real medicinal-chemistry lead compounds with realistic optimization liabilities
# (lipophilic chains, nitro/aldehyde/Michael-acceptor alerts, high MW/LogP, or low QED).
CURATED_SEED_SMILES: tuple[str, ...] = (
    # Lipophilic / nitro / ester aromatic leads
    "CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1",
    "CCCCCCCc1ccc(NC(=O)c2ccc(Br)cc2)cc1",
    "O=C(/C=C/c1ccc([N+](=O)[O-])cc1)c1ccc(O)cc1",
    "O=C(/C=C/c1ccc(Cl)cc1)c1ccc(OCCCCC)cc1",
    "CCCCOc1ccc(C(=O)OCCc2ccc(Cl)cc2)cc1",
    "O=C(Nc1ccc(Cl)c(Cl)c1)c1ccc(OCCCCCC)cc1",
    "Cc1ccc(S(=O)(=O)Nc2ccc(CCCCCC)cc2)cc1",
    "O=[N+]([O-])c1ccc(Oc2ccc(C(=O)NCCCC)cc2)cc1",
    "CCCCCCCCC(=O)Nc1ccc(O)cc1",
    "O=Cc1ccc(OCCCCCC)cc1OC",
    "O=C(O)CCCc1ccc(Oc2ccc(Cl)cc2Cl)cc1",
    "Brc1ccc(C(=O)Nc2ccc(Br)cc2)cc1",
    "Clc1ccc(/C=N/Nc2ccc([N+](=O)[O-])cc2)cc1",
    "CCCCOc1ccc(/C=C/C(=O)c2ccccc2)cc1",
    "O=C(Nc1cccc(C(F)(F)F)c1)c1ccc(S(=O)(=O)NCCCC)cc1",
    "CC(C)CCc1ccc(C(=O)Nc2ccc(Cl)c(Cl)c2)cc1",
    "COc1cc(/C=C/C(=O)O)ccc1OCCCCCC",
    "O=C(NN=Cc1ccc(O)c(O)c1)c1ccc(Cl)cc1",
    "CCCCCC(=O)Oc1ccc(C(=O)Nc2ccccc2)cc1",
    "O=C(Nc1ccc(OC(F)(F)F)cc1)c1ccc([N+](=O)[O-])cc1",
    # Polycyclic / bulky / low-QED heterocyclic leads
    "O=C(NCCc1ccc(Cl)cc1)c1ccc2ccccc2c1OCCCC",
    "CCCCOc1ccc(-c2nc3ccccc3[nH]2)cc1[N+](=O)[O-]",
    "O=C(Nc1ccc(Br)cc1)CSc1nc2ccccc2s1",
    "Cc1ccc(-c2cc(C(=O)Nc3ccc(Cl)c(Cl)c3)no2)cc1CCCC",
    "O=C(Nc1ccc(S(=O)(=O)N(CCC)CCC)cc1)c1ccc(Cl)cc1",
    "Clc1ccc(CSc2nnc(-c3ccc(OCCCC)cc3)o2)cc1",
    "O=[N+]([O-])c1ccc(-c2ccc(C(=O)NCCc3ccccc3)cc2)cc1",
    "CCCCCCOc1ccc2nc(C(=O)Nc3ccccc3)sc2c1",
    "O=C(COc1ccc(Cl)cc1Cl)Nc1ccc(OCCCC)cc1",
    "COc1ccc(C(=O)Nc2ccc(C(=O)OCCCC)cc2)cc1OC",
    # Catechol / phenolic / Michael-acceptor / reactive leads
    "O=C(/C=C/c1ccc(O)c(O)c1)Nc1ccc(Cl)cc1",
    "O=C(/C=C/c1ccccc1)c1ccc(O)c(O)c1",
    "O=C(C=Cc1ccc(Br)cc1)c1ccc(OCCCC)cc1",
    "O=C(Nc1ccc(I)cc1)c1ccc(OCCC)cc1",
    "CCCCCCc1ccc(S(=O)(=O)Nc2nccs2)cc1",
    "O=C(Nc1ccc(F)cc1)C(=O)Nc1ccc(OCCCCCC)cc1",
    "O=C(OCCCC)c1ccc(NC(=O)c2ccc([N+](=O)[O-])cc2)cc1",
    "Cc1cc(Cl)ccc1OCC(=O)Nc1ccc(C(C)(C)C)cc1",
    "O=C(Nc1ccc(C(F)(F)F)cc1)Nc1ccc(OCCCC)cc1",
    "CCCCOc1ccc(NC(=S)Nc2ccc(Cl)cc2)cc1",
    # Sulfonamide / urea / amide leads with LogP or MW excess
    "O=S(=O)(Nc1ccc(Br)cc1)c1ccc(OCCCCC)cc1",
    "CCCCN(CCCC)C(=O)c1ccc(NC(=O)c2ccc(F)cc2)cc1",
    "O=C(Nc1ccc(Oc2ccccc2)cc1)c1ccc(Cl)cc1Cl",
    "CCCCCCOc1ccc(C(=O)N2CCN(c3ccccc3)CC2)cc1",
    "O=C(Nc1ccc(Cl)cc1)c1cc(Cl)ccc1OCCCC",
    "Cc1ccc(NC(=O)CSc2ccc(C(C)(C)C)cc2)cc1Cl",
    "O=C(NCCc1ccc(OC)c(OC)c1)c1ccc(OCCCC)cc1",
    "Clc1ccc(Oc2ccc(NC(=O)c3ccc(Cl)cc3)cc2)cc1",
    "O=C(Nc1cccc(Br)c1)c1ccc(Oc2ccccc2)cc1",
    "CCCCOc1ccc(S(=O)(=O)N2CCN(c3ccc(F)cc3)CC2)cc1",
    # Additional diverse medicinal chemistry scaffolds (quinazolines, indoles, thiazoles, coumarins)
    "CCCCOc1ccc2c(c1)oc(=O)c(C(=O)Nc1ccc(Cl)cc1)c2",
    "O=C(Nc1ccc(OCCCC)cc1)c1cc2ccccc2[nH]1",
    "Clc1ccc(-c2csc(NC(=O)c3ccc(OCCCC)cc3)n2)cc1",
    "O=[N+]([O-])c1ccc(C(=O)N2CCN(c3ccc(Cl)cc3)CC2)cc1",
    "CCCCCCOc1ccc(C(=O)Nc2nc3ccccc3s2)cc1",
    "O=C(Nc1ccc(C(F)(F)F)cc1)c1ccc2c(c1)OCCO2",
    "CC(C)(C)c1ccc(OCC(=O)Nc2ccc([N+](=O)[O-])cc2)cc1",
    "O=C(Nc1ccc(Br)cc1)c1cc(-c2ccccc2)no1",
    "CCCCOc1ccc(NC(=O)Cc2ccc(Cl)c(Cl)c2)cc1",
    "O=C(Nc1ccc(S(=O)(=O)N2CCCCC2)cc1)c1ccc(Br)cc1",
    "COc1ccc(-c2cc(C(=O)Nc3ccc(OCCCC)cc3)n[nH]2)cc1",
    "O=C(c1ccc(OCCCCC)cc1)N1CCN(c2ccc([N+](=O)[O-])cc2)CC1",
    "Clc1ccc(NC(=O)c2ccc(-c3ccc(Cl)cc3)cc2)cc1",
    "O=C(Nc1ccc(Cl)cc1)c1ccc(N=Nc2ccccc2)cc1",
    "CCCCOc1ccc(C(=O)Nc2ccc(C(=O)OCCC)cc2)cc1",
    "O=C(CSc1ccc(Cl)cc1)Nc1ccc(Oc2ccccc2)cc1",
    "Cc1ccc(C(=O)Nc2ccc(S(=O)(=O)Nc3ccccc3)cc2)cc1Cl",
    "O=[N+]([O-])c1ccc(SCc2ccc(C(=O)Nc3ccccc3)cc2)cc1",
    "CCCCCCc1ccc(C(=O)Nc2ccc(F)c(Cl)c2)cc1",
    "O=C(Nc1ccc(OCCC)cc1)c1ccc(C(=O)Nc2ccc(Cl)cc2)cc1",
    "O=C(OCCCC)c1ccc(-c2ccc(NC(=O)c3ccccc3)cc2)cc1",
    "Clc1ccc(C(=O)N2CCC(c3ccc(Cl)cc3)CC2)cc1",
    "O=C(Nc1ccc(Br)c(F)c1)c1ccc(OCCCC)cc1",
    "CCCCOc1ccc(NC(=O)c2ccc(S(=O)(=O)N(CC)CC)cc2)cc1",
    "O=C(/C=C/c1ccc(Cl)c(Cl)c1)Nc1ccc(OC)cc1",
    "O=C(Nc1ccc(I)cc1)CSc1ccc(C(C)(C)C)cc1",
    "CCCCCCOc1ccc(NC(=O)c2ccncc2)cc1[N+](=O)[O-]",
    "O=C(Nc1ccc(Oc2ccc(Cl)cc2)cc1)c1ccco1",
    "Cc1ccc(S(=O)(=O)N2CCN(c3ccc(C(F)(F)F)cc3)CC2)cc1CCCC",
    "O=C(Nc1ccc(Cl)c(C(F)(F)F)c1)c1ccc(OCC(C)C)cc1",
)


def _passes_seed_filter(
    profile: MoleculeProfile,
    min_qed: float,
    max_qed: float,
    min_heavy: int,
    max_heavy: int,
) -> bool:
    """Select seed molecules with genuine lead-optimization headroom."""
    if not profile.valid or profile.canonical_smiles is None:
        return False
    assert profile.qed is not None and profile.heavy_atoms is not None
    assert profile.logp is not None and profile.sa_score is not None

    if not (min_heavy <= profile.heavy_atoms <= max_heavy):
        return False
    if not (min_qed <= profile.qed <= max_qed):
        return False
    return True


def _screen_smiles_chunk(
    args: tuple[list[str], float, float, int, int, float | None, float | None, float | None],
) -> list[dict[str, Any]]:
    """Fast 2-stage RDKit filter on a chunk of SMILES (safe for ProcessPoolExecutor).

    Stage 1 checks syntax, sanitization, heavy-atom bounds, QED, and optional LogP/SA
    bounds so out-of-range molecules skip expensive PAINS / Murcko / docking calculations.
    """
    chunk, min_qed, max_qed, min_heavy, max_heavy, min_seed_logp, max_seed_logp, max_seed_sa = args
    results: list[dict[str, Any]] = []
    for raw_smiles in chunk:
        mol, err = parse_mol(raw_smiles)
        if mol is None or err is not None:
            continue
        heavy = int(mol.GetNumHeavyAtoms())
        if not (min_heavy <= heavy <= max_heavy):
            continue
        qed_val = round(float(QED.qed(mol)), 4)
        if not (min_qed <= qed_val <= max_qed):
            continue

        logp_val = round(float(Crippen.MolLogP(mol)), 4)
        if min_seed_logp is not None and logp_val < min_seed_logp:
            continue
        if max_seed_logp is not None and logp_val > max_seed_logp:
            continue

        sa_val = round(compute_sa_score(mol), 4)
        if max_seed_sa is not None and sa_val > max_seed_sa:
            continue

        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        mw_val = round(float(Descriptors.MolWt(mol)), 2)
        alerts = tuple(check_structural_alerts(mol))
        scaffold = get_murcko_scaffold(mol)
        results.append(
            {
                "canonical_smiles": canonical,
                "qed": qed_val,
                "logp": logp_val,
                "sa_score": sa_val,
                "mw": mw_val,
                "alerts": alerts,
                "scaffold": scaffold,
            }
        )
    return results


def _build_tasks_from_smiles(
    smiles_iter: Iterable[str],
    source_name: str,
    max_count: int | None,
    min_qed: float,
    max_qed: float,
    min_heavy: int,
    max_heavy: int,
    target_qed: float,
    min_tanimoto: float,
    logp_min: float,
    logp_max: float,
    max_sa: float,
    min_seed_logp: float | None = None,
    max_seed_logp: float | None = None,
    max_seed_sa: float | None = None,
    workers: int = 1,
    show_progress: bool = False,
) -> list[MolOptTask]:
    """Screen SMILES into deduplicated `MolOptTask` candidates."""
    smiles_list = list(smiles_iter)
    if not smiles_list:
        return []

    records: list[dict[str, Any]] = []
    use_mp = workers > 1 and len(smiles_list) >= 2000

    if use_mp:
        chunk_size = max(250, min(1500, len(smiles_list) // (workers * 4) + 1))
        chunks = [
            (
                smiles_list[i : i + chunk_size],
                min_qed,
                max_qed,
                min_heavy,
                max_heavy,
                min_seed_logp,
                max_seed_logp,
                max_seed_sa,
            )
            for i in range(0, len(smiles_list), chunk_size)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            iterator = pool.map(_screen_smiles_chunk, chunks)
            if show_progress:
                iterator = tqdm(iterator, total=len(chunks), desc="Screening SMILES (RDKit)", unit="chunk")
            for chunk_out in iterator:
                records.extend(chunk_out)
                if max_count is not None and len(records) >= max_count * 2:
                    # Collected plenty of raw hits (accounting for possible duplicates)
                    pass
    else:
        iterator_raw: Iterable[str] = smiles_list
        if show_progress and len(smiles_list) >= 1000:
            iterator_raw = tqdm(smiles_list, desc="Screening SMILES (RDKit)", unit="mol")
        # Process in chunks to reuse the exact same fast 2-stage logic
        chunk_size = 500
        buf: list[str] = []
        for raw_smiles in iterator_raw:
            buf.append(raw_smiles)
            if len(buf) >= chunk_size:
                records.extend(
                    _screen_smiles_chunk(
                        (buf, min_qed, max_qed, min_heavy, max_heavy, min_seed_logp, max_seed_logp, max_seed_sa)
                    )
                )
                buf.clear()
                if max_count is not None and len(records) >= max_count:
                    break
        if buf and (max_count is None or len(records) < max_count):
            records.extend(
                _screen_smiles_chunk(
                    (buf, min_qed, max_qed, min_heavy, max_heavy, min_seed_logp, max_seed_logp, max_seed_sa)
                )
            )

    tasks: list[MolOptTask] = []
    seen_canonical: set[str] = set()
    for rec in records:
        canonical = rec["canonical_smiles"]
        if canonical in seen_canonical:
            continue
        seen_canonical.add(canonical)
        tasks.append(
            MolOptTask(
                task_id=f"{source_name}_{len(tasks):05d}",
                seed_smiles=canonical,
                seed_qed=rec["qed"],
                seed_logp=rec["logp"],
                seed_sa=rec["sa_score"],
                seed_mw=rec["mw"],
                seed_alerts=tuple(rec["alerts"]),
                target_qed=target_qed,
                min_tanimoto=min_tanimoto,
                logp_min=logp_min,
                logp_max=logp_max,
                max_sa=max_sa,
                source=source_name,
                seed_scaffold=rec["scaffold"],
            )
        )
        if max_count is not None and len(tasks) >= max_count:
            break
    return tasks


def select_diverse_pool(
    tasks: list[MolOptTask],
    *,
    target_count: int,
    max_per_scaffold: int = 5,
    stratify_qed: bool = True,
    num_qed_bins: int = 5,
    seed: int = 42,
) -> list[MolOptTask]:
    """Select a chemically diverse, QED-balanced subset of tasks by whole scaffold groups.

    1. Caps each Bemis-Murcko scaffold to at most `max_per_scaffold` molecules
       (preventing ubiquitous rings like benzene from dominating the training set).
    2. When `stratify_qed` is True and the capped pool exceeds `target_count`,
       bins scaffold groups by their mean seed QED into `num_qed_bins` equal-width
       buckets and samples whole scaffold groups evenly across buckets (water-filling
       from fuller buckets when sparse buckets are exhausted).
    """
    rng = random.Random(seed)
    by_scaffold: dict[str, list[MolOptTask]] = defaultdict(list)
    for task in tasks:
        key = task.seed_scaffold if task.seed_scaffold else f"__acyclic__{task.seed_smiles}"
        by_scaffold[key].append(task)

    capped_groups: list[list[MolOptTask]] = []
    for key in sorted(by_scaffold.keys()):
        group = list(by_scaffold[key])
        rng.shuffle(group)
        if max_per_scaffold > 0 and len(group) > max_per_scaffold:
            group = group[:max_per_scaffold]
        capped_groups.append(group)

    total_capped = sum(len(g) for g in capped_groups)
    if total_capped <= target_count:
        flat = [t for g in capped_groups for t in g]
        rng.shuffle(flat)
        return flat

    if not stratify_qed or num_qed_bins <= 1:
        rng.shuffle(capped_groups)
        selected: list[MolOptTask] = []
        for g in capped_groups:
            if len(selected) >= target_count:
                break
            selected.extend(g)
        return selected

    qeds = [sum(t.seed_qed for t in g) / len(g) for g in capped_groups]
    lo, hi = min(qeds), max(qeds)
    span = max(hi - lo, 1e-6)

    bins: list[list[list[MolOptTask]]] = [[] for _ in range(num_qed_bins)]
    for group, mean_qed in zip(capped_groups, qeds, strict=True):
        bin_idx = min(num_qed_bins - 1, int(((mean_qed - lo) / span) * num_qed_bins))
        bins[bin_idx].append(group)
    for bucket in bins:
        rng.shuffle(bucket)

    # Water-fill by selecting the next scaffold group from the QED bin with fewest molecules so far
    selected_groups: list[list[MolOptTask]] = []
    selected_count = 0
    bin_cursors = [0] * num_qed_bins
    bin_mol_counts = [0] * num_qed_bins
    while selected_count < target_count:
        available_bins = [b for b in range(num_qed_bins) if bin_cursors[b] < len(bins[b])]
        if not available_bins:
            break
        b_idx = min(available_bins, key=lambda b: (bin_mol_counts[b], b))
        grp = bins[b_idx][bin_cursors[b_idx]]
        bin_cursors[b_idx] += 1
        selected_groups.append(grp)
        selected_count += len(grp)
        bin_mol_counts[b_idx] += len(grp)

    return [t for g in selected_groups for t in g]


def _fill_split_by_scaffold_groups(
    groups: list[list[MolOptTask]],
    target_size: int,
) -> tuple[list[MolOptTask], list[list[MolOptTask]]]:
    """Greedily pick whole scaffold groups to approach `target_size` without splitting scaffolds."""
    chosen: list[MolOptTask] = []
    remaining: list[list[MolOptTask]] = []

    for group in groups:
        if len(chosen) >= target_size:
            remaining.append(group)
            continue
        if len(chosen) + len(group) <= target_size:
            chosen.extend(group)
        else:
            remaining.append(group)

    # If still short and remaining groups exist, pick the smallest group if it gets us closer
    if len(chosen) < target_size and remaining:
        smallest_idx = min(range(len(remaining)), key=lambda i: len(remaining[i]))
        smallest_group = remaining[smallest_idx]
        deficit_before = target_size - len(chosen)
        overshoot_after = (len(chosen) + len(smallest_group)) - target_size
        if len(chosen) == 0 or overshoot_after <= deficit_before:
            chosen.extend(smallest_group)
            remaining.pop(smallest_idx)

    return chosen, remaining


def scaffold_split_tasks(
    tasks: list[MolOptTask],
    *,
    n_train: int,
    n_dev: int,
    n_test: int,
    seed: int = 42,
) -> tuple[list[MolOptTask], list[MolOptTask], list[MolOptTask]]:
    """Split tasks into (train, dev, test) with STRICT zero Bemis-Murcko scaffold leakage.

    Guarantees:
      scaffolds(train) ∩ scaffolds(dev) == ∅
      scaffolds(train) ∩ scaffolds(test) == ∅
      scaffolds(dev) ∩ scaffolds(test) == ∅
    """
    rng = random.Random(seed)
    by_scaffold: dict[str, list[MolOptTask]] = defaultdict(list)
    acyclic_tasks: list[MolOptTask] = []

    for task in tasks:
        scaf = task.seed_scaffold
        if not scaf:
            # Compute lazily if tasks came without pre-populated scaffold
            prof = analyze_molecule(task.seed_smiles)
            scaf = prof.scaffold_smiles or ""
        if scaf:
            by_scaffold[scaf].append(task)
        else:
            acyclic_tasks.append(task)

    ring_groups = [by_scaffold[k] for k in sorted(by_scaffold.keys())]
    rng.shuffle(ring_groups)

    if len(ring_groups) < 3:
        raise ValueError(
            f"Need at least 3 distinct Bemis-Murcko ring scaffolds for train/dev/test scaffold split; "
            f"found {len(ring_groups)}."
        )

    test_tasks, remaining = _fill_split_by_scaffold_groups(ring_groups, n_test)
    dev_tasks, remaining = _fill_split_by_scaffold_groups(remaining, n_dev)

    # Keep acyclic molecules exclusively in train so dev/test always test unseen ring scaffolds
    train_pool_groups = list(remaining)
    if acyclic_tasks:
        train_pool_groups.append(acyclic_tasks)

    if sum(len(g) for g in train_pool_groups) > n_train:
        train_tasks, _ = _fill_split_by_scaffold_groups(train_pool_groups, n_train)
    else:
        train_tasks = [t for g in train_pool_groups for t in g]

    # Verify strict zero Bemis-Murcko scaffold overlap across splits
    train_scafs = {t.seed_scaffold for t in train_tasks if t.seed_scaffold}
    dev_scafs = {t.seed_scaffold for t in dev_tasks if t.seed_scaffold}
    test_scafs = {t.seed_scaffold for t in test_tasks if t.seed_scaffold}
    assert train_scafs.isdisjoint(dev_scafs), "Scaffold leakage detected between train and dev!"
    assert train_scafs.isdisjoint(test_scafs), "Scaffold leakage detected between train and test!"
    assert dev_scafs.isdisjoint(test_scafs), "Scaffold leakage detected between dev and test!"

    # Shuffle within each split so training batches don't cluster identical scaffolds
    rng.shuffle(train_tasks)
    rng.shuffle(dev_tasks)
    rng.shuffle(test_tasks)
    return train_tasks, dev_tasks, test_tasks


def compute_dataset_stats(
    train_tasks: list[MolOptTask],
    dev_tasks: list[MolOptTask],
    test_tasks: list[MolOptTask],
    *,
    source: str,
    split_method: str,
) -> dict[str, Any]:
    """Compute summary statistics and scaffold-leakage verification metrics."""

    def _split_summary(items: list[MolOptTask]) -> dict[str, Any]:
        if not items:
            return {"count": 0, "unique_scaffolds": 0}
        qeds = [t.seed_qed for t in items]
        logps = [t.seed_logp for t in items]
        sas = [t.seed_sa for t in items]
        scafs = {t.seed_scaffold for t in items if t.seed_scaffold}
        summary: dict[str, Any] = {
            "count": len(items),
            "unique_scaffolds": len(scafs),
            "acyclic_count": sum(1 for t in items if not t.seed_scaffold),
            "mean_qed": round(float(np.mean(qeds)), 4),
            "qed_quantiles": [round(float(q), 4) for q in np.quantile(qeds, [0.0, 0.25, 0.5, 0.75, 1.0])],
            "mean_logp": round(float(np.mean(logps)), 4),
            "mean_sa": round(float(np.mean(sas)), 4),
            "alert_rate": round(sum(1 for t in items if t.seed_alerts) / len(items), 4),
        }
        docks = [t.seed_docking for t in items if t.seed_docking is not None]
        if docks:
            summary["mean_seed_docking_kcal"] = round(float(np.mean(docks)), 3)
            summary["docking_quantiles"] = [
                round(float(q), 3) for q in np.quantile(docks, [0.0, 0.25, 0.5, 0.75, 1.0])
            ]
        return summary

    train_scafs = {t.seed_scaffold for t in train_tasks if t.seed_scaffold}
    dev_scafs = {t.seed_scaffold for t in dev_tasks if t.seed_scaffold}
    test_scafs = {t.seed_scaffold for t in test_tasks if t.seed_scaffold}

    return {
        "source": source,
        "split_method": split_method,
        "splits": {
            "train": _split_summary(train_tasks),
            "dev": _split_summary(dev_tasks),
            "test": _split_summary(test_tasks),
        },
        "scaffold_overlap": {
            "train_dev": len(train_scafs & dev_scafs),
            "train_test": len(train_scafs & test_scafs),
            "dev_test": len(dev_scafs & test_scafs),
        },
    }


def _extract_shuffled_smiles(ds: Any, dataset_label: str, max_scan: int, seed: int) -> list[str]:
    smiles_col = next((c for c in _SMILES_COLUMN_CANDIDATES if c in ds.column_names), None)
    if smiles_col is None:
        raise ValueError(f"Could not find SMILES column in {dataset_label}; columns={ds.column_names}")

    ds = ds.shuffle(seed=seed)
    limit = len(ds) if max_scan <= 0 else min(len(ds), max_scan)
    if limit < len(ds):
        ds = ds.select(range(limit))
    # Fast bulk column extraction (orders of magnitude faster than row-by-row indexing)
    return [str(s).strip() for s in ds[smiles_col] if s]


def _load_modelscope_zinc_smiles(
    max_scan: int,
    seed: int,
    *,
    dataset_id: str = DEFAULT_MS_ZINC_DATASET,
    filename: str = DEFAULT_MS_ZINC_FILE,
) -> tuple[list[str], str]:
    """Download the verbatim ZINC-250k CSV mirror from ModelScope (cached locally, no extra SDK required)."""
    from datasets import load_dataset

    cache_root = Path(os.environ.get("MOLOPT_CACHE_DIR") or (Path.home() / ".cache" / "molopt"))
    cache_path = cache_root / "datasets" / dataset_id.replace("/", "__") / filename
    if not cache_path.is_file() or cache_path.stat().st_size == 0:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://modelscope.cn/datasets/{dataset_id}/resolve/master/{filename}"
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "molopt-agent/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_fh:
                total_bytes = int(resp.headers.get("Content-Length") or 0) or None
                with tqdm(total=total_bytes, unit="B", unit_scale=True, desc=f"Downloading {filename}") as pbar:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        pbar.update(len(chunk))
            os.replace(tmp_path, cache_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    label = f"modelscope:{dataset_id}"
    ds = load_dataset("csv", data_files=str(cache_path), split="train")
    return _extract_shuffled_smiles(ds, label, max_scan=max_scan, seed=seed), label


def _load_hf_smiles(dataset_candidates: tuple[str, ...], max_scan: int, seed: int) -> tuple[list[str], str]:
    from datasets import load_dataset

    last_exc: Exception | None = None
    for hf_dataset in dataset_candidates:
        try:
            ds = load_dataset(hf_dataset, split="train")
            return _extract_shuffled_smiles(ds, hf_dataset, max_scan=max_scan, seed=seed), hf_dataset
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


def _load_smiles_file(path: Path) -> list[str]:
    """Load SMILES from .smi/.smiles/.txt or .csv/.tsv (auto-detecting SMILES column)."""
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        delimiter = "\t" if suffix == ".tsv" else ","
        smiles_list: list[str] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            fieldnames = reader.fieldnames or []
            smiles_col = next((c for c in _SMILES_COLUMN_CANDIDATES if c in fieldnames), None)
            if smiles_col is None and fieldnames:
                smiles_col = fieldnames[0]
            if smiles_col is None:
                return []
            for row in reader:
                val = (row.get(smiles_col) or "").strip()
                if val:
                    smiles_list.append(val)
        return smiles_list

    smiles_list = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            token = stripped.split()[0]
            if not smiles_list and token.lower() in {"smiles", "canonical_smiles", "isomeric_smiles"}:
                continue
            smiles_list.append(token)
    return smiles_list


def _dock_smiles_worker(args: tuple[str, str]) -> tuple[str, float | None]:
    """Worker for parallel baseline docking during dataset preparation."""
    smiles, target_json_str = args
    target = DockingTargetConfig.from_json(target_json_str)
    engine = VinaDockingEngine(target, cpu_per_dock=1)
    res = engine.dock_smiles(smiles)
    return smiles, (res.affinity_kcal if res.valid else None)


def _attach_baseline_docking(
    candidates: list[MolOptTask],
    *,
    docking_target_path: str,
    target_docking: float,
    min_seed_docking: float,
    max_seed_docking: float,
    min_docking_gain: float,
    max_mw: float,
    needed_count: int,
    max_dock_candidates: int,
    workers: int,
) -> list[MolOptTask]:
    """Run streaming parallel AutoDock Vina baseline docking until `needed_count` (+15% buffer) leads match."""
    target_cfg = DockingTargetConfig.from_json(docking_target_path)
    target_label = target_cfg.description or target_cfg.name
    goal_hits = int(round(needed_count * 1.15))
    scan_limit = min(len(candidates), max(max_dock_candidates, goal_hits))
    batch_size = max(workers * 16, 128)

    print(
        f"Streaming baseline AutoDock Vina docking into {target_cfg.name} "
        f"(goal={goal_hits} hits, max_dock={scan_limit}, workers={workers}, "
        f"range=[{min_seed_docking:.1f}, {max_seed_docking:.1f}] kcal/mol)..."
    )

    docked_tasks: list[MolOptTask] = []
    docked_total = 0

    def _collect_batch(batch: list[MolOptTask], results: Iterable[tuple[str, float | None]]) -> None:
        scores = {smi: aff for smi, aff in results if aff is not None}
        for t in batch:
            aff = scores.get(t.seed_smiles)
            if aff is None:
                continue
            if not (min_seed_docking <= aff <= max_seed_docking):
                continue
            docked_tasks.append(
                MolOptTask(
                    task_id=t.task_id,
                    seed_smiles=t.seed_smiles,
                    seed_qed=t.seed_qed,
                    seed_logp=t.seed_logp,
                    seed_sa=t.seed_sa,
                    seed_mw=t.seed_mw,
                    seed_alerts=t.seed_alerts,
                    target_qed=t.target_qed,
                    min_tanimoto=t.min_tanimoto,
                    logp_min=t.logp_min,
                    logp_max=t.logp_max,
                    max_sa=t.max_sa,
                    source=t.source,
                    seed_scaffold=t.seed_scaffold,
                    docking_target=docking_target_path,
                    docking_target_name=target_label,
                    seed_docking=aff,
                    target_docking=target_docking,
                    min_docking_gain=min_docking_gain,
                    max_mw=max_mw,
                )
            )

    pbar = tqdm(total=goal_hits, desc=f"Matched seeds ({target_cfg.name})", unit="hit")
    try:
        pool_ctx = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            for offset in range(0, scan_limit, batch_size):
                if len(docked_tasks) >= goal_hits:
                    break
                batch = candidates[offset : min(offset + batch_size, scan_limit)]
                work_items = [(t.seed_smiles, docking_target_path) for t in batch]
                before = len(docked_tasks)
                if pool_ctx is not None and len(work_items) > 4:
                    batch_res = list(pool_ctx.map(_dock_smiles_worker, work_items))
                else:
                    batch_res = [_dock_smiles_worker(item) for item in work_items]
                docked_total += len(batch)
                _collect_batch(batch, batch_res)
                gained = len(docked_tasks) - before
                pbar.update(min(gained, max(0, goal_hits - pbar.n)))
                pbar.set_postfix(docked=docked_total, hit_rate=f"{len(docked_tasks)/max(docked_total,1):.0%}")
        finally:
            if pool_ctx is not None:
                pool_ctx.shutdown(wait=True)
    finally:
        pbar.close()

    print(
        f"Baseline docking finished: {len(docked_tasks)} matched / {docked_total} docked "
        f"({len(docked_tasks)/max(docked_total,1):.1%} hit rate)."
    )
    return docked_tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MolOpt-Agent train/dev/test JSONL datasets")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment config file (e.g. configs/v1.yaml or configs/v2.yaml). CLI flags override config.",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "zinc", "guacamol", "curated"),
        default="auto",
        help="'auto' tries ZINC-250k on ModelScope, then HuggingFace, and falls back to curated offline seeds.",
    )
    parser.add_argument(
        "--hf-dataset",
        default=None,
        help="Optional HuggingFace dataset ID override (defaults: ZINC-250k or GuacaMol).",
    )
    parser.add_argument(
        "--smiles-file",
        type=Path,
        default=None,
        help="Optional local .smi/.smiles/.txt/.csv/.tsv file with SMILES (e.g. GuacaMol or target lead library).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory for JSONL files.")
    parser.add_argument("--train-size", type=int, default=200, help="Number of training tasks.")
    parser.add_argument("--dev-size", type=int, default=30, help="Number of dev tasks.")
    parser.add_argument("--test-size", type=int, default=40, help="Number of test tasks.")
    parser.add_argument(
        "--max-scan",
        type=int,
        default=0,
        help="Max rows to scan from HuggingFace dataset (0 = full dataset distribution).",
    )
    parser.add_argument(
        "--split-method",
        choices=("scaffold", "random"),
        default="scaffold",
        help="Dataset split strategy: Bemis-Murcko scaffold split (zero leakage, default) or random.",
    )
    parser.add_argument(
        "--max-per-scaffold",
        type=int,
        default=5,
        help="Max seed molecules kept per unique Bemis-Murcko scaffold (0 = unlimited).",
    )
    parser.add_argument(
        "--stratify-qed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Balance selected leads uniformly across seed QED bins for full-distribution coverage.",
    )
    parser.add_argument("--num-qed-bins", type=int, default=5, help="Number of QED stratification bins.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="Parallel CPU workers for RDKit screening on large datasets.",
    )
    parser.add_argument("--min-seed-qed", type=float, default=0.25, help="Minimum seed QED.")
    parser.add_argument("--max-seed-qed", type=float, default=0.62, help="Maximum seed QED (ensures headroom).")
    parser.add_argument("--min-seed-logp", type=float, default=None, help="Optional minimum seed LogP pre-filter.")
    parser.add_argument("--max-seed-logp", type=float, default=None, help="Optional maximum seed LogP pre-filter.")
    parser.add_argument("--max-seed-sa", type=float, default=None, help="Optional maximum seed SA Score pre-filter.")
    parser.add_argument("--min-heavy", type=int, default=12, help="Minimum heavy atom count.")
    parser.add_argument("--max-heavy", type=int, default=38, help="Maximum heavy atom count.")
    parser.add_argument("--target-qed", type=float, default=0.80, help="Optimization target QED.")
    parser.add_argument("--min-tanimoto", type=float, default=0.40, help="Minimum Morgan Tanimoto similarity.")
    parser.add_argument("--logp-min", type=float, default=1.0, help="Target LogP lower bound.")
    parser.add_argument("--logp-max", type=float, default=3.5, help="Target LogP upper bound.")
    parser.add_argument("--max-sa", type=float, default=3.5, help="Maximum allowed SA Score.")
    parser.add_argument(
        "--exclude-acyclic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop acyclic molecules without a Bemis-Murcko ring scaffold.",
    )
    parser.add_argument(
        "--docking-target",
        default=None,
        help="Optional AutoDock Vina target.json path (e.g. targets/egfr_1m17/target.json) for B1 3D docking tasks.",
    )
    parser.add_argument("--target-docking", type=float, default=-8.2, help="Target Vina docking score ceiling (kcal/mol).")
    parser.add_argument("--min-seed-docking", type=float, default=-7.4, help="Strongest allowed seed docking score (ensures headroom).")
    parser.add_argument("--max-seed-docking", type=float, default=-5.0, help="Weakest allowed seed docking score (ensures pocket fit).")
    parser.add_argument("--min-docking-gain", type=float, default=0.6, help="Minimum required binding improvement vs seed (kcal/mol).")
    parser.add_argument("--max-dock-candidates", type=int, default=3500, help="Max pre-filtered candidates to dock during baseline preparation.")
    parser.add_argument("--max-mw", type=float, default=500.0, help="Lipinski molecular weight ceiling (Da) to prevent MW hacking.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and splitting.")
    return parse_args_with_config(parser, section="data", argv=argv)


def main() -> None:
    args = parse_args()
    total_needed = args.train_size + args.dev_size + args.test_size

    source_name = args.source
    smiles_pool: list[str] = []

    if args.smiles_file is not None:
        source_name = args.smiles_file.stem
        smiles_pool = _load_smiles_file(args.smiles_file)
        print(f"Loaded {len(smiles_pool)} raw SMILES from {args.smiles_file}")
    elif args.source in ("auto", "zinc"):
        candidates = (args.hf_dataset,) if args.hf_dataset else DEFAULT_ZINC_DATASETS
        loaded = False
        last_exc: Exception | None = None
        if not args.hf_dataset:
            try:
                print(f"Loading ZINC-250k from ModelScope ({DEFAULT_MS_ZINC_DATASET})...")
                smiles_pool, used_ds = _load_modelscope_zinc_smiles(max_scan=args.max_scan, seed=args.seed)
                source_name = "zinc250k"
                print(f"Loaded {len(smiles_pool)} raw SMILES from {used_ds} (max_scan={args.max_scan})")
                loaded = True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                print(f"ModelScope ZINC download unavailable ({exc}); trying HuggingFace ({candidates[0]})...")
        if not loaded:
            try:
                print(f"Loading ZINC-250k from HuggingFace ({candidates[0]})...")
                smiles_pool, used_ds = _load_hf_smiles(candidates, max_scan=args.max_scan, seed=args.seed)
                source_name = "zinc250k"
                print(f"Loaded {len(smiles_pool)} raw SMILES from {used_ds} (max_scan={args.max_scan})")
            except Exception as exc:  # noqa: BLE001
                if args.source == "zinc":
                    raise exc from last_exc
                print(f"Remote ZINC download unavailable ({exc}); falling back to curated offline seed library.")
                smiles_pool = list(CURATED_SEED_SMILES)
                source_name = "curated"
    elif args.source == "guacamol":
        candidates = (args.hf_dataset,) if args.hf_dataset else DEFAULT_GUACAMOL_DATASETS
        print(f"Loading GuacaMol from HuggingFace ({candidates[0]})...")
        smiles_pool, used_ds = _load_hf_smiles(candidates, max_scan=args.max_scan, seed=args.seed)
        source_name = "guacamol"
        print(f"Loaded {len(smiles_pool)} raw SMILES from {used_ds}")
    else:
        smiles_pool = list(CURATED_SEED_SMILES)
        source_name = "curated"

    # When stratifying or using scaffold diversity caps over a large pool, screen the full scanned pool
    screen_cap = None if (args.stratify_qed or args.max_per_scaffold > 0 or args.split_method == "scaffold") else total_needed

    all_filtered = _build_tasks_from_smiles(
        smiles_iter=smiles_pool,
        source_name=source_name,
        max_count=screen_cap,
        min_qed=args.min_seed_qed,
        max_qed=args.max_seed_qed,
        min_heavy=args.min_heavy,
        max_heavy=args.max_heavy,
        target_qed=args.target_qed,
        min_tanimoto=args.min_tanimoto,
        logp_min=args.logp_min,
        logp_max=args.logp_max,
        max_sa=args.max_sa,
        min_seed_logp=args.min_seed_logp,
        max_seed_logp=args.max_seed_logp,
        max_seed_sa=args.max_seed_sa,
        workers=max(1, args.workers),
        show_progress=True,
    )

    if not all_filtered:
        raise RuntimeError("No valid seed molecules matched the filter criteria.")

    if args.exclude_acyclic or args.docking_target:
        before_n = len(all_filtered)
        all_filtered = [t for t in all_filtered if t.seed_scaffold]
        print(f"Kept {len(all_filtered)}/{before_n} cyclic ring-scaffold candidates.")

    print(
        f"Filtered {len(all_filtered)} valid seed molecules "
        f"({len({t.seed_scaffold for t in all_filtered if t.seed_scaffold})} unique Murcko scaffolds)"
    )

    # Select chemically diverse, QED-balanced pool
    if args.docking_target:
        pre_dock_pool = select_diverse_pool(
            all_filtered,
            target_count=max(args.max_dock_candidates, int(round(total_needed * 3.0))),
            max_per_scaffold=args.max_per_scaffold,
            stratify_qed=args.stratify_qed,
            num_qed_bins=args.num_qed_bins,
            seed=args.seed,
        )
        tasks = _attach_baseline_docking(
            pre_dock_pool,
            docking_target_path=str(args.docking_target),
            target_docking=args.target_docking,
            min_seed_docking=args.min_seed_docking,
            max_seed_docking=args.max_seed_docking,
            min_docking_gain=args.min_docking_gain,
            max_mw=args.max_mw,
            needed_count=total_needed,
            max_dock_candidates=args.max_dock_candidates,
            workers=max(1, args.workers),
        )
        if not tasks:
            raise RuntimeError("No candidates matched the docking affinity headroom filter.")
        print(
            f"Docked leads matching [{args.min_seed_docking:.1f}, {args.max_seed_docking:.1f}] kcal/mol: "
            f"{len(tasks)} ({len({t.seed_scaffold for t in tasks if t.seed_scaffold})} unique Murcko scaffolds)"
        )
    else:
        pool_target = int(round(total_needed * 1.08)) if args.split_method == "scaffold" else total_needed
        tasks = select_diverse_pool(
            all_filtered,
            target_count=pool_target,
            max_per_scaffold=args.max_per_scaffold,
            stratify_qed=args.stratify_qed,
            num_qed_bins=args.num_qed_bins,
            seed=args.seed,
        )

    if len(tasks) < total_needed:
        n = len(tasks)
        n_test = max(4, round(n * 0.20))
        n_dev = max(4, round(n * 0.15))
        n_train = max(1, n - n_dev - n_test)
        print(
            f"Note: {n} diverse filtered molecules available (< requested {total_needed}); "
            f"splitting proportionally into train={n_train}, dev={n_dev}, test={n_test}."
        )
    else:
        n_train, n_dev, n_test = args.train_size, args.dev_size, args.test_size

    if args.split_method == "scaffold":
        train_tasks, dev_tasks, test_tasks = scaffold_split_tasks(
            tasks,
            n_train=n_train,
            n_dev=n_dev,
            n_test=n_test,
            seed=args.seed,
        )
    else:
        rng = random.Random(args.seed)
        rng.shuffle(tasks)
        train_tasks = tasks[:n_train]
        dev_tasks = tasks[n_train : n_train + n_dev]
        test_tasks = tasks[n_train + n_dev : n_train + n_dev + n_test]

    # Re-index task IDs cleanly per final dataset
    def _reindex(items: list[MolOptTask], offset: int) -> list[MolOptTask]:
        return [
            MolOptTask(
                task_id=f"{source_name}_{offset + idx:05d}",
                seed_smiles=t.seed_smiles,
                seed_qed=t.seed_qed,
                seed_logp=t.seed_logp,
                seed_sa=t.seed_sa,
                seed_mw=t.seed_mw,
                seed_alerts=t.seed_alerts,
                target_qed=t.target_qed,
                min_tanimoto=t.min_tanimoto,
                logp_min=t.logp_min,
                logp_max=t.logp_max,
                max_sa=t.max_sa,
                source=t.source,
                seed_scaffold=t.seed_scaffold,
                docking_target=t.docking_target,
                docking_target_name=t.docking_target_name,
                seed_docking=t.seed_docking,
                target_docking=t.target_docking,
                min_docking_gain=t.min_docking_gain,
                max_mw=t.max_mw,
            )
            for idx, t in enumerate(items)
        ]

    train_tasks = _reindex(train_tasks, 0)
    dev_tasks = _reindex(dev_tasks, len(train_tasks))
    test_tasks = _reindex(test_tasks, len(train_tasks) + len(dev_tasks))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_tasks_jsonl(train_tasks, args.output_dir / "train.jsonl")
    save_tasks_jsonl(dev_tasks, args.output_dir / "dev.jsonl")
    save_tasks_jsonl(test_tasks, args.output_dir / "test.jsonl")

    stats = compute_dataset_stats(
        train_tasks,
        dev_tasks,
        test_tasks,
        source=source_name,
        split_method=args.split_method,
    )
    stats_path = args.output_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    overlap = stats["scaffold_overlap"]
    print(
        f"Saved datasets to {args.output_dir}/ | split={args.split_method} | "
        f"train={len(train_tasks)} ({stats['splits']['train']['unique_scaffolds']} scafs), "
        f"dev={len(dev_tasks)} ({stats['splits']['dev']['unique_scaffolds']} scafs), "
        f"test={len(test_tasks)} ({stats['splits']['test']['unique_scaffolds']} scafs) | "
        f"scaffold overlap (tr/dev={overlap['train_dev']}, tr/te={overlap['train_test']}, dev/te={overlap['dev_test']})"
    )
    print(f"Dataset stats written to: {stats_path}")


if __name__ == "__main__":
    main()
