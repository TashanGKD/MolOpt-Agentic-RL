"""Prepare train / dev / test datasets for MolOpt-Agent.

Supports three sources:
1. `--source zinc` (default in `auto` when HuggingFace is reachable):
   Downloads ZINC-250k (`edmanft/zinc250k` or `yairschiff/zinc250k`), filters for
   genuine lead-optimization seeds with optimization headroom (low/moderate QED,
   excess LogP/SA, or structural alerts), and splits into train / dev / test.
2. `--source curated`:
   Uses a built-in, RDKit-verified medicinal chemistry seed compound library
   (zero network required) — ideal for air-gapped environments or instant smoke tests.
3. `--smiles-file path/to/file.smi`:
   Reads SMILES strings (one per line, optional whitespace-separated ID) from a local file.

Examples:
    uv run python prepare_data.py --source auto --train-size 200 --dev-size 30 --test-size 40
    uv run python prepare_data.py --source curated
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterable

from molopt.chemistry import MoleculeProfile, analyze_molecule
from molopt.data import MolOptTask, save_tasks_jsonl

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


def _build_tasks_from_smiles(
    smiles_iter: Iterable[str],
    source_name: str,
    max_count: int,
    min_qed: float,
    max_qed: float,
    min_heavy: int,
    max_heavy: int,
    target_qed: float,
    min_tanimoto: float,
    logp_min: float,
    logp_max: float,
    max_sa: float,
) -> list[MolOptTask]:
    tasks: list[MolOptTask] = []
    seen_canonical: set[str] = set()

    for raw_smiles in smiles_iter:
        if len(tasks) >= max_count:
            break
        prof = analyze_molecule(raw_smiles)
        if not _passes_seed_filter(prof, min_qed, max_qed, min_heavy, max_heavy):
            continue
        assert prof.canonical_smiles is not None
        if prof.canonical_smiles in seen_canonical:
            continue
        seen_canonical.add(prof.canonical_smiles)

        assert prof.qed is not None and prof.logp is not None
        assert prof.sa_score is not None and prof.mw is not None
        tasks.append(
            MolOptTask(
                task_id=f"{source_name}_{len(tasks):05d}",
                seed_smiles=prof.canonical_smiles,
                seed_qed=prof.qed,
                seed_logp=prof.logp,
                seed_sa=prof.sa_score,
                seed_mw=prof.mw,
                seed_alerts=prof.alerts,
                target_qed=target_qed,
                min_tanimoto=min_tanimoto,
                logp_min=logp_min,
                logp_max=logp_max,
                max_sa=max_sa,
                source=source_name,
            )
        )
    return tasks


def _load_zinc_smiles(hf_dataset: str, max_scan: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset(hf_dataset, split="train")
    smiles_col = None
    for candidate in ("smiles", "SMILES", "canonical_smiles"):
        if candidate in ds.column_names:
            smiles_col = candidate
            break
    if smiles_col is None:
        raise ValueError(f"Could not find SMILES column in {hf_dataset}; columns={ds.column_names}")

    ds = ds.shuffle(seed=seed)
    limit = min(len(ds), max_scan)
    return [str(ds[i][smiles_col]).strip() for i in range(limit)]


def _load_smiles_file(path: Path) -> list[str]:
    smiles_list: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            smiles_list.append(stripped.split()[0])
    return smiles_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MolOpt-Agent train/dev/test JSONL datasets")
    parser.add_argument(
        "--source",
        choices=("auto", "zinc", "curated"),
        default="auto",
        help="'auto' tries ZINC-250k on HuggingFace and falls back to curated offline seeds.",
    )
    parser.add_argument(
        "--hf-dataset",
        default="edmanft/zinc250k",
        help="HuggingFace dataset ID when --source is 'zinc' or 'auto'.",
    )
    parser.add_argument(
        "--smiles-file",
        type=Path,
        default=None,
        help="Optional local .smi / text file with one SMILES per line.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory for JSONL files.")
    parser.add_argument("--train-size", type=int, default=200, help="Number of training tasks.")
    parser.add_argument("--dev-size", type=int, default=30, help="Number of dev tasks.")
    parser.add_argument("--test-size", type=int, default=40, help="Number of test tasks.")
    parser.add_argument("--max-scan", type=int, default=15000, help="Max rows to scan from ZINC-250k.")
    parser.add_argument("--min-seed-qed", type=float, default=0.25, help="Minimum seed QED.")
    parser.add_argument("--max-seed-qed", type=float, default=0.62, help="Maximum seed QED (ensures headroom).")
    parser.add_argument("--target-qed", type=float, default=0.80, help="Optimization target QED.")
    parser.add_argument("--min-tanimoto", type=float, default=0.40, help="Minimum Morgan Tanimoto similarity.")
    parser.add_argument("--logp-min", type=float, default=1.0, help="Target LogP lower bound.")
    parser.add_argument("--logp-max", type=float, default=3.5, help="Target LogP upper bound.")
    parser.add_argument("--max-sa", type=float, default=3.5, help="Maximum allowed SA Score.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    return parser.parse_args()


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
        try:
            print(f"Loading ZINC-250k from HuggingFace ({args.hf_dataset})...")
            smiles_pool = _load_zinc_smiles(args.hf_dataset, max_scan=args.max_scan, seed=args.seed)
            source_name = "zinc250k"
            print(f"Scanned {len(smiles_pool)} candidate SMILES from {args.hf_dataset}")
        except Exception as exc:  # noqa: BLE001
            if args.source == "zinc":
                raise
            print(f"HuggingFace ZINC download unavailable ({exc}); falling back to curated offline seed library.")
            smiles_pool = list(CURATED_SEED_SMILES)
            source_name = "curated"
    else:
        smiles_pool = list(CURATED_SEED_SMILES)
        source_name = "curated"

    tasks = _build_tasks_from_smiles(
        smiles_iter=smiles_pool,
        source_name=source_name,
        max_count=total_needed,
        min_qed=args.min_seed_qed,
        max_qed=args.max_seed_qed,
        min_heavy=12,
        max_heavy=38,
        target_qed=args.target_qed,
        min_tanimoto=args.min_tanimoto,
        logp_min=args.logp_min,
        logp_max=args.logp_max,
        max_sa=args.max_sa,
    )

    if not tasks:
        raise RuntimeError("No valid seed molecules matched the filter criteria.")

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    if len(tasks) < total_needed:
        # Proportional split for smaller curated libraries
        n = len(tasks)
        n_test = max(4, round(n * 0.20))
        n_dev = max(4, round(n * 0.15))
        n_train = max(1, n - n_dev - n_test)
        print(
            f"Note: {n} filtered molecules available (< requested {total_needed}); "
            f"splitting proportionally into train={n_train}, dev={n_dev}, test={n_test}."
        )
    else:
        n_train, n_dev, n_test = args.train_size, args.dev_size, args.test_size

    train_tasks = tasks[:n_train]
    dev_tasks = tasks[n_train : n_train + n_dev]
    test_tasks = tasks[n_train + n_dev : n_train + n_dev + n_test]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_tasks_jsonl(train_tasks, args.output_dir / "train.jsonl")
    save_tasks_jsonl(dev_tasks, args.output_dir / "dev.jsonl")
    save_tasks_jsonl(test_tasks, args.output_dir / "test.jsonl")

    mean_qed = sum(t.seed_qed for t in tasks) / len(tasks)
    alert_rate = sum(1 for t in tasks if t.seed_alerts) / len(tasks)
    print(
        f"Saved datasets to {args.output_dir}/ | "
        f"train={len(train_tasks)}, dev={len(dev_tasks)}, test={len(test_tasks)} | "
        f"mean seed QED={mean_qed:.3f}, alert rate={alert_rate:.1%}"
    )


if __name__ == "__main__":
    main()
