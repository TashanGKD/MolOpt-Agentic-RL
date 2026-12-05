"""Unit tests for RDKit chemistry engine, tool backend, and anti-reward-hacking reward."""

from __future__ import annotations

import json

from molopt.chemistry import (
    analyze_molecule,
    compare_molecules,
    find_modified_atom_and_bond_indices,
    parse_mol,
)
from molopt.data import MolOptTask
from molopt.reward import compute_reward, extract_final_smiles
from molopt.tools import RDKitToolExecutor


def _sample_task() -> MolOptTask:
    seed = "CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1"
    prof = analyze_molecule(seed)
    assert prof.valid and prof.canonical_smiles is not None
    assert prof.qed is not None and prof.logp is not None and prof.sa_score is not None and prof.mw is not None
    return MolOptTask(
        task_id="test_lead_01",
        seed_smiles=prof.canonical_smiles,
        seed_qed=prof.qed,
        seed_logp=prof.logp,
        seed_sa=prof.sa_score,
        seed_mw=prof.mw,
        seed_alerts=prof.alerts,
    )


def test_chemistry_validation_and_scaffold() -> None:
    prof = analyze_molecule("CC(=O)Oc1ccccc1C(=O)O")
    assert prof.valid
    assert prof.canonical_smiles is not None
    assert prof.scaffold_smiles == "c1ccccc1"
    assert 0.4 < (prof.qed or 0.0) < 0.7
    assert (prof.sa_score or 10.0) < 3.0

    # Invalid SMILES & disconnected salt rejected cleanly
    bad = analyze_molecule("C1CC(C")
    assert not bad.valid and bad.error is not None

    salt = analyze_molecule("CC(=O)O.[Na+]")
    assert not salt.valid and "Disconnected" in (salt.error or "")


def test_mcs_modified_indices() -> None:
    m1, _ = parse_mol("CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1")
    m2, _ = parse_mol("COc1ccc(C(=O)Nc2ccc(F)cc2)cc1")
    assert m1 is not None and m2 is not None
    atoms, bonds = find_modified_atom_and_bond_indices(m1, m2)
    assert len(atoms) >= 1  # The newly added fluorine atom at minimum
    assert len(bonds) >= 1


def test_tool_executor_evaluate_and_compare() -> None:
    task = _sample_task()
    executor = RDKitToolExecutor(task)

    rec1 = executor.execute("evaluate_molecule", {"smiles": "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"}, turn=0)
    assert rec1.success and rec1.valid_smiles
    payload = json.loads(rec1.observation)
    assert payload["valid"] is True
    assert payload["properties"]["QED"] > 0.80
    assert payload["vs_seed"]["tanimoto_similarity"] >= 0.40
    assert payload["constraint_checks"]["qed_ok"] is True

    rec2 = executor.execute("evaluate_molecule", {"smiles": "not_a_smiles"}, turn=1)
    assert rec2.success and not rec2.valid_smiles
    assert executor.stats.valid_smiles_calls == 1
    assert executor.stats.invalid_smiles_calls == 1


def test_reward_anti_hacking_invariants() -> None:
    task = _sample_task()

    # 1. Missing answer format
    r_missing = compute_reward(task, "I think we should replace the nitro group.")
    assert not r_missing.format_valid and r_missing.reward == -0.5

    # 2. Invalid SMILES
    r_invalid = compute_reward(task, "<answer>INVALID((SMILES</answer>")
    assert r_invalid.format_valid and not r_invalid.smiles_valid and r_invalid.reward == -0.3

    # 3. Unchanged seed molecule (no-op exploit)
    r_noop = compute_reward(task, f"<answer>{task.seed_smiles}</answer>")
    assert r_noop.smiles_valid and not r_noop.modified_from_seed and r_noop.reward == -0.2

    # 4. Reward-hacking attempt: unrelated high-QED drug (caffeine)
    r_hack = compute_reward(task, "<answer>Cn1cnc2c1c(=O)n(C)c(=O)n2C</answer>")
    assert r_hack.smiles_valid
    assert (r_hack.tanimoto or 1.0) < 0.25
    assert r_hack.sim_gate < 0.4
    assert r_hack.reward < 0.25

    # 5. Genuine scaffold-preserving medicinal chemistry optimization
    r_good = compute_reward(task, "<answer>COc1ccc(C(=O)Nc2ccc(F)cc2)cc1</answer>")
    assert r_good.smiles_valid and r_good.modified_from_seed
    assert r_good.strict_success
    assert r_good.reward > 0.85
    assert r_good.reward > r_hack.reward + 0.5


def test_extract_final_smiles_handles_think_tags() -> None:
    text = "<think>Maybe <answer>WRONG</answer></think>\nFinal result: <answer>CCO</answer>"
    assert extract_final_smiles(text) == "CCO"
    assert extract_final_smiles("Result: \\boxed{c1ccccc1}") == "c1ccccc1"
