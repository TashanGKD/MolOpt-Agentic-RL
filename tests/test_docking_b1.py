"""Unit tests for Route B1: AutoDock Vina 3D protein-ligand docking subsystem."""

from __future__ import annotations

import json
from pathlib import Path

from molopt.chemistry import analyze_molecule
from molopt.data import MolOptTask
from molopt.docking import DockingResult, DockingTargetConfig, mol_to_ligand_pdbqt, parse_vina_affinity, smiles_to_3d_mol
from molopt.protocol import format_task_user_prompt, get_tool_schemas
from molopt.reward import compute_reward
from molopt.tools import RDKitToolExecutor


class _MockDockingEngine:
    """Deterministic offline mock of VinaDockingEngine for fast unit tests."""

    def __init__(self, score_map: dict[str, float]) -> None:
        self.score_map = score_map
        self.target = DockingTargetConfig(
            name="egfr_1m17",
            pdb_id="1M17",
            receptor_pdbqt=Path("targets/egfr_1m17/receptor.pdbqt"),
            receptor_pdb=Path("targets/egfr_1m17/receptor.pdb"),
            center=(22.0, 0.3, 52.8),
            size=(22.0, 22.0, 22.0),
            description="EGFR 1M17 mock",
        )

    def dock_smiles(self, smiles: str) -> DockingResult:
        prof = analyze_molecule(smiles)
        if not prof.valid or prof.canonical_smiles is None or prof.heavy_atoms is None:
            return DockingResult(valid=False, target_name="egfr_1m17", error="Invalid SMILES")
        aff = self.score_map.get(prof.canonical_smiles, -7.0)
        return DockingResult(
            valid=True,
            target_name="egfr_1m17",
            canonical_smiles=prof.canonical_smiles,
            affinity_kcal=aff,
            ligand_efficiency=round(-aff / max(prof.heavy_atoms, 1), 4),
            heavy_atoms=prof.heavy_atoms,
            latency_ms=1.0,
        )


def _make_docking_task() -> MolOptTask:
    # Real quinazoline lead analog of Erlotinib
    seed = "COc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1OC"
    prof = analyze_molecule(seed)
    assert prof.valid and prof.canonical_smiles and prof.qed and prof.logp and prof.sa_score and prof.mw
    return MolOptTask(
        task_id="egfr_test_001",
        seed_smiles=prof.canonical_smiles,
        seed_qed=prof.qed,
        seed_logp=prof.logp,
        seed_sa=prof.sa_score,
        seed_mw=prof.mw,
        seed_alerts=prof.alerts,
        target_qed=0.65,
        min_tanimoto=0.40,
        logp_min=1.0,
        logp_max=4.5,
        max_sa=3.5,
        max_mw=500.0,
        source="zinc250k",
        seed_scaffold=prof.scaffold_smiles or "",
        docking_target="targets/egfr_1m17/target.json",
        docking_target_name="Human EGFR Kinase (PDB: 1M17)",
        seed_docking=-6.8,
        target_docking=-8.2,
        min_docking_gain=0.6,
    )


def test_3d_conformer_pdbqt_and_vina_output_parsing() -> None:
    mol_h, err = smiles_to_3d_mol("COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC")
    assert err is None and mol_h is not None
    pdbqt, p_err = mol_to_ligand_pdbqt(mol_h)
    assert p_err is None and pdbqt is not None
    assert "ROOT" in pdbqt and "ENDROOT" in pdbqt and "ATOM" in pdbqt

    assert parse_vina_affinity("", "REMARK VINA RESULT:   -8.742      0.000      0.000\n") == -8.742
    stdout_sample = "mode |   affinity | dist from best mode\n   1       -9.123      0.000      0.000\n"
    assert parse_vina_affinity(stdout_sample) == -9.123


def test_docking_protocol_tools_and_anti_hacking_reward() -> None:
    task = _make_docking_task()
    assert task.is_docking_task

    schemas = get_tool_schemas(task)
    names = [s["function"]["name"] for s in schemas]
    assert names == ["evaluate_molecule", "dock_molecule", "compare_molecules"]

    prompt = format_task_user_prompt(task, max_tool_calls=6)
    assert "Human EGFR Kinase (PDB: 1M17)" in prompt
    assert "-6.80 kcal/mol" in prompt and "<= -8.20 kcal/mol" in prompt

    good_smi = analyze_molecule("COc1cc2ncnc(Nc3cccc(F)c3)c2cc1OC").canonical_smiles
    weak_smi = analyze_molecule("COc1cc2ncnc(Nc3ccccc3)c2cc1OC").canonical_smiles
    assert good_smi and weak_smi

    mock_engine = _MockDockingEngine({good_smi: -8.9, weak_smi: -6.1})
    executor = RDKitToolExecutor(task, docking_engine=mock_engine)  # type: ignore[arg-type]

    rec = executor.execute("dock_molecule", {"smiles": good_smi}, turn=0)
    assert rec.success and rec.valid_smiles and executor.stats.docking_calls == 1
    payload = json.loads(rec.observation)
    assert payload["docking"]["affinity_kcal"] == -8.9
    assert payload["docking"]["delta_affinity_kcal"] == -2.1
    assert payload["constraint_checks"]["docking_ok"] is True

    # Reward: strong binder passes all constraints
    r_good = compute_reward(task, f"<answer>{good_smi}</answer>", docking_engine=mock_engine)  # type: ignore[arg-type]
    assert r_good.strict_success
    assert r_good.docking_score == -8.9 and r_good.delta_docking == -2.1
    assert r_good.reward > 0.90

    # Reward: weaker binder than seed gets penalized vs strong binder
    r_weak = compute_reward(task, f"<answer>{weak_smi}</answer>", docking_engine=mock_engine)  # type: ignore[arg-type]
    assert not r_weak.strict_success
    assert r_weak.reward < r_good.reward - 0.30

    # Reward: unchanged seed still returns -0.2
    r_noop = compute_reward(task, f"<answer>{task.seed_smiles}</answer>", docking_engine=mock_engine)  # type: ignore[arg-type]
    assert r_noop.reward == -0.2


def test_v4_egfr_4b_yaml_config_loads_cleanly() -> None:
    import eval as eval_mod
    import prepare_data
    import train

    d = prepare_data.parse_args(["--config", "configs/v4_egfr_4b.yaml"])
    t = train.parse_args(["--config", "configs/v4_egfr_4b.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v4_egfr_4b.yaml"])

    assert d.docking_target == "targets/egfr_1m17/target.json"
    assert d.output_dir == Path("data/v4_egfr") and d.exclude_acyclic is True
    assert d.target_docking == -8.2 and d.min_docking_gain == 0.6
    assert t.base_model == "Qwen/Qwen3.5-4B" and t.output_dir == Path("outputs/v4_egfr_4b")
    assert t.steps == 60 and t.kl_coef == 0.015 and t.normalize_adv_std is True
    assert t.swanlab_experiment_name == "v4-egfr-4b" and t.weights_name == "v4_egfr_4b"
    assert e.test_data == Path("data/v4_egfr/test.jsonl") and e.output_dir == Path("outputs/eval_v4_egfr")
