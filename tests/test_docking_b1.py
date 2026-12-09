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
    assert "EGFR (1M17)" in t.swanlab_description
    assert e.test_data == Path("data/v4_egfr/test.jsonl") and e.output_dir == Path("outputs/eval_v4_egfr")


def test_seed_logp_and_sa_prefilters_and_v4_1_config() -> None:
    import eval as eval_mod
    import prepare_data
    import train

    # Pre-filters should strictly enforce seed LogP and SA bounds before docking
    tasks = prepare_data._build_tasks_from_smiles(
        smiles_iter=prepare_data.CURATED_SEED_SMILES,
        source_name="curated",
        max_count=None,
        min_qed=0.25,
        max_qed=0.80,
        min_heavy=12,
        max_heavy=38,
        target_qed=0.65,
        min_tanimoto=0.40,
        logp_min=1.0,
        logp_max=4.5,
        max_sa=3.5,
        min_seed_logp=1.5,
        max_seed_logp=4.5,
        max_seed_sa=3.0,
        workers=1,
    )
    assert len(tasks) > 0
    for task in tasks:
        assert 1.5 <= task.seed_logp <= 4.5
        assert task.seed_sa <= 3.0

    # Verify v4.1 config loads cleanly across prepare_data, train, and eval
    d = prepare_data.parse_args(["--config", "configs/v4_1_egfr_4b.yaml"])
    t = train.parse_args(["--config", "configs/v4_1_egfr_4b.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v4_1_egfr_4b.yaml"])

    assert d.output_dir == Path("data/v4_1_egfr")
    assert d.train_size == 450 and d.dev_size == 40 and d.test_size == 80
    assert d.max_scan == 0 and d.exclude_acyclic is True
    assert d.min_seed_logp == 1.0 and d.max_seed_logp == 4.5 and d.max_seed_sa == 3.6
    assert d.max_dock_candidates == 3500 and d.docking_target == "targets/egfr_1m17/target.json"

    assert t.base_model == "Qwen/Qwen3.5-4B" and t.output_dir == Path("outputs/v4_1_egfr_4b")
    assert t.steps == 60 and t.kl_coef == 0.005 and t.learning_rate == 1.8e-5
    assert t.strict_success_bonus == 0.5 and t.normalize_adv_std is True
    assert t.swanlab_experiment_name == "v4.1-egfr-4b" and t.weights_name == "v4_1_egfr_4b"
    assert "SA<=3.6" in t.swanlab_description
    assert t.pocket_feedback is False

    assert e.test_data == Path("data/v4_1_egfr/test.jsonl") and e.output_dir == Path("outputs/eval_v4_1_egfr")
    assert e.pocket_feedback is False


def test_v5_pocket_interaction_analyzer_and_config(tmp_path: Path) -> None:
    import eval as eval_mod
    import train
    from molopt.interactions import PocketInteractionAnalyzer

    # Synthetic mini-receptor with EGFR MET769 hinge donor/acceptor + VAL702 hydrophobic atom
    rec_pdbqt = tmp_path / "mini_egfr.pdbqt"
    rec_pdbqt.write_text(
        "\n".join(
            [
                "ATOM      1  N   MET A 769       0.000   0.000   0.000  1.00  0.00    -0.300 N ",
                "ATOM      2  H   MET A 769       1.000   0.000   0.000  1.00  0.00    +0.250 HD",
                "ATOM      3  O   MET A 769       0.000   3.000   0.000  1.00  0.00    -0.400 OA",
                "ATOM      4  CG1 VAL A 702       4.000   5.600   0.000  1.00  0.00     0.000 C ",
                "ATOM      5  CD1 LEU A 694       4.500   5.500   1.000  1.00  0.00     0.000 C ",
                "ATOM      6  CB  ALA A 719       4.200   5.500  -1.000  1.00  0.00     0.000 C ",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    target = DockingTargetConfig(
        name="egfr_1m17",
        pdb_id="1M17",
        receptor_pdbqt=rec_pdbqt,
        receptor_pdb=None,
        center=(2.0, 1.5, 0.0),
        size=(20.0, 20.0, 20.0),
    )
    analyzer = PocketInteractionAnalyzer(target)

    # Pose 1: Forms hinge H-bond with MET769 (N-acceptor at 2.9 A from MET769 N) + hydrophobic clamp contact
    good_pose = "\n".join(
        [
            "MODEL 1",
            "ATOM      1  N1  LIG A   1       2.900   0.000   0.000  1.00  0.00    -0.250 NA",
            "ATOM      2  C1  LIG A   1       3.800   2.000   0.000  1.00  0.00     0.000 A ",
            "ENDMDL",
        ]
    )
    rep_good = analyzer.analyze_pose(good_pose, affinity_kcal=-8.6, target_docking=-8.2)
    assert rep_good.valid is True
    assert rep_good.hinge_hbond is True
    assert "MET769" in rep_good.hbond_residues
    assert rep_good.subsites is not None and rep_good.subsites["hinge"] == "hbond"
    assert rep_good.subsites["hydrophobic_clamp"] == "strong"
    assert rep_good.num_clashes == 0
    tool_dict = rep_good.to_tool_dict()
    assert tool_dict["hinge_hbond_MET769"] is True

    # Pose 2: No hinge H-bond + steric clash near VAL702 (2.0 A)
    bad_pose = "\n".join(
        [
            "MODEL 1",
            "ATOM      1  C1  LIG A   1       4.000   3.600   0.000  1.00  0.00     0.000 C ",
            "ENDMDL",
        ]
    )
    rep_bad = analyzer.analyze_pose(bad_pose, affinity_kcal=-6.9, target_docking=-8.2)
    assert rep_bad.valid is True
    assert rep_bad.hinge_hbond is False
    assert rep_bad.num_clashes >= 1
    assert any("steric clash" in h for h in rep_bad.pocket_hints)
    assert any("MET769" in h for h in rep_bad.pocket_hints)

    # Verify tool protocol & executor switch cleanly with pocket_feedback=True vs False
    task = _make_docking_task()
    s_off = get_tool_schemas(task, pocket_feedback=False)
    s_on = get_tool_schemas(task, pocket_feedback=True)
    assert "pocket_3d" not in s_off[1]["function"]["description"]
    assert "pocket_3d" in s_on[1]["function"]["description"]

    class _PoseMockEngine(_MockDockingEngine):
        def __init__(self) -> None:
            super().__init__({})
            self.target = target

        def dock_smiles(self, smiles: str) -> DockingResult:
            base_res = super().dock_smiles(smiles)
            return DockingResult(
                valid=base_res.valid,
                target_name=base_res.target_name,
                canonical_smiles=base_res.canonical_smiles,
                affinity_kcal=-8.6,
                ligand_efficiency=base_res.ligand_efficiency,
                heavy_atoms=base_res.heavy_atoms,
                docked_pdbqt=good_pose,
                latency_ms=1.0,
            )

    good_smi = analyze_molecule("COc1cc2ncnc(Nc3cccc(F)c3)c2cc1OC").canonical_smiles
    assert good_smi
    ex_off = RDKitToolExecutor(task, docking_engine=_PoseMockEngine(), pocket_feedback=False)  # type: ignore[arg-type]
    ex_on = RDKitToolExecutor(task, docking_engine=_PoseMockEngine(), pocket_feedback=True)  # type: ignore[arg-type]
    rec_off = ex_off.execute("dock_molecule", {"smiles": good_smi}, turn=0)
    rec_on = ex_on.execute("dock_molecule", {"smiles": good_smi}, turn=0)
    assert "pocket_3d" not in json.loads(rec_off.observation)
    payload_on = json.loads(rec_on.observation)
    assert payload_on["pocket_3d"]["hinge_hbond_MET769"] is True
    assert rec_on.pocket_report is not None and rec_on.pocket_report.hinge_hbond is True

    # Verify v5 YAML config loads cleanly and matches v4.1 ablation controls
    t = train.parse_args(["--config", "configs/v5_egfr_pocket_4b.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v5_egfr_pocket_4b.yaml"])
    assert t.pocket_feedback is True and e.pocket_feedback is True
    assert t.train_data == Path("data/v4_1_egfr/train.jsonl") and e.test_data == Path("data/v4_1_egfr/test.jsonl")
    assert t.output_dir == Path("outputs/v5_egfr_pocket_4b") and e.output_dir == Path("outputs/eval_v5_egfr")
    assert t.kl_coef == 0.005 and t.learning_rate == 1.8e-5 and t.steps == 60
    assert t.swanlab_experiment_name == "v5-egfr-pocket-4b" and "MET769" in t.swanlab_description


def test_v4_2_egfr_27b_yaml_config_loads_cleanly() -> None:
    import eval as eval_mod
    import train

    t = train.parse_args(["--config", "configs/v4_2_egfr_27b.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v4_2_egfr_27b.yaml"])

    assert t.base_model == "Qwen/Qwen3.8-27B" and e.base_model == "Qwen/Qwen3.8-27B"
    assert t.train_data == Path("data/v4_1_egfr/train.jsonl") and e.test_data == Path("data/v4_1_egfr/test.jsonl")
    assert t.output_dir == Path("outputs/v4_2_egfr_27b") and e.output_dir == Path("outputs/eval_v4_2_egfr")
    assert t.steps == 40 and t.kl_coef == 0.003 and t.learning_rate == 1.5e-5
    assert t.normalize_adv_std is True and t.strict_success_bonus == 0.5
    assert t.pocket_feedback is False and e.pocket_feedback is False
    assert t.swanlab_experiment_name == "v4.2-egfr-27b" and t.weights_name == "v4_2_egfr_27b"
    assert "Qwen3.8-27B" in t.swanlab_description
