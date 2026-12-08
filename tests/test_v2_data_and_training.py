"""Unit tests for v2 large-scale data preparation (Murcko scaffold split) and deep training utilities."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from molopt.data import MolOptTask, load_tasks_jsonl
from prepare_data import (
    CURATED_SEED_SMILES,
    _build_tasks_from_smiles,
    _load_smiles_file,
    compute_dataset_stats,
    scaffold_split_tasks,
    select_diverse_pool,
)
from train import compute_scheduled_lr, pick_task_batch


def test_scaffold_split_guarantees_zero_murcko_leakage() -> None:
    tasks = _build_tasks_from_smiles(
        smiles_iter=CURATED_SEED_SMILES,
        source_name="curated",
        max_count=None,
        min_qed=0.20,
        max_qed=0.75,
        min_heavy=10,
        max_heavy=40,
        target_qed=0.80,
        min_tanimoto=0.40,
        logp_min=1.0,
        logp_max=3.5,
        max_sa=3.5,
        workers=1,
    )
    assert len(tasks) >= 40
    assert all(isinstance(t.seed_scaffold, str) for t in tasks)

    train_t, dev_t, test_t = scaffold_split_tasks(
        tasks,
        n_train=len(tasks) - 20,
        n_dev=8,
        n_test=12,
        seed=42,
    )
    assert len(train_t) > 0 and len(dev_t) > 0 and len(test_t) > 0

    train_scafs = {t.seed_scaffold for t in train_t if t.seed_scaffold}
    dev_scafs = {t.seed_scaffold for t in dev_t if t.seed_scaffold}
    test_scafs = {t.seed_scaffold for t in test_t if t.seed_scaffold}

    assert train_scafs.isdisjoint(dev_scafs)
    assert train_scafs.isdisjoint(test_scafs)
    assert dev_scafs.isdisjoint(test_scafs)

    stats = compute_dataset_stats(train_t, dev_t, test_t, source="curated", split_method="scaffold")
    assert stats["scaffold_overlap"] == {"train_dev": 0, "train_test": 0, "dev_test": 0}


def test_select_diverse_pool_caps_scaffold_and_balances_qed() -> None:
    # Create synthetic tasks across 30 distinct scaffolds spanning QED [0.25, 0.60],
    # plus 15 molecules sharing one over-represented scaffold.
    tasks: list[MolOptTask] = []
    for i in range(15):
        tasks.append(
            MolOptTask(
                task_id=f"dup_{i}",
                seed_smiles=f"C{'C' * i}c1ccccc1",
                seed_qed=0.58,
                seed_logp=2.5,
                seed_sa=2.0,
                seed_mw=250.0,
                seed_alerts=(),
                seed_scaffold="c1ccccc1",
            )
        )
    for i in range(30):
        qed_val = 0.25 + (0.35 * i / 29.0)
        tasks.append(
            MolOptTask(
                task_id=f"uniq_{i}",
                seed_smiles=f"O=C(N)c1ccc(C)cc1_{i}",
                seed_qed=round(qed_val, 4),
                seed_logp=2.5,
                seed_sa=2.0,
                seed_mw=280.0,
                seed_alerts=(),
                seed_scaffold=f"scaf_{i}",
            )
        )

    selected = select_diverse_pool(
        tasks,
        target_count=20,
        max_per_scaffold=3,
        stratify_qed=True,
        num_qed_bins=5,
        seed=42,
    )
    benzene_count = sum(1 for t in selected if t.seed_scaffold == "c1ccccc1")
    assert benzene_count <= 3
    qeds = [t.seed_qed for t in selected]
    assert min(qeds) < 0.35 and max(qeds) > 0.52


def test_load_smiles_file_supports_smi_and_csv(tmp_path: Path) -> None:
    smi_file = tmp_path / "leads.smi"
    smi_file.write_text("# comment\nsmiles\nCCO mol1\nc1ccccc1 mol2\n", encoding="utf-8")
    assert _load_smiles_file(smi_file) == ["CCO", "c1ccccc1"]

    csv_file = tmp_path / "target_leads.csv"
    csv_file.write_text("id,canonical_smiles,activity\n1,CCO,7.2\n2,c1ccccc1,8.1\n", encoding="utf-8")
    assert _load_smiles_file(csv_file) == ["CCO", "c1ccccc1"]


def test_prepare_data_cli_curated_scaffold_split(tmp_path: Path) -> None:
    out_dir = tmp_path / "v2_curated"
    proc = subprocess.run(
        [
            sys.executable,
            "prepare_data.py",
            "--source",
            "curated",
            "--output-dir",
            str(out_dir),
            "--train-size",
            "40",
            "--dev-size",
            "10",
            "--test-size",
            "12",
            "--split-method",
            "scaffold",
            "--max-per-scaffold",
            "5",
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scaffold overlap (tr/dev=0, tr/te=0, dev/te=0)" in proc.stdout

    stats = json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))
    assert stats["split_method"] == "scaffold"
    assert stats["scaffold_overlap"] == {"train_dev": 0, "train_test": 0, "dev_test": 0}

    train_tasks = load_tasks_jsonl(out_dir / "train.jsonl")
    dev_tasks = load_tasks_jsonl(out_dir / "dev.jsonl")
    test_tasks = load_tasks_jsonl(out_dir / "test.jsonl")
    assert len(train_tasks) > 0 and len(dev_tasks) > 0 and len(test_tasks) > 0
    assert all(t.seed_scaffold for t in dev_tasks)
    assert all(t.seed_scaffold for t in test_tasks)


def test_compute_scheduled_lr_warmup_and_cosine() -> None:
    base = 3e-5
    # Warmup steps 0..4
    assert abs(compute_scheduled_lr(0, 100, base, schedule="cosine", warmup_steps=5, min_lr_ratio=0.1) - base * 0.2) < 1e-12
    assert abs(compute_scheduled_lr(4, 100, base, schedule="cosine", warmup_steps=5, min_lr_ratio=0.1) - base) < 1e-12
    # Start of cosine decay (step 5) == base, end (step 99) == 0.1 * base
    assert abs(compute_scheduled_lr(5, 100, base, schedule="cosine", warmup_steps=5, min_lr_ratio=0.1) - base) < 1e-12
    assert abs(compute_scheduled_lr(99, 100, base, schedule="cosine", warmup_steps=5, min_lr_ratio=0.1) - base * 0.1) < 1e-12
    # Monotonic decay after warmup
    lrs = [compute_scheduled_lr(s, 100, base, schedule="cosine", warmup_steps=5, min_lr_ratio=0.1) for s in range(5, 100)]
    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))
    # Constant schedule
    assert compute_scheduled_lr(50, 100, base, schedule="constant", warmup_steps=0) == base


def test_pick_task_batch_epoch_shuffling_no_repeats_and_deterministic() -> None:
    tasks = [
        MolOptTask(
            task_id=f"t_{i}",
            seed_smiles="CCO",
            seed_qed=0.5,
            seed_logp=2.0,
            seed_sa=2.0,
            seed_mw=200.0,
            seed_alerts=(),
        )
        for i in range(12)
    ]
    seen_epoch0 = []
    for step in range(3):
        batch = pick_task_batch(tasks, step, batch_size=4, seed=42, shuffle_epochs=True)
        seen_epoch0.extend(t.task_id for t in batch)
    assert len(seen_epoch0) == 12
    assert len(set(seen_epoch0)) == 12  # Every task visited exactly once per epoch

    # Deterministic across calls (crucial for --resume-from-state)
    b1 = [t.task_id for t in pick_task_batch(tasks, 1, batch_size=4, seed=42, shuffle_epochs=True)]
    b2 = [t.task_id for t in pick_task_batch(tasks, 1, batch_size=4, seed=42, shuffle_epochs=True)]
    assert b1 == b2


def test_v1_and_v2_yaml_configs_are_isolated_and_cli_overridable(tmp_path: Path) -> None:
    import pytest

    import eval as eval_mod
    import prepare_data
    import train

    # 1. Verify v1 config loads exact v1 settings across all 3 scripts
    d1 = prepare_data.parse_args(["--config", "configs/v1.yaml"])
    t1 = train.parse_args(["--config", "configs/v1.yaml"])
    e1 = eval_mod.parse_args(["--config", "configs/v1.yaml"])
    assert d1.output_dir == Path("data/v1")
    assert d1.train_size == 200 and d1.split_method == "random" and d1.stratify_qed is False
    assert t1.output_dir == Path("outputs/v1") and t1.steps == 20 and t1.max_tool_calls == 4
    assert t1.lr_schedule == "constant" and t1.shuffle_epochs is False and t1.swanlab_experiment_name == "v1"
    assert e1.test_data == Path("data/v1/test.jsonl") and e1.output_dir == Path("outputs/eval_v1") and e1.max_tool_calls == 4

    # 2. Verify v2 config loads exact v2 settings with completely isolated directories
    d2 = prepare_data.parse_args(["--config", "configs/v2.yaml"])
    t2 = train.parse_args(["--config", "configs/v2.yaml"])
    e2 = eval_mod.parse_args(["--config", "configs/v2.yaml"])
    assert d2.output_dir == Path("data/v2")
    assert d2.train_size == 3000 and d2.split_method == "scaffold" and d2.stratify_qed is True and d2.max_scan == 0
    assert t2.output_dir == Path("outputs/v2") and t2.steps == 100 and t2.max_tool_calls == 6
    assert t2.lr_schedule == "cosine" and t2.shuffle_epochs is True and t2.swanlab_experiment_name == "v2"
    assert t2.dev_data == Path("data/v2/dev.jsonl") and t2.eval_every == 20
    assert t2.save_every == 20 and t2.save_state_every == 20 and t2.save_final_state is True
    assert e2.test_data == Path("data/v2/test.jsonl") and e2.output_dir == Path("outputs/eval_v2") and e2.max_tool_calls == 6

    # 3. Verify explicit CLI flags override config values (including boolean flags)
    t2_override = train.parse_args(["--config", "configs/v2.yaml", "--steps", "150", "--no-shuffle-epochs"])
    assert t2_override.steps == 150
    assert t2_override.shuffle_epochs is False
    assert t2_override.max_tool_calls == 6  # Non-overridden config value preserved

    # 4. Verify typos in config keys fail fast
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("train:\n  nonexistent_param: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        train.parse_args(["--config", str(bad_cfg)])


def test_reverse_kl_regularized_datum_and_length_normalization() -> None:
    import numpy as np

    from molopt.rollout import MolOptTrajectory
    from molopt.training_utils import build_micro_batches, build_trajectory_datum, summarize_reverse_kl

    task = MolOptTask(
        task_id="kl_test",
        seed_smiles="c1ccccc1",
        seed_qed=0.5,
        seed_logp=2.0,
        seed_sa=2.0,
        seed_mw=180.0,
        seed_alerts=(),
        seed_scaffold="c1ccccc1",
    )

    # Short trajectory: 2 prompt tokens + 4 assistant tokens
    t_short = MolOptTrajectory(
        task=task,
        trajectory_index=0,
        tokens=[10, 11, 20, 21, 22, 23],
        old_logprobs=[0.0, 0.0, -0.5, -1.0, -0.2, -0.1],
        is_assistant_mask=[False, False, True, True, True, True],
        advantage=0.5,
        ref_logprobs=[None, -2.0, -1.5, -1.0, -20.0, None],  # rev_kl: +1.0, 0.0, +19.8->clip 5.0, None->0.0
    )
    datum = build_trajectory_datum(t_short, advantage_scale=1.0, kl_coef=0.1, kl_clip=5.0)
    advs = np.asarray(datum.loss_fn_inputs["advantages"].data)
    lps = np.asarray(datum.loss_fn_inputs["logprobs"].data)

    # Index 0 corresponds to token index 1 (prompt) -> strictly masked to 0.0
    assert advs[0] == 0.0 and lps[0] == 0.0
    # Assistant tokens at shifted indices 1..4:
    # A_t = 0.5 - 0.1 * rev_kl_clipped
    assert abs(float(advs[1]) - (0.5 - 0.1 * 1.0)) < 1e-5
    assert abs(float(advs[2]) - (0.5 - 0.1 * 0.0)) < 1e-5
    assert abs(float(advs[3]) - (0.5 - 0.1 * 5.0)) < 1e-5  # Clamped at kl_clip=5.0
    assert abs(float(advs[4]) - 0.5) < 1e-5  # None ref_lp -> 0.0 KL

    kl_stats = summarize_reverse_kl([t_short], kl_clip=5.0)
    assert abs(kl_stats["train/reverse_kl_clipped_mean"] - ((1.0 + 0.0 + 5.0) / 3.0)) < 1e-5

    # Length normalization test: 4-token positive traj vs 12-token negative traj
    t_a = MolOptTrajectory(
        task=task,
        trajectory_index=0,
        tokens=[1, 2] + [10] * 4,
        old_logprobs=[0.0, 0.0] + [-0.5] * 4,
        is_assistant_mask=[False, False] + [True] * 4,
        advantage=0.6,
    )
    t_b = MolOptTrajectory(
        task=task,
        trajectory_index=1,
        tokens=[1, 2] + [10] * 12,
        old_logprobs=[0.0, 0.0] + [-0.5] * 12,
        is_assistant_mask=[False, False] + [True] * 12,
        advantage=-0.6,
    )
    mbs = build_micro_batches(
        [t_a, t_b],
        max_padded_tokens_per_micro_batch=1024,
        length_normalize="per_trajectory",
    )
    assert len(mbs) == 1 and len(mbs[0]) == 2
    sum_a = float(np.sum(np.asarray(mbs[0][0].loss_fn_inputs["advantages"].data)))
    sum_b = float(np.sum(np.asarray(mbs[0][1].loss_fn_inputs["advantages"].data)))
    # Total gradient contribution is equal in magnitude despite 3x length difference
    assert abs(sum_a + sum_b) < 1e-4
    # Preserves global scale: mean_asst_tokens = 8, so each trajectory sums to ±0.6 * 8 = ±4.8
    assert abs(sum_a - 4.8) < 1e-4


def test_v2_1_yaml_config_loads_cleanly() -> None:
    import eval as eval_mod
    import train

    t = train.parse_args(["--config", "configs/v2_1.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v2_1.yaml"])
    assert t.output_dir == Path("outputs/v2_1")
    assert t.train_data == Path("data/v2/train.jsonl")
    assert t.dev_data == Path("data/v2/dev.jsonl")
    assert t.filter_cyclic_only is True
    assert t.kl_coef == 0.02 and t.kl_clip == 10.0
    assert t.length_normalize == "per_trajectory"
    assert t.learning_rate == 1.5e-5 and t.clip_high == 1.20
    assert t.save_every == 20 and t.save_state_every == 20 and t.save_final_state is True
    assert t.swanlab_experiment_name == "v2.1" and t.weights_name == "v2_1"
    assert e.test_data == Path("data/v2/test.jsonl") and e.output_dir == Path("outputs/eval_v2")


def test_v3_yaml_config_loads_cleanly() -> None:
    import eval as eval_mod
    import train

    t = train.parse_args(["--config", "configs/v3.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v3.yaml"])
    assert t.base_model == "Qwen/Qwen3.8-27B" and e.base_model == "Qwen/Qwen3.8-27B"
    assert t.output_dir == Path("outputs/v3") and e.output_dir == Path("outputs/eval_v3")
    assert t.steps == 50 and t.batch_size == 4 and t.group_size == 6
    assert t.kl_coef == 0.01 and t.learning_rate == 1.0e-5 and t.clip_high == 1.24
    assert t.length_normalize == "per_trajectory" and t.filter_cyclic_only is True
    assert t.max_padded_tokens_per_micro_batch == 16384
    assert t.save_every == 10 and t.save_state_every == 10 and t.save_final_state is True
    assert t.swanlab_experiment_name == "v3" and t.weights_name == "v3"
    assert e.test_data == Path("data/v2/test.jsonl") and e.max_tool_calls == 6


def test_assign_group_advantages_std_floor_and_strict_bonus() -> None:
    from molopt.reward import RewardBreakdown
    from molopt.rollout import MolOptTrajectory
    from molopt.training_utils import assign_group_advantages

    task = MolOptTask(
        task_id="adv_test",
        seed_smiles="c1ccccc1",
        seed_qed=0.5,
        seed_logp=2.0,
        seed_sa=2.0,
        seed_mw=180.0,
        seed_alerts=(),
        seed_scaffold="c1ccccc1",
    )

    def _mk_traj(idx: int, reward: float, strict: bool) -> MolOptTrajectory:
        rb = RewardBreakdown(
            reward=reward,
            format_valid=True,
            smiles_valid=True,
            modified_from_seed=True,
            strict_success=strict,
            extracted_smiles="Cc1ccccc1",
            canonical_smiles="Cc1ccccc1",
            qed=0.82 if strict else 0.77,
            delta_qed=0.32 if strict else 0.27,
            logp=2.0,
            sa_score=2.0,
            tanimoto=0.5,
            num_alerts=0,
            sim_gate=1.0,
            qed_component=1.0 if strict else 0.85,
            logp_component=1.0,
            sa_component=1.0,
            alert_component=1.0,
            reason="success" if strict else "partial_optimization",
        )
        return MolOptTrajectory(
            task=task,
            trajectory_index=idx,
            tokens=[1, 2, 3, 4],
            old_logprobs=[0.0, 0.0, -0.5, -0.5],
            is_assistant_mask=[False, False, True, True],
            reward_breakdown=rb,
        )

    # 1. Tight high-reward group (typical 27B): 3 partials (~0.80) + 1 strict pass (1.00)
    g = [_mk_traj(0, 0.80, False), _mk_traj(1, 0.81, False), _mk_traj(2, 0.82, False), _mk_traj(3, 1.00, True)]
    trainable, stats = assign_group_advantages(
        [g],
        normalize_std=True,
        eps=0.05,
        strict_success_bonus=0.5,
        adv_clip=3.0,
    )
    assert stats.degenerate_groups == 0 and len(trainable) == 4
    # Logged reward untouched
    assert g[3].reward == 1.00
    # Strict pass gets strong unit-scale positive advantage (> 1.5), partials get negative
    assert g[3].advantage > 1.5
    assert all(t.advantage < 0.0 for t in g[:3])

    # 2. Tiny noise group [0.800, 0.801] should NOT blow up thanks to eps=0.05 floor
    g_noise = [_mk_traj(0, 0.800, False), _mk_traj(1, 0.801, False)]
    assign_group_advantages([g_noise], normalize_std=True, eps=0.05, adv_clip=3.0)
    assert abs(g_noise[0].advantage) < 0.02 and abs(g_noise[1].advantage) < 0.02


def test_v3_1_yaml_config_loads_cleanly() -> None:
    import eval as eval_mod
    import train

    t = train.parse_args(["--config", "configs/v3_1.yaml"])
    e = eval_mod.parse_args(["--config", "configs/v3_1.yaml"])
    assert t.base_model == "Qwen/Qwen3.8-27B" and e.base_model == "Qwen/Qwen3.8-27B"
    assert t.output_dir == Path("outputs/v3_1") and e.output_dir == Path("outputs/eval_v3")
    assert t.steps == 40 and t.normalize_adv_std is True
    assert t.adv_std_floor == 0.05 and t.adv_clip == 3.0 and t.strict_success_bonus == 0.5
    assert t.kl_coef == 0.003 and t.learning_rate == 1.5e-5 and t.clip_high == 1.28
    assert t.swanlab_experiment_name == "v3.1" and t.weights_name == "v3_1"
    assert e.run_name == "v3_1" and e.test_data == Path("data/v2/test.jsonl")


def test_eval_best_of_k_selection_and_unbiased_scaling_curve() -> None:
    import eval as eval_mod
    from molopt.reward import RewardBreakdown
    from molopt.rollout import MolOptTrajectory

    task = MolOptTask(
        task_id="bok_test",
        seed_smiles="c1ccccc1",
        seed_qed=0.5,
        seed_logp=2.0,
        seed_sa=2.0,
        seed_mw=180.0,
        seed_alerts=(),
        seed_scaffold="c1ccccc1",
    )

    def _mk(idx: int, reward: float, strict: bool, qed: float) -> MolOptTrajectory:
        rb = RewardBreakdown(
            reward=reward,
            format_valid=True,
            smiles_valid=True,
            modified_from_seed=True,
            strict_success=strict,
            extracted_smiles="Cc1ccccc1",
            canonical_smiles="Cc1ccccc1",
            qed=qed,
            delta_qed=qed - 0.5,
            logp=2.0,
            sa_score=2.0,
            tanimoto=0.5,
            num_alerts=0,
            sim_gate=1.0,
            qed_component=1.0,
            logp_component=1.0,
            sa_component=1.0,
            alert_component=1.0,
            reason="success" if strict else "partial_optimization",
        )
        return MolOptTrajectory(task=task, trajectory_index=idx, reward_breakdown=rb)

    # Task 0: 1 strict pass (r=1.0) among 4 candidates
    g0 = [_mk(0, 0.50, False, 0.65), _mk(1, 0.80, False, 0.78), _mk(2, 1.00, True, 0.85), _mk(3, 0.70, False, 0.72)]
    # Task 1: 0 strict passes among 4 candidates, best partial r=0.82
    g1 = [_mk(0, 0.40, False, 0.60), _mk(1, 0.82, False, 0.79), _mk(2, 0.60, False, 0.70), _mk(3, 0.50, False, 0.66)]

    w0 = eval_mod.select_best_trajectory(g0)
    w1 = eval_mod.select_best_trajectory(g1)
    assert w0.trajectory_index == 2 and w0.reward == 1.00
    assert w1.trajectory_index == 1 and w1.reward == 0.82

    curve = eval_mod.compute_scaling_curve([g0, g1])
    assert set(curve.keys()) == {"best_of_1", "best_of_2", "best_of_3", "best_of_4"}
    # Exact pass@1 = (1/4 + 0)/2 = 0.125; exact pass@4 = (1 + 0)/2 = 0.5
    assert abs(curve["best_of_1"]["strict_success_rate"] - 0.125) < 1e-6
    assert abs(curve["best_of_4"]["strict_success_rate"] - 0.50) < 1e-6
    # Exact E[max reward] monotonically increases from k=1 to k=4
    rewards = [curve[f"best_of_{k}"]["mean_reward"] for k in range(1, 5)]
    assert all(rewards[i] < rewards[i + 1] for i in range(3))
    assert abs(rewards[-1] - ((1.00 + 0.82) / 2.0)) < 1e-6

    # Verify CLI --best-of-k override works with --config
    e_args = eval_mod.parse_args(
        ["--config", "configs/v3_1.yaml", "--best-of-k", "4", "--temperature", "0.7", "--run-name", "v3_1-bo4"]
    )
    assert e_args.best_of_k == 4 and e_args.temperature == 0.7 and e_args.run_name == "v3_1-bo4"





