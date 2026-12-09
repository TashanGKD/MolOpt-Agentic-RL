"""PyTRIO Asynchronous Agentic RL Training Script for MolOpt-Agent.

End-to-end multi-turn drug molecule optimization RL loop:
1. Sample a batch of lead-optimization tasks from `train.jsonl` with epoch-aware
   seeded shuffling (for large scaffold-split v2 datasets of 2,000–5,000+ leads).
2. Export the latest remote LoRA weights to an ephemeral `SamplingClient`.
3. Run concurrent multi-turn group rollouts (`group_size` trajectories per task),
   interleaving remote LLM generation with local RDKit tool execution.
4. Compute verifiable anti-reward-hacking outcomes and group-relative advantages
   over each complete task group (skipping degenerate zero-variance groups).
5. Build one right-shifted, observation-masked `trio.Datum` per full trajectory,
   pack into padded-token-area micro-batches with `n_k / N` advantage scaling,
   accumulate gradients via `forward_backward_async(loss_fn="ppo")`, and perform
   a single `optim_step_async` with scheduled learning rate (warmup + cosine decay).
6. Optionally run periodic unseen-scaffold dev evaluations, automatically track
   the best checkpoint, flush `checkpoints.json` incrementally, and log scalar
   RL/chemistry metrics + live 2D molecular evolution strips + Pareto plots to SwanLab.

Prerequisites:
    uv run trio login
    uv run swanlab login   # or pass --no-swanlab / --swanlab-mode offline
    uv run python prepare_data.py

Quick smoke run:
    uv run python train.py --steps 5 --batch-size 2 --group-size 4 --max-tool-calls 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from molopt.config import load_experiment_config, parse_args_with_config
from molopt.data import MolOptTask, load_tasks_jsonl
from molopt.protocol import ContinuationTemplate, derive_continuation_template
from molopt.rollout import MolOptTrajectory, RolloutConfig, run_task_group_rollout
from molopt.training_utils import (
    assign_group_advantages,
    build_micro_batches,
    summarize_reverse_kl,
)
from molopt.visualize import render_evolution_strip, render_qed_sa_pareto

trio.configure(
    request_timeout_seconds=600,
    actor_event_submit_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)


@dataclass(frozen=True)
class TrainConfig:
    config_path: Path | None
    base_model: str
    lora_rank: int
    train_data: Path
    dev_data: Path | None
    filter_cyclic_only: bool
    output_dir: Path
    steps: int
    start_step: int
    batch_size: int
    group_size: int
    max_tool_calls: int
    max_tokens_per_turn: int
    max_trajectory_tokens: int
    max_padded_tokens_per_micro_batch: int
    max_concurrency: int
    temperature: float
    top_p: float
    enable_thinking: bool
    pocket_feedback: bool
    loss_fn: str
    clip_low: float
    clip_high: float
    kl_coef: float
    kl_clip: float
    length_normalize: str
    normalize_adv_std: bool
    adv_std_floor: float
    adv_clip: float
    strict_success_bonus: float
    learning_rate: float
    lr_schedule: str
    warmup_steps: int
    min_lr_ratio: float
    shuffle_epochs: bool
    beta1: float
    beta2: float
    grad_clip_norm: float
    seed: int
    save_every: int
    save_state_every: int
    save_final_state: bool
    resume_from_state: str | None
    eval_every: int
    eval_limit: int | None
    eval_temperature: float
    vis_every: int
    swanlab: bool
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str
    swanlab_description: str
    weights_name: str


def compute_scheduled_lr(
    step: int,
    total_steps: int,
    base_lr: float,
    *,
    schedule: str = "cosine",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute step learning rate with optional linear warmup and cosine/linear decay."""
    if total_steps <= 1:
        return base_lr

    clamped_step = max(0, min(step, total_steps - 1))
    effective_warmup = max(0, min(warmup_steps, total_steps - 1))

    if effective_warmup > 0 and clamped_step < effective_warmup:
        return base_lr * float(clamped_step + 1) / float(effective_warmup)

    if schedule == "constant":
        return base_lr

    decay_steps = max(total_steps - 1 - effective_warmup, 1)
    progress = min(1.0, max(0.0, float(clamped_step - effective_warmup) / float(decay_steps)))
    min_lr = base_lr * max(0.0, min(1.0, min_lr_ratio))

    if schedule == "linear":
        return min_lr + (base_lr - min_lr) * (1.0 - progress)
    if schedule == "cosine":
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + (base_lr - min_lr) * cosine_factor

    raise ValueError(f"Unsupported lr_schedule: {schedule}")


def pick_task_batch(
    tasks: list[MolOptTask],
    step: int,
    batch_size: int,
    *,
    seed: int = 42,
    shuffle_epochs: bool = True,
) -> list[MolOptTask]:
    """Select `batch_size` tasks for `step` using deterministic per-epoch shuffling."""
    n = len(tasks)
    if n == 0:
        raise ValueError("Cannot sample batch from empty task list.")

    if not shuffle_epochs:
        start = step * batch_size
        return [tasks[(start + offset) % n] for offset in range(batch_size)]

    batch: list[MolOptTask] = []
    start = step * batch_size
    cached_epoch: int | None = None
    cached_perm: np.ndarray | None = None

    for offset in range(batch_size):
        global_idx = start + offset
        epoch = global_idx // n
        pos = global_idx % n
        if epoch != cached_epoch or cached_perm is None:
            rng = np.random.default_rng(seed + epoch * 10007)
            cached_perm = rng.permutation(n)
            cached_epoch = epoch
        batch.append(tasks[int(cached_perm[pos])])
    return batch


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="MolOpt-Agent PyTRIO Agentic RL Trainer")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment config file (e.g. configs/v1.yaml or configs/v2.yaml). CLI flags override config.",
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B", help="PyTRIO supported base model")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--train-data", type=Path, default=Path("data/train.jsonl"), help="Training JSONL path")
    parser.add_argument(
        "--dev-data",
        type=Path,
        default=None,
        help="Optional dev JSONL path for periodic unseen-scaffold validation during training",
    )
    parser.add_argument(
        "--filter-cyclic-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep only cyclic ring-scaffold molecules (non-empty seed_scaffold) in train_data",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train"), help="Local artifacts & logs dir")
    parser.add_argument("--steps", type=int, default=30, help="Total RL optimization steps")
    parser.add_argument(
        "--start-step",
        type=int,
        default=0,
        help="Starting step index (use with --resume-from-state to continue an interrupted run)",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="Tasks per RL step")
    parser.add_argument("--group-size", type=int, default=4, help="Trajectories sampled per task")
    parser.add_argument("--max-tool-calls", type=int, default=4, help="Max RDKit tool calls per trajectory")
    parser.add_argument("--max-tokens-per-turn", type=int, default=768, help="Max tokens per assistant turn")
    parser.add_argument("--max-trajectory-tokens", type=int, default=8192, help="Max total tokens per trajectory")
    parser.add_argument(
        "--max-padded-tokens-per-micro-batch",
        type=int,
        default=16384,
        help="Padded token area budget per remote forward_backward_async call",
    )
    parser.add_argument("--max-concurrency", type=int, default=16, help="Max concurrent sample_async requests")
    parser.add_argument("--temperature", type=float, default=0.8, help="Rollout sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Rollout sampling top_p")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable Qwen3/3.5 <think> blocks in chat template (default: False for compact trajectories)",
    )
    parser.add_argument(
        "--pocket-feedback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable explicit 3D protein-ligand pocket interaction feedback (hinge H-bond, subsites, clashes) in dock_molecule (v5)",
    )
    parser.add_argument(
        "--loss-fn",
        choices=("ppo", "importance_sampling"),
        default="ppo",
        help="PyTRIO policy loss function (default: ppo with Clip-Higher)",
    )
    parser.add_argument("--clip-low", type=float, default=0.8, help="PPO clip_low_threshold")
    parser.add_argument("--clip-high", type=float, default=1.28, help="PPO clip_high_threshold (Clip-Higher)")
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="Reverse-KL penalty coefficient against frozen base model (0.0=disabled; recommended 0.02 for 80-150 step runs)",
    )
    parser.add_argument(
        "--kl-clip",
        type=float,
        default=10.0,
        help="Per-token clamp magnitude for reverse-KL penalty (guards against rare outlier logprobs)",
    )
    parser.add_argument(
        "--length-normalize",
        choices=("none", "per_trajectory"),
        default="none",
        help="Advantage weighting across trajectory lengths ('per_trajectory' prevents long failed trajectories from dominating gradients)",
    )
    parser.add_argument(
        "--normalize-adv-std",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optionally divide group advantage by group std (recommended for strong backbones with tight reward bands)",
    )
    parser.add_argument(
        "--adv-std-floor",
        type=float,
        default=1e-6,
        help="Minimum std denominator when --normalize-adv-std is enabled (e.g. 0.05 prevents amplifying tiny noise)",
    )
    parser.add_argument(
        "--adv-clip",
        type=float,
        default=0.0,
        help="Optional symmetric clamp on group advantage before KL subtraction (0.0=disabled, e.g. 3.0)",
    )
    parser.add_argument(
        "--strict-success-bonus",
        type=float,
        default=0.0,
        help="Training-only reward bonus added to strict 5-constraint passes during advantage calculation (logged reward unchanged)",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Peak Adam learning rate")
    parser.add_argument(
        "--lr-schedule",
        choices=("cosine", "linear", "constant"),
        default="cosine",
        help="Learning rate schedule across training steps (default: cosine)",
    )
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear LR warmup steps")
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="Final LR ratio relative to --learning-rate for cosine/linear decay",
    )
    parser.add_argument(
        "--shuffle-epochs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deterministically shuffle task order each epoch (False reproduces v1 sequential batching)",
    )
    parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="Adam beta2")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-every", type=int, default=10, help="Save sampler checkpoint every N steps (0=only final)")
    parser.add_argument(
        "--save-state-every",
        type=int,
        default=20,
        help="Save full resumable training+optimizer state every N steps (0=disable intermediate state saves)",
    )
    parser.add_argument(
        "--save-final-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save a final resumable training+optimizer state checkpoint at the end of training",
    )
    parser.add_argument(
        "--resume-from-state",
        default=None,
        help="Optional PyTRIO saved state path (`trio://...`) to resume training+optimizer from",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="Run dev-set evaluation every N steps when --dev-data is set (0=disabled)",
    )
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional cap on dev tasks evaluated per check")
    parser.add_argument("--eval-temperature", type=float, default=0.2, help="Sampling temperature for dev evaluation")
    parser.add_argument("--vis-every", type=int, default=5, help="Render & log molecule visuals every N steps")
    parser.add_argument(
        "--swanlab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable SwanLab experiment tracking",
    )
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "offline", "local", "disabled"),
        default="online",
        help="SwanLab run mode",
    )
    parser.add_argument("--swanlab-project", default="pytrio-molopt-agent", help="SwanLab project name")
    parser.add_argument(
        "--swanlab-experiment-name",
        default="molopt-qwen35-4b-ppo",
        help="SwanLab experiment name",
    )
    parser.add_argument(
        "--swanlab-description",
        default=None,
        help="Optional SwanLab run description (defaults to top-level `description` in --config or auto-summary)",
    )
    parser.add_argument(
        "--weights-name",
        default=None,
        help="Final saved LoRA sampler weights name (defaults to swanlab-experiment-name)",
    )
    args = parse_args_with_config(parser, section="train", argv=argv)

    swanlab_description = args.swanlab_description
    if not swanlab_description and args.config is not None:
        raw_cfg = load_experiment_config(args.config)
        top_desc = raw_cfg.get("description")
        if isinstance(top_desc, str) and top_desc.strip():
            swanlab_description = top_desc.strip()
    if not swanlab_description:
        swanlab_description = (
            f"{args.base_model} | {args.loss_fn} | steps={args.steps}, "
            f"bs={args.batch_size}x{args.group_size}, tools={args.max_tool_calls}, "
            f"lr={args.learning_rate:.1e}, kl={args.kl_coef}"
        )

    return TrainConfig(
        config_path=args.config,
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        train_data=args.train_data,
        dev_data=args.dev_data,
        filter_cyclic_only=args.filter_cyclic_only,
        output_dir=args.output_dir,
        steps=args.steps,
        start_step=args.start_step,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tool_calls=args.max_tool_calls,
        max_tokens_per_turn=args.max_tokens_per_turn,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_padded_tokens_per_micro_batch=args.max_padded_tokens_per_micro_batch,
        max_concurrency=args.max_concurrency,
        temperature=args.temperature,
        top_p=args.top_p,
        enable_thinking=args.enable_thinking,
        pocket_feedback=args.pocket_feedback,
        loss_fn=args.loss_fn,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        kl_coef=args.kl_coef,
        kl_clip=args.kl_clip,
        length_normalize=args.length_normalize,
        normalize_adv_std=args.normalize_adv_std,
        adv_std_floor=args.adv_std_floor,
        adv_clip=args.adv_clip,
        strict_success_bonus=args.strict_success_bonus,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        shuffle_epochs=args.shuffle_epochs,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
        save_every=args.save_every,
        save_state_every=args.save_state_every,
        save_final_state=args.save_final_state,
        resume_from_state=args.resume_from_state,
        eval_every=args.eval_every,
        eval_limit=args.eval_limit,
        eval_temperature=args.eval_temperature,
        vis_every=args.vis_every,
        swanlab=args.swanlab and args.swanlab_mode != "disabled",
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=args.swanlab_experiment_name,
        swanlab_description=swanlab_description,
        weights_name=args.weights_name or args.swanlab_experiment_name,
    )


def _summarize_step_trajectories(trajectories: list[MolOptTrajectory]) -> dict[str, float]:
    n = max(len(trajectories), 1)
    rewards = [t.reward for t in trajectories]
    format_valid = [1.0 if (t.reward_breakdown and t.reward_breakdown.format_valid) else 0.0 for t in trajectories]
    smiles_valid = [1.0 if (t.reward_breakdown and t.reward_breakdown.smiles_valid) else 0.0 for t in trajectories]
    strict_pass = [1.0 if (t.reward_breakdown and t.reward_breakdown.strict_success) else 0.0 for t in trajectories]

    valid_rbs = [t.reward_breakdown for t in trajectories if t.reward_breakdown and t.reward_breakdown.smiles_valid]
    mean_qed = float(np.mean([rb.qed for rb in valid_rbs if rb.qed is not None])) if valid_rbs else 0.0
    mean_delta_qed = (
        float(np.mean([rb.delta_qed for rb in valid_rbs if rb.delta_qed is not None])) if valid_rbs else 0.0
    )
    mean_tanimoto = (
        float(np.mean([rb.tanimoto for rb in valid_rbs if rb.tanimoto is not None])) if valid_rbs else 0.0
    )
    mean_sa = float(np.mean([rb.sa_score for rb in valid_rbs if rb.sa_score is not None])) if valid_rbs else 0.0

    total_tool_calls = sum(t.tool_stats.total_calls for t in trajectories)
    total_dock_calls = sum(t.tool_stats.docking_calls for t in trajectories)
    total_tool_ok = sum(t.tool_stats.success_calls for t in trajectories)
    total_tool_valid_smi = sum(t.tool_stats.valid_smiles_calls for t in trajectories)
    total_tool_smi_attempts = sum(
        t.tool_stats.valid_smiles_calls + t.tool_stats.invalid_smiles_calls for t in trajectories
    )
    total_tool_lat = sum(t.tool_stats.total_latency_ms for t in trajectories)

    metrics: dict[str, float] = {
        "reward/mean": float(np.mean(rewards)),
        "reward/max": float(np.max(rewards)),
        "reward/format_rate": sum(format_valid) / n,
        "reward/valid_smiles_rate": sum(smiles_valid) / n,
        "reward/strict_success_rate": sum(strict_pass) / n,
        "chemistry/mean_qed": mean_qed,
        "chemistry/mean_delta_qed": mean_delta_qed,
        "chemistry/mean_tanimoto": mean_tanimoto,
        "chemistry/mean_sa_score": mean_sa,
        "rollout/turns_mean": float(np.mean([len(t.turns) for t in trajectories])),
        "rollout/tool_calls_mean": total_tool_calls / n,
        "rollout/trajectory_tokens_mean": float(np.mean([t.total_token_count for t in trajectories])),
        "rollout/assistant_tokens_mean": float(np.mean([t.assistant_token_count for t in trajectories])),
        "rollout/truncated_rate": sum(1.0 for t in trajectories if t.truncated) / n,
        "tool/success_rate": total_tool_ok / total_tool_calls if total_tool_calls else 0.0,
        "tool/valid_smiles_rate": (
            total_tool_valid_smi / total_tool_smi_attempts if total_tool_smi_attempts else 0.0
        ),
        "tool/mean_latency_ms": total_tool_lat / total_tool_calls if total_tool_calls else 0.0,
    }
    dock_rbs = [rb for rb in valid_rbs if rb.docking_score is not None]
    if dock_rbs or total_dock_calls > 0:
        metrics["tool/docking_calls_mean"] = total_dock_calls / n
        if dock_rbs:
            metrics["docking/mean_affinity_kcal"] = float(
                np.mean([rb.docking_score for rb in dock_rbs if rb.docking_score is not None])
            )
            deltas = [rb.delta_docking for rb in dock_rbs if rb.delta_docking is not None]
            if deltas:
                metrics["docking/mean_delta_affinity_kcal"] = float(np.mean(deltas))
            les = [rb.ligand_efficiency for rb in dock_rbs if rb.ligand_efficiency is not None]
            if les:
                metrics["docking/mean_ligand_efficiency"] = float(np.mean(les))
        pocket_reports = []
        for t in trajectories:
            valid_preps = [
                rec.pocket_report
                for rec in t.tool_stats.records
                if rec.pocket_report is not None and rec.pocket_report.valid
            ]
            if valid_preps:
                pocket_reports.append(valid_preps[-1])
        if pocket_reports:
            metrics["docking/hinge_hbond_rate"] = float(np.mean([1.0 if p.hinge_hbond else 0.0 for p in pocket_reports]))
            metrics["docking/mean_hbonds"] = float(np.mean([p.num_hbonds for p in pocket_reports]))
            metrics["docking/mean_buried_fraction"] = float(np.mean([p.buried_fraction for p in pocket_reports]))
            metrics["docking/clash_rate"] = float(np.mean([1.0 if p.num_clashes > 0 else 0.0 for p in pocket_reports]))
    return metrics


async def _run_dev_evaluation(
    *,
    sampling_client: Any,
    tokenizer: Any,
    template: ContinuationTemplate,
    dev_tasks: list[MolOptTask],
    config: TrainConfig,
    semaphore: asyncio.Semaphore,
) -> dict[str, float]:
    """Evaluate current policy on unseen-scaffold dev split at low temperature."""
    eval_cfg = RolloutConfig(
        max_tool_calls=config.max_tool_calls,
        max_tokens_per_turn=config.max_tokens_per_turn,
        max_trajectory_tokens=config.max_trajectory_tokens,
        temperature=config.eval_temperature,
        top_p=config.top_p,
        allow_tools=True,
        enable_thinking=config.enable_thinking,
        pocket_feedback=config.pocket_feedback,
    )
    t0 = time.perf_counter()
    coros = [
        run_task_group_rollout(
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            template=template,
            task=task,
            group_size=1,
            config=eval_cfg,
            semaphore=semaphore,
        )
        for task in dev_tasks
    ]
    groups = list(await asyncio.gather(*coros))
    trajs = [g[0] for g in groups]
    raw = _summarize_step_trajectories(trajs)
    out = {
        "dev/mean_reward": raw["reward/mean"],
        "dev/strict_success_rate": raw["reward/strict_success_rate"],
        "dev/valid_smiles_rate": raw["reward/valid_smiles_rate"],
        "dev/format_rate": raw["reward/format_rate"],
        "dev/mean_qed": raw["chemistry/mean_qed"],
        "dev/mean_delta_qed": raw["chemistry/mean_delta_qed"],
        "dev/mean_tanimoto": raw["chemistry/mean_tanimoto"],
        "dev/mean_sa_score": raw["chemistry/mean_sa_score"],
        "dev/mean_tool_calls": raw["rollout/tool_calls_mean"],
        "dev/truncated_rate": raw["rollout/truncated_rate"],
        "dev/eval_seconds": time.perf_counter() - t0,
    }
    if "docking/mean_affinity_kcal" in raw:
        out["dev/mean_docking_kcal"] = raw["docking/mean_affinity_kcal"]
    if "docking/mean_delta_affinity_kcal" in raw:
        out["dev/mean_delta_docking_kcal"] = raw["docking/mean_delta_affinity_kcal"]
    if "docking/hinge_hbond_rate" in raw:
        out["dev/hinge_hbond_rate"] = raw["docking/hinge_hbond_rate"]
    return out


def _select_best_visual_trajectory(trajectories: list[MolOptTrajectory]) -> MolOptTrajectory | None:
    """Pick the highest-reward valid trajectory with multi-step evolution for visualization."""
    candidates = [
        t
        for t in trajectories
        if t.reward_breakdown is not None and t.reward_breakdown.smiles_valid and len(t.candidate_evolution()) >= 2
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda t: (t.reward, len(t.candidate_evolution())))


def _flush_checkpoints_manifest(manifest_path: Path, checkpoints: list[dict[str, Any]]) -> None:
    manifest_path.write_text(json.dumps(checkpoints, indent=2, ensure_ascii=False), encoding="utf-8")


async def train(config: TrainConfig) -> None:
    np.random.seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = config.output_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = load_tasks_jsonl(config.train_data)
    print(f"Loaded {len(train_tasks)} training tasks from {config.train_data}")
    if config.filter_cyclic_only:
        before_n = len(train_tasks)
        train_tasks = [t for t in train_tasks if t.seed_scaffold]
        print(
            f"Filtered cyclic ring-scaffold training tasks: {len(train_tasks)}/{before_n} "
            f"(dropped {before_n - len(train_tasks)} acyclic molecules)"
        )
        if not train_tasks:
            raise RuntimeError("No cyclic ring-scaffold tasks remained after --filter-cyclic-only.")

    dev_tasks: list[MolOptTask] = []
    if config.dev_data is not None and config.eval_every > 0:
        dev_tasks = load_tasks_jsonl(config.dev_data, limit=config.eval_limit)
        print(f"Loaded {len(dev_tasks)} dev tasks from {config.dev_data} (eval_every={config.eval_every})")

    service_client = trio.ServiceClient()
    if config.resume_from_state:
        print(f"Resuming PyTRIO TrainingClient + optimizer from state: {config.resume_from_state}...")
        training_client = service_client.create_training_client_from_state_with_optimizer(
            config.resume_from_state
        )
    else:
        print(f"Initializing PyTRIO ServiceClient & LoRA TrainingClient ({config.base_model}, r={config.lora_rank})...")
        training_client = service_client.create_lora_training_client(
            base_model=config.base_model,
            rank=config.lora_rank,
            seed=config.seed,
        )

    tokenizer = training_client.get_tokenizer()
    ref_sampling_client = None
    if config.kl_coef > 0.0:
        print(
            f"Initializing frozen base reference SamplingClient ({config.base_model}) "
            f"for reverse-KL regularization (kl_coef={config.kl_coef}, kl_clip={config.kl_clip})..."
        )
        ref_sampling_client = service_client.create_sampling_client(base_model=config.base_model)
    continuation_template = derive_continuation_template(
        tokenizer,
        enable_thinking=config.enable_thinking,
    )
    print(
        f"Derived continuation template | stops={continuation_template.stop_strings} "
        f"| closer={continuation_template.assistant_closer!r}"
    )

    rollout_config = RolloutConfig(
        max_tool_calls=config.max_tool_calls,
        max_tokens_per_turn=config.max_tokens_per_turn,
        max_trajectory_tokens=config.max_trajectory_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        allow_tools=True,
        enable_thinking=config.enable_thinking,
        pocket_feedback=config.pocket_feedback,
    )
    loss_fn_config = (
        {"clip_low_threshold": config.clip_low, "clip_high_threshold": config.clip_high}
        if config.loss_fn == "ppo"
        else None
    )

    swanlab_run = None
    if config.swanlab:
        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=config.swanlab_experiment_name,
            description=config.swanlab_description,
            mode=config.swanlab_mode,
            config={
                "config_path": str(config.config_path) if config.config_path else None,
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "steps": config.steps,
                "start_step": config.start_step,
                "batch_size": config.batch_size,
                "group_size": config.group_size,
                "max_tool_calls": config.max_tool_calls,
                "max_tokens_per_turn": config.max_tokens_per_turn,
                "max_trajectory_tokens": config.max_trajectory_tokens,
                "max_padded_tokens_per_micro_batch": config.max_padded_tokens_per_micro_batch,
                "loss_fn": config.loss_fn,
                "clip_low": config.clip_low,
                "clip_high": config.clip_high,
                "kl_coef": config.kl_coef,
                "kl_clip": config.kl_clip,
                "length_normalize": config.length_normalize,
                "normalize_adv_std": config.normalize_adv_std,
                "adv_std_floor": config.adv_std_floor,
                "adv_clip": config.adv_clip,
                "strict_success_bonus": config.strict_success_bonus,
                "filter_cyclic_only": config.filter_cyclic_only,
                "learning_rate": config.learning_rate,
                "lr_schedule": config.lr_schedule,
                "warmup_steps": config.warmup_steps,
                "min_lr_ratio": config.min_lr_ratio,
                "shuffle_epochs": config.shuffle_epochs,
                "temperature": config.temperature,
                "enable_thinking": config.enable_thinking,
                "pocket_feedback": config.pocket_feedback,
                "train_data": str(config.train_data),
                "dataset_size": len(train_tasks),
                "dev_size": len(dev_tasks),
                "eval_every": config.eval_every,
                "resume_from_state": config.resume_from_state,
            },
        )

    semaphore = asyncio.Semaphore(config.max_concurrency)
    history_path = config.output_dir / "train_metrics.jsonl"
    if config.start_step == 0 and history_path.exists():
        history_path.unlink()

    manifest_path = config.output_dir / "checkpoints.json"
    saved_checkpoints: list[dict[str, Any]] = []
    if config.start_step > 0 and manifest_path.exists():
        try:
            saved_checkpoints = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            saved_checkpoints = []

    best_dev_score: tuple[float, float] = (-1.0, -999.0)
    final_step_dev_best: dict[str, float] | None = None

    try:
        for step in tqdm(range(config.start_step, config.steps), desc="MolOpt RL steps", unit="step"):
            step_t0 = time.perf_counter()
            batch_tasks = pick_task_batch(
                train_tasks,
                step,
                config.batch_size,
                seed=config.seed,
                shuffle_epochs=config.shuffle_epochs,
            )

            # 1. Sync current LoRA weights to ephemeral sampler
            sampling_client = await training_client.save_weights_and_get_sampling_client_async()

            # Optional Step-0 baseline dev evaluation (uses the exact same synced client)
            baseline_dev_metrics: dict[str, float] = {}
            if dev_tasks and step == config.start_step and step == 0:
                baseline_dev_metrics = await _run_dev_evaluation(
                    sampling_client=sampling_client,
                    tokenizer=tokenizer,
                    template=continuation_template,
                    dev_tasks=dev_tasks,
                    config=config,
                    semaphore=semaphore,
                )
                best_dev_score = (
                    baseline_dev_metrics["dev/strict_success_rate"],
                    baseline_dev_metrics["dev/mean_reward"],
                )
                tqdm.write(
                    f"  [Dev Baseline Step 0] pass={baseline_dev_metrics['dev/strict_success_rate']:.1%} | "
                    f"reward={baseline_dev_metrics['dev/mean_reward']:+.3f} | "
                    f"valid={baseline_dev_metrics['dev/valid_smiles_rate']:.1%} | "
                    f"QED={baseline_dev_metrics['dev/mean_qed']:.3f} | "
                    f"tools={baseline_dev_metrics['dev/mean_tool_calls']:.2f}"
                )

            # 2. Concurrent multi-turn group rollouts across all tasks in this logical batch
            rollout_t0 = time.perf_counter()
            group_coros = [
                run_task_group_rollout(
                    sampling_client=sampling_client,
                    tokenizer=tokenizer,
                    template=continuation_template,
                    task=task,
                    group_size=config.group_size,
                    config=rollout_config,
                    semaphore=semaphore,
                )
                for task in batch_tasks
            ]
            groups = list(await asyncio.gather(*group_coros))
            rollout_sec = time.perf_counter() - rollout_t0

            all_trajectories = [traj for group in groups for traj in group]

            # 3. Compute group-relative advantages on complete groups BEFORE micro-batching
            trainable_trajs, adv_stats = assign_group_advantages(
                groups,
                normalize_std=config.normalize_adv_std,
                eps=config.adv_std_floor,
                strict_success_bonus=config.strict_success_bonus,
                adv_clip=config.adv_clip,
            )

            # Optional frozen-base reference logprobs for per-token reverse-KL anchoring
            kl_metrics: dict[str, float] = {}
            if ref_sampling_client is not None and config.kl_coef > 0.0 and trainable_trajs:
                kl_t0 = time.perf_counter()

                async def _score_ref_one(traj: MolOptTrajectory) -> None:
                    async with semaphore:
                        ref_lps = await ref_sampling_client.compute_logprobs_async(
                            trio.ModelInput.from_ints(traj.tokens)
                        )
                    traj.ref_logprobs = [float(v) if v is not None else None for v in ref_lps]

                await asyncio.gather(*(_score_ref_one(t) for t in trainable_trajs))
                kl_sec = time.perf_counter() - kl_t0
                kl_metrics = summarize_reverse_kl(trainable_trajs, kl_clip=config.kl_clip)
                kl_metrics["time/kl_seconds"] = kl_sec

            micro_batches = build_micro_batches(
                trainable_trajs,
                max_padded_tokens_per_micro_batch=config.max_padded_tokens_per_micro_batch,
                kl_coef=config.kl_coef,
                kl_clip=config.kl_clip,
                length_normalize=config.length_normalize,
            )

            # 4. Accumulate forward_backward_async across micro-batches, then one optim_step_async
            current_lr = compute_scheduled_lr(
                step,
                config.steps,
                config.learning_rate,
                schedule=config.lr_schedule,
                warmup_steps=config.warmup_steps,
                min_lr_ratio=config.min_lr_ratio,
            )
            adam_params = trio.AdamParams(
                learning_rate=current_lr,
                beta1=config.beta1,
                beta2=config.beta2,
                grad_clip_norm=config.grad_clip_norm,
            )

            train_t0 = time.perf_counter()
            trainer_metrics: dict[str, float] = {}
            loss_tokens = sum(t.assistant_token_count for t in trainable_trajs)
            if micro_batches:
                fb_futures = []
                for mb in micro_batches:
                    fut = await training_client.forward_backward_async(
                        mb,
                        loss_fn=config.loss_fn,
                        loss_fn_config=loss_fn_config,
                    )
                    fb_futures.append(fut)

                optim_future = await training_client.optim_step_async(adam_params)

                # Await all remote forward/backward results and average numeric metrics
                accum: dict[str, list[float]] = {}
                for fut in fb_futures:
                    res = await fut
                    for k, v in dict(res.metrics).items():
                        if isinstance(v, (int, float)):
                            accum.setdefault(k, []).append(float(v))
                await optim_future
                trainer_metrics = {f"trainer/{k}": float(np.mean(vs)) for k, vs in accum.items()}
            train_sec = time.perf_counter() - train_t0
            step_sec = time.perf_counter() - step_t0

            # 5. Periodic intermediate sampler checkpoint & optional resumable state checkpoint
            saved_this_step_entry: dict[str, Any] | None = None
            if config.save_every > 0 and (step + 1) % config.save_every == 0 and (step + 1) < config.steps:
                ckpt_name = f"{config.weights_name}-step{step + 1}"
                ckpt_fut = await training_client.save_weights_for_sampler_async(name=ckpt_name)
                ckpt_res = await ckpt_fut
                saved_this_step_entry = {
                    "step": step + 1,
                    "kind": "sampler",
                    "name": ckpt_name,
                    "path": ckpt_res.path,
                }
                saved_checkpoints.append(saved_this_step_entry)
                _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
                tqdm.write(f"  Saved intermediate checkpoint: {ckpt_name} -> {ckpt_res.path}")

            if config.save_state_every > 0 and (step + 1) % config.save_state_every == 0 and (step + 1) < config.steps:
                state_name = f"{config.weights_name}-state-step{step + 1}"
                state_fut = await training_client.save_state_async(name=state_name)
                state_res = await state_fut
                saved_checkpoints.append(
                    {"step": step + 1, "kind": "state", "name": state_name, "path": state_res.path}
                )
                _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
                tqdm.write(f"  Saved resumable state checkpoint: {state_name} -> {state_res.path}")

            # 6. Periodic post-update dev evaluation & automatic best checkpoint tracking
            dev_metrics: dict[str, float] = dict(baseline_dev_metrics)
            should_eval_post = bool(
                dev_tasks
                and config.eval_every > 0
                and ((step + 1) % config.eval_every == 0 or (step + 1) == config.steps)
            )
            if should_eval_post:
                eval_sampling_client = await training_client.save_weights_and_get_sampling_client_async()
                dev_metrics = await _run_dev_evaluation(
                    sampling_client=eval_sampling_client,
                    tokenizer=tokenizer,
                    template=continuation_template,
                    dev_tasks=dev_tasks,
                    config=config,
                    semaphore=semaphore,
                )
                score = (dev_metrics["dev/strict_success_rate"], dev_metrics["dev/mean_reward"])
                is_new_best = score > best_dev_score
                if is_new_best:
                    best_dev_score = score
                    if saved_this_step_entry is not None:
                        saved_this_step_entry["is_best"] = True
                        saved_this_step_entry["dev_strict_success_rate"] = dev_metrics["dev/strict_success_rate"]
                        saved_this_step_entry["dev_mean_reward"] = dev_metrics["dev/mean_reward"]
                        _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
                    elif (step + 1) < config.steps:
                        best_name = f"{config.weights_name}-best-step{step + 1}"
                        best_fut = await training_client.save_weights_for_sampler_async(name=best_name)
                        best_res = await best_fut
                        saved_checkpoints.append(
                            {
                                "step": step + 1,
                                "kind": "sampler",
                                "is_best": True,
                                "name": best_name,
                                "path": best_res.path,
                                "dev_strict_success_rate": dev_metrics["dev/strict_success_rate"],
                                "dev_mean_reward": dev_metrics["dev/mean_reward"],
                            }
                        )
                        _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
                        tqdm.write(f"  Saved NEW BEST dev checkpoint: {best_name} -> {best_res.path}")
                    else:
                        final_step_dev_best = {
                            "dev_strict_success_rate": dev_metrics["dev/strict_success_rate"],
                            "dev_mean_reward": dev_metrics["dev/mean_reward"],
                        }
                tqdm.write(
                    f"  [Dev Step {step + 1}] pass={dev_metrics['dev/strict_success_rate']:.1%} | "
                    f"reward={dev_metrics['dev/mean_reward']:+.3f} | "
                    f"valid={dev_metrics['dev/valid_smiles_rate']:.1%} | "
                    f"QED={dev_metrics['dev/mean_qed']:.3f} (Δ={dev_metrics['dev/mean_delta_qed']:+.3f}) | "
                    f"Sim={dev_metrics['dev/mean_tanimoto']:.2f} | "
                    f"tools={dev_metrics['dev/mean_tool_calls']:.2f}"
                    + ("  ★ BEST" if is_new_best else "")
                )

            # 7. Aggregate metrics & save local history
            step_metrics = {
                **_summarize_step_trajectories(all_trajectories),
                "rollout/degenerate_group_rate": adv_stats.degenerate_rate,
                "train/learning_rate": current_lr,
                "train/advantage_abs_mean": (
                    float(np.mean([abs(t.advantage) for t in trainable_trajs])) if trainable_trajs else 0.0
                ),
                "train/kept_trajectories": float(adv_stats.kept_trajectories),
                "train/micro_batches": float(len(micro_batches)),
                "train/loss_tokens_per_rollout_batch": float(loss_tokens),
                "time/rollout_seconds": rollout_sec,
                "time/train_seconds": train_sec,
                "time/step_seconds": step_sec,
                **trainer_metrics,
                **kl_metrics,
                **dev_metrics,
            }

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, **step_metrics}, ensure_ascii=False) + "\n")

            # 8. Render visual artifacts periodically & upload to SwanLab
            swanlab_payload: dict[str, Any] = dict(step_metrics)
            if config.vis_every > 0 and (step % config.vis_every == 0 or step == config.steps - 1):
                best_traj = _select_best_visual_trajectory(all_trajectories)
                if best_traj is not None:
                    evo_path = vis_dir / f"step_{step:04d}_evolution.png"
                    evo_img = render_evolution_strip(
                        best_traj.candidate_evolution(),
                        output_path=evo_path,
                        title=f"Step {step} Best Trajectory ({best_traj.task.task_id}) | Reward={best_traj.reward:.3f}",
                        target_qed=best_traj.task.target_qed,
                        min_tanimoto=best_traj.task.min_tanimoto,
                        logp_range=(best_traj.task.logp_min, best_traj.task.logp_max),
                        max_sa=best_traj.task.max_sa,
                    )
                    if swanlab_run is not None:
                        swanlab_payload["visuals/best_evolution"] = swanlab.Image(
                            evo_img,
                            caption=f"Step {step} | Reward={best_traj.reward:.3f} | {best_traj.task.task_id}",
                        )

                pareto_pairs = [
                    {
                        "seed_qed": t.task.seed_qed,
                        "seed_sa": t.task.seed_sa,
                        "opt_qed": t.reward_breakdown.qed,
                        "opt_sa": t.reward_breakdown.sa_score,
                        "strict_success": t.reward_breakdown.strict_success,
                    }
                    for t in all_trajectories
                    if t.reward_breakdown
                    and t.reward_breakdown.smiles_valid
                    and t.reward_breakdown.qed is not None
                    and t.reward_breakdown.sa_score is not None
                ]
                if pareto_pairs:
                    pareto_path = vis_dir / f"step_{step:04d}_pareto.png"
                    pareto_img = render_qed_sa_pareto(
                        pareto_pairs,
                        output_path=pareto_path,
                        title=f"Step {step} Batch Migration (QED vs SA Score)",
                    )
                    if swanlab_run is not None:
                        swanlab_payload["visuals/qed_sa_pareto"] = swanlab.Image(
                            pareto_img,
                            caption=f"Step {step} Batch QED-SA Migration",
                        )

            if swanlab_run is not None:
                swanlab.log(swanlab_payload, step=step)

            kl_str = (
                f" | kl={step_metrics['train/reverse_kl_mean']:+.3f}"
                if "train/reverse_kl_mean" in step_metrics
                else ""
            )
            dock_str = (
                f" | Vina={step_metrics['docking/mean_affinity_kcal']:.2f}"
                f"(Δ={step_metrics.get('docking/mean_delta_affinity_kcal', 0.0):+.2f})"
                if "docking/mean_affinity_kcal" in step_metrics
                else ""
            )
            tqdm.write(
                f"Step {step:3d} | lr={current_lr:.2e} | reward={step_metrics['reward/mean']:+.3f} | "
                f"pass={step_metrics['reward/strict_success_rate']:.0%} | "
                f"valid={step_metrics['reward/valid_smiles_rate']:.0%} | "
                f"tool_val={step_metrics['tool/valid_smiles_rate']:.0%} | "
                f"QED={step_metrics['chemistry/mean_qed']:.3f} (Δ={step_metrics['chemistry/mean_delta_qed']:+.3f}) | "
                f"Sim={step_metrics['chemistry/mean_tanimoto']:.2f}{dock_str} | "
                f"tools={step_metrics['rollout/tool_calls_mean']:.2f}{kl_str} | "
                f"degen={adv_stats.degenerate_rate:.0%} | {step_sec:.1f}s"
            )

        # Save final LoRA sampler weights
        print(f"Saving final LoRA sampler weights as '{config.weights_name}'...")
        final_fut = await training_client.save_weights_for_sampler_async(name=config.weights_name)
        final_res = await final_fut
        final_entry: dict[str, Any] = {
            "step": config.steps,
            "kind": "sampler",
            "name": config.weights_name,
            "path": final_res.path,
        }
        if final_step_dev_best is not None:
            final_entry["is_best"] = True
            final_entry.update(final_step_dev_best)
        saved_checkpoints.append(final_entry)
        _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
        print(f"Saved final sampler weights: {final_res.path}")

        if config.save_final_state:
            final_state_name = f"{config.weights_name}-state-step{config.steps}"
            print(f"Saving final resumable training state as '{final_state_name}'...")
            final_state_fut = await training_client.save_state_async(name=final_state_name)
            final_state_res = await final_state_fut
            saved_checkpoints.append(
                {
                    "step": config.steps,
                    "kind": "state",
                    "name": final_state_name,
                    "path": final_state_res.path,
                }
            )
            _flush_checkpoints_manifest(manifest_path, saved_checkpoints)
            print(f"Saved final training state: {final_state_res.path}")

        print(f"Checkpoint manifest written to: {manifest_path}")
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    cfg = parse_args()
    t0 = time.time()
    asyncio.run(train(cfg))
    print(f"Training completed in {time.time() - t0:.1f}s")
