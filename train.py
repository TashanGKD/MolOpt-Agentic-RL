"""PyTRIO Asynchronous Agentic RL Training Script for MolOpt-Agent.

End-to-end multi-turn drug molecule optimization RL loop:
1. Sample a batch of lead-optimization tasks from `data/train.jsonl`.
2. Export the latest remote LoRA weights to an ephemeral `SamplingClient`.
3. Run concurrent multi-turn group rollouts (`group_size` trajectories per task),
   interleaving remote LLM generation with local RDKit tool execution.
4. Compute verifiable anti-reward-hacking outcomes and group-relative advantages
   over each complete task group (skipping degenerate zero-variance groups).
5. Build one right-shifted, observation-masked `trio.Datum` per full trajectory,
   pack into padded-token-area micro-batches with `n_k / N` advantage scaling,
   accumulate gradients via `forward_backward_async(loss_fn="ppo")`, and perform
   a single `optim_step_async`.
6. Log scalar RL/chemistry metrics AND live 2D molecular evolution strips + Pareto
   migration plots to SwanLab.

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
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio
import swanlab
from tqdm import tqdm

from molopt.data import MolOptTask, load_tasks_jsonl
from molopt.protocol import derive_continuation_template
from molopt.rollout import MolOptTrajectory, RolloutConfig, run_task_group_rollout
from molopt.training_utils import assign_group_advantages, build_micro_batches
from molopt.visualize import render_evolution_strip, render_qed_sa_pareto

trio.configure(
    request_timeout_seconds=600,
    actor_event_submit_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)


@dataclass(frozen=True)
class TrainConfig:
    base_model: str
    lora_rank: int
    train_data: Path
    output_dir: Path
    steps: int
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
    loss_fn: str
    clip_low: float
    clip_high: float
    normalize_adv_std: bool
    learning_rate: float
    beta1: float
    beta2: float
    grad_clip_norm: float
    seed: int
    save_every: int
    vis_every: int
    swanlab: bool
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str
    weights_name: str


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="MolOpt-Agent PyTRIO Agentic RL Trainer")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B", help="PyTRIO supported base model")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--train-data", type=Path, default=Path("data/train.jsonl"), help="Training JSONL path")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train"), help="Local artifacts & logs dir")
    parser.add_argument("--steps", type=int, default=30, help="Total RL optimization steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Tasks per RL step")
    parser.add_argument("--group-size", type=int, default=4, help="Trajectories sampled per task")
    parser.add_argument("--max-tool-calls", type=int, default=4, help="Max RDKit tool calls per trajectory")
    parser.add_argument("--max-tokens-per-turn", type=int, default=768, help="Max tokens per assistant turn")
    parser.add_argument("--max-trajectory-tokens", type=int, default=6144, help="Max total tokens per trajectory")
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
        "--loss-fn",
        choices=("ppo", "importance_sampling"),
        default="ppo",
        help="PyTRIO policy loss function (default: ppo with Clip-Higher)",
    )
    parser.add_argument("--clip-low", type=float, default=0.8, help="PPO clip_low_threshold")
    parser.add_argument("--clip-high", type=float, default=1.28, help="PPO clip_high_threshold (Clip-Higher)")
    parser.add_argument(
        "--normalize-adv-std",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Optionally divide group advantage by group std",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Adam learning rate")
    parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="Adam beta2")
    parser.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient clipping norm")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-every", type=int, default=10, help="Save sampler checkpoint every N steps (0=only final)")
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
        "--weights-name",
        default=None,
        help="Final saved LoRA sampler weights name (defaults to swanlab-experiment-name)",
    )
    args = parser.parse_args()

    return TrainConfig(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        train_data=args.train_data,
        output_dir=args.output_dir,
        steps=args.steps,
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
        loss_fn=args.loss_fn,
        clip_low=args.clip_low,
        clip_high=args.clip_high,
        normalize_adv_std=args.normalize_adv_std,
        learning_rate=args.learning_rate,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
        save_every=args.save_every,
        vis_every=args.vis_every,
        swanlab=args.swanlab and args.swanlab_mode != "disabled",
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=args.swanlab_experiment_name,
        weights_name=args.weights_name or args.swanlab_experiment_name,
    )


def _pick_task_batch(tasks: list[MolOptTask], step: int, batch_size: int) -> list[MolOptTask]:
    start = step * batch_size
    return [tasks[(start + offset) % len(tasks)] for offset in range(batch_size)]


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
    total_tool_ok = sum(t.tool_stats.success_calls for t in trajectories)
    total_tool_valid_smi = sum(t.tool_stats.valid_smiles_calls for t in trajectories)
    total_tool_smi_attempts = sum(
        t.tool_stats.valid_smiles_calls + t.tool_stats.invalid_smiles_calls for t in trajectories
    )
    total_tool_lat = sum(t.tool_stats.total_latency_ms for t in trajectories)

    return {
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


async def train(config: TrainConfig) -> None:
    np.random.seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = config.output_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = load_tasks_jsonl(config.train_data)
    print(f"Loaded {len(train_tasks)} training tasks from {config.train_data}")

    print(f"Initializing PyTRIO ServiceClient & LoRA TrainingClient ({config.base_model}, r={config.lora_rank})...")
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
        seed=config.seed,
    )
    tokenizer = training_client.get_tokenizer()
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
    )
    adam_params = trio.AdamParams(
        learning_rate=config.learning_rate,
        beta1=config.beta1,
        beta2=config.beta2,
        grad_clip_norm=config.grad_clip_norm,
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
            mode=config.swanlab_mode,
            config={
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "steps": config.steps,
                "batch_size": config.batch_size,
                "group_size": config.group_size,
                "max_tool_calls": config.max_tool_calls,
                "max_tokens_per_turn": config.max_tokens_per_turn,
                "max_trajectory_tokens": config.max_trajectory_tokens,
                "loss_fn": config.loss_fn,
                "clip_low": config.clip_low,
                "clip_high": config.clip_high,
                "learning_rate": config.learning_rate,
                "temperature": config.temperature,
                "enable_thinking": config.enable_thinking,
                "dataset_size": len(train_tasks),
            },
        )

    semaphore = asyncio.Semaphore(config.max_concurrency)
    history_path = config.output_dir / "train_metrics.jsonl"
    saved_checkpoints: list[dict[str, Any]] = []

    try:
        for step in tqdm(range(config.steps), desc="MolOpt RL steps", unit="step"):
            step_t0 = time.perf_counter()
            batch_tasks = _pick_task_batch(train_tasks, step, config.batch_size)

            # 1. Sync current LoRA weights to ephemeral sampler
            sampling_client = await training_client.save_weights_and_get_sampling_client_async()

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
            )
            micro_batches = build_micro_batches(
                trainable_trajs,
                max_padded_tokens_per_micro_batch=config.max_padded_tokens_per_micro_batch,
            )

            # 4. Accumulate forward_backward_async across micro-batches, then one optim_step_async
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

            # 5. Aggregate metrics & save local history
            step_metrics = {
                **_summarize_step_trajectories(all_trajectories),
                "rollout/degenerate_group_rate": adv_stats.degenerate_rate,
                "train/kept_trajectories": float(adv_stats.kept_trajectories),
                "train/micro_batches": float(len(micro_batches)),
                "train/loss_tokens_per_rollout_batch": float(loss_tokens),
                "time/rollout_seconds": rollout_sec,
                "time/train_seconds": train_sec,
                "time/step_seconds": step_sec,
                **trainer_metrics,
            }

            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, **step_metrics}, ensure_ascii=False) + "\n")

            # 6. Render visual artifacts periodically & upload to SwanLab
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

            tqdm.write(
                f"Step {step:3d} | reward={step_metrics['reward/mean']:+.3f} | "
                f"pass={step_metrics['reward/strict_success_rate']:.0%} | "
                f"valid={step_metrics['reward/valid_smiles_rate']:.0%} | "
                f"QED={step_metrics['chemistry/mean_qed']:.3f} (Δ={step_metrics['chemistry/mean_delta_qed']:+.3f}) | "
                f"Sim={step_metrics['chemistry/mean_tanimoto']:.2f} | "
                f"tools={step_metrics['rollout/tool_calls_mean']:.2f} | "
                f"degen={adv_stats.degenerate_rate:.0%} | {step_sec:.1f}s"
            )

            # Periodic intermediate sampler checkpoint
            if config.save_every > 0 and (step + 1) % config.save_every == 0 and (step + 1) < config.steps:
                ckpt_name = f"{config.weights_name}-step{step + 1}"
                ckpt_fut = await training_client.save_weights_for_sampler_async(name=ckpt_name)
                ckpt_res = await ckpt_fut
                saved_checkpoints.append({"step": step + 1, "name": ckpt_name, "path": ckpt_res.path})
                tqdm.write(f"  Saved intermediate checkpoint: {ckpt_name} -> {ckpt_res.path}")

        # Save final LoRA sampler weights
        print(f"Saving final LoRA sampler weights as '{config.weights_name}'...")
        final_fut = await training_client.save_weights_for_sampler_async(name=config.weights_name)
        final_res = await final_fut
        saved_checkpoints.append({"step": config.steps, "name": config.weights_name, "path": final_res.path})

        manifest_path = config.output_dir / "checkpoints.json"
        manifest_path.write_text(json.dumps(saved_checkpoints, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved final weights: {final_res.path}")
        print(f"Checkpoint manifest written to: {manifest_path}")
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    cfg = parse_args()
    t0 = time.time()
    asyncio.run(train(cfg))
    print(f"Training completed in {time.time() - t0:.1f}s")
