"""Unified evaluation script for MolOpt-Agent (Base Text-Only vs Base Tool-Use vs RL).

Evaluates any base model or saved PyTRIO LoRA checkpoint on the exact same
`data/test.jsonl` split, tool protocol, budget, and sampling parameters.
Exports per-task trajectories (JSONL), aggregate metrics (JSON), 2D molecular
evolution strips, QED-SA Pareto plot, and interactive 3D conformer HTML.

Examples:
    # Evaluate Base model (text-only ablation)
    uv run python eval.py --mode text-only --run-name base-text-only

    # Evaluate Base model (with RDKit tools)
    uv run python eval.py --mode tool-use --run-name base-tool-use

    # Evaluate RL-trained LoRA checkpoint
    uv run python eval.py --mode tool-use --model-path <trio://...path> --run-name molopt-rl
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio
from tqdm import tqdm

from molopt.data import load_tasks_jsonl
from molopt.protocol import derive_continuation_template
from molopt.rollout import MolOptTrajectory, RolloutConfig, run_task_group_rollout
from molopt.visualize import (
    export_3d_comparison_html,
    render_eval_comparison_chart,
    render_evolution_strip,
    render_qed_sa_pareto,
)

trio.configure(
    request_timeout_seconds=600,
    actor_event_submit_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MolOpt-Agent models on fixed test split")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B", help="Base model name on PyTRIO")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional saved PyTRIO LoRA sampler weights path (omit to evaluate base model)",
    )
    parser.add_argument(
        "--mode",
        choices=("tool-use", "text-only"),
        default="tool-use",
        help="Evaluation protocol: multi-turn RDKit tool-use vs single-turn text-only ablation",
    )
    parser.add_argument("--test-data", type=Path, default=Path("data/test.jsonl"), help="Test JSONL path")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of test tasks")
    parser.add_argument("--max-tool-calls", type=int, default=4, help="Max RDKit tool calls per task")
    parser.add_argument("--max-tokens-per-turn", type=int, default=768, help="Max tokens per assistant turn")
    parser.add_argument("--max-trajectory-tokens", type=int, default=6144, help="Max trajectory tokens")
    parser.add_argument("--temperature", type=float, default=0.2, help="Evaluation sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Evaluation top_p")
    parser.add_argument("--max-concurrency", type=int, default=16, help="Max concurrent sample_async requests")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Match training chat template thinking mode",
    )
    parser.add_argument("--run-name", default="eval-run", help="Name for this evaluation run")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval"), help="Output directory")
    parser.add_argument(
        "--compare-summaries",
        type=Path,
        nargs="*",
        default=None,
        help="Optional list of previous summary.json files to plot side-by-side comparison bar chart",
    )
    return parser.parse_args()


def _serialize_trajectory(traj: MolOptTrajectory) -> dict[str, Any]:
    rb = traj.reward_breakdown
    return {
        "task_id": traj.task.task_id,
        "seed_smiles": traj.task.seed_smiles,
        "seed_qed": traj.task.seed_qed,
        "seed_logp": traj.task.seed_logp,
        "seed_sa": traj.task.seed_sa,
        "reward": traj.reward,
        "strict_success": rb.strict_success if rb else False,
        "format_valid": rb.format_valid if rb else False,
        "smiles_valid": rb.smiles_valid if rb else False,
        "modified_from_seed": rb.modified_from_seed if rb else False,
        "final_smiles": rb.canonical_smiles if rb else None,
        "final_qed": rb.qed if rb else None,
        "delta_qed": rb.delta_qed if rb else None,
        "final_logp": rb.logp if rb else None,
        "final_sa": rb.sa_score if rb else None,
        "tanimoto": rb.tanimoto if rb else None,
        "num_alerts": rb.num_alerts if rb else None,
        "reason": rb.reason if rb else "no_breakdown",
        "turns": len(traj.turns),
        "tool_calls": traj.tool_stats.total_calls,
        "total_tokens": traj.total_token_count,
        "truncated": traj.truncated,
        "evolution": traj.candidate_evolution(),
    }


def summarize_eval(trajectories: list[MolOptTrajectory]) -> dict[str, float]:
    n = max(len(trajectories), 1)
    valid_rbs = [t.reward_breakdown for t in trajectories if t.reward_breakdown and t.reward_breakdown.smiles_valid]
    return {
        "num_tasks": float(len(trajectories)),
        "mean_reward": float(np.mean([t.reward for t in trajectories])),
        "format_valid_rate": sum(1 for t in trajectories if t.reward_breakdown and t.reward_breakdown.format_valid) / n,
        "smiles_valid_rate": len(valid_rbs) / n,
        "strict_success_rate": sum(
            1 for t in trajectories if t.reward_breakdown and t.reward_breakdown.strict_success
        )
        / n,
        "mean_qed": float(np.mean([rb.qed for rb in valid_rbs if rb.qed is not None])) if valid_rbs else 0.0,
        "mean_delta_qed": (
            float(np.mean([rb.delta_qed for rb in valid_rbs if rb.delta_qed is not None])) if valid_rbs else 0.0
        ),
        "mean_tanimoto": (
            float(np.mean([rb.tanimoto for rb in valid_rbs if rb.tanimoto is not None])) if valid_rbs else 0.0
        ),
        "mean_sa_score": (
            float(np.mean([rb.sa_score for rb in valid_rbs if rb.sa_score is not None])) if valid_rbs else 0.0
        ),
        "mean_tool_calls": float(np.mean([t.tool_stats.total_calls for t in trajectories])),
        "mean_turns": float(np.mean([len(t.turns) for t in trajectories])),
        "truncated_rate": sum(1 for t in trajectories if t.truncated) / n,
    }


async def run_eval(args: argparse.Namespace) -> None:
    tasks = load_tasks_jsonl(args.test_data, limit=args.limit)
    print(f"Loaded {len(tasks)} evaluation tasks from {args.test_data}")

    service_client = trio.ServiceClient()
    sampling_client = service_client.create_sampling_client(
        base_model=args.base_model,
        model_path=args.model_path,
    )
    tokenizer = sampling_client.get_tokenizer()
    template = derive_continuation_template(tokenizer, enable_thinking=args.enable_thinking)

    rollout_config = RolloutConfig(
        max_tool_calls=args.max_tool_calls if args.mode == "tool-use" else 0,
        max_tokens_per_turn=args.max_tokens_per_turn,
        max_trajectory_tokens=args.max_trajectory_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        allow_tools=(args.mode == "tool-use"),
        enable_thinking=args.enable_thinking,
    )

    semaphore = asyncio.Semaphore(args.max_concurrency)
    progress = tqdm(total=len(tasks), desc=f"Evaluating {args.run_name}", unit="mol")

    async def _eval_one(task: Any) -> MolOptTrajectory:
        group = await run_task_group_rollout(
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            template=template,
            task=task,
            group_size=1,
            config=rollout_config,
            semaphore=semaphore,
        )
        progress.update(1)
        return group[0]

    trajectories = list(await asyncio.gather(*(_eval_one(task) for task in tasks)))
    progress.close()

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save per-task JSONL
    records_path = run_dir / "trajectories.jsonl"
    with records_path.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(_serialize_trajectory(traj), ensure_ascii=False) + "\n")

    # Save summary JSON
    summary = summarize_eval(trajectories)
    summary_path = run_dir / "summary.json"
    summary_payload = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "model_path": args.model_path,
        "mode": args.mode,
        "metrics": summary,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Visual artifacts: Pareto plot + Top-3 2D evolution strips + Best 3D interactive HTML
    pareto_pairs = [
        {
            "seed_qed": t.task.seed_qed,
            "seed_sa": t.task.seed_sa,
            "opt_qed": t.reward_breakdown.qed,
            "opt_sa": t.reward_breakdown.sa_score,
            "strict_success": t.reward_breakdown.strict_success,
        }
        for t in trajectories
        if t.reward_breakdown
        and t.reward_breakdown.smiles_valid
        and t.reward_breakdown.qed is not None
        and t.reward_breakdown.sa_score is not None
    ]
    if pareto_pairs:
        render_qed_sa_pareto(
            pareto_pairs,
            output_path=run_dir / "qed_sa_pareto.png",
            title=f"{args.run_name}: Test-Set Optimization Migration (QED vs SA)",
        )

    ranked_valid = sorted(
        [t for t in trajectories if t.reward_breakdown and t.reward_breakdown.smiles_valid],
        key=lambda t: t.reward,
        reverse=True,
    )
    for rank, traj in enumerate(ranked_valid[:3], start=1):
        render_evolution_strip(
            traj.candidate_evolution(),
            output_path=run_dir / f"top{rank}_{traj.task.task_id}_evolution.png",
            title=f"[{args.run_name}] Top-{rank} Optimization ({traj.task.task_id}) | Reward={traj.reward:.3f}",
            target_qed=traj.task.target_qed,
            min_tanimoto=traj.task.min_tanimoto,
            logp_range=(traj.task.logp_min, traj.task.logp_max),
            max_sa=traj.task.max_sa,
        )
    if ranked_valid and ranked_valid[0].reward_breakdown and ranked_valid[0].reward_breakdown.canonical_smiles:
        export_3d_comparison_html(
            ranked_valid[0].task.seed_smiles,
            ranked_valid[0].reward_breakdown.canonical_smiles,
            output_path=run_dir / "best_3d_comparison.html",
            title=f"{args.run_name}: 3D Conformer Comparison ({ranked_valid[0].task.task_id})",
        )

    if args.compare_summaries:
        comparison_map: dict[str, dict[str, float]] = {}
        for p in args.compare_summaries:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
            comparison_map[data["run_name"]] = data["metrics"]
        comparison_map[args.run_name] = summary
        render_eval_comparison_chart(comparison_map, output_path=args.output_dir / "eval_comparison.png")

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    print(f"Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    asyncio.run(run_eval(parse_args()))
