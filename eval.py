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
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio
from tqdm import tqdm

from molopt.config import parse_args_with_config
from molopt.data import load_tasks_jsonl
from molopt.docking import get_docking_engine
from molopt.protocol import derive_continuation_template
from molopt.rollout import MolOptTrajectory, RolloutConfig, run_task_group_rollout
from molopt.visualize import (
    export_3d_comparison_html,
    export_3d_docking_complex_html,
    render_eval_comparison_chart,
    render_evolution_strip,
    render_qed_sa_pareto,
)

trio.configure(
    request_timeout_seconds=600,
    actor_event_submit_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MolOpt-Agent models on fixed test split")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional experiment config file (e.g. configs/v1.yaml or configs/v2.yaml). CLI flags override config.",
    )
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
    parser.add_argument("--max-trajectory-tokens", type=int, default=8192, help="Max trajectory tokens")
    parser.add_argument("--temperature", type=float, default=0.2, help="Evaluation sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="Evaluation top_p")
    parser.add_argument(
        "--best-of-k",
        type=int,
        default=1,
        help="Test-Time Scaling: sample K trajectories per task and select the highest-scoring verified molecule via RDKit",
    )
    parser.add_argument("--max-concurrency", type=int, default=16, help="Max concurrent sample_async requests")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Match training chat template thinking mode",
    )
    parser.add_argument(
        "--pocket-feedback",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable explicit 3D protein-ligand pocket interaction feedback in dock_molecule (v5)",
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
    return parse_args_with_config(parser, section="eval", argv=argv)


def select_best_trajectory(group: list[MolOptTrajectory]) -> MolOptTrajectory:
    """Select the winning trajectory from a Best-of-K group using the exact RDKit verifier."""
    if not group:
        raise ValueError("Cannot select best trajectory from an empty group.")

    def _key(traj: MolOptTrajectory) -> tuple[int, float, float]:
        rb = traj.reward_breakdown
        strict = 1 if (rb is not None and rb.strict_success) else 0
        qed = float(rb.qed) if (rb is not None and rb.qed is not None) else -1.0
        return (strict, float(traj.reward), qed)

    return max(group, key=_key)


def compute_scaling_curve(groups: list[list[MolOptTrajectory]]) -> dict[str, dict[str, float]]:
    """Compute exact unbiased Best-of-k scaling (k = 1..K) from K sampled trajectories per task."""
    if not groups:
        return {}
    k_max = min(len(g) for g in groups)
    if k_max <= 1:
        return {}

    n_tasks = len(groups)
    curve: dict[str, dict[str, float]] = {}
    for k in range(1, k_max + 1):
        pass_probs: list[float] = []
        exp_rewards: list[float] = []
        for g in groups:
            m = len(g)
            c = sum(1 for t in g if t.reward_breakdown is not None and t.reward_breakdown.strict_success)
            denom = math.comb(m, k)
            # Exact unbiased pass@k = 1 - C(m - c, k) / C(m, k)
            fail_ways = math.comb(m - c, k) if (m - c) >= k else 0
            pass_probs.append(1.0 - (fail_ways / denom))

            # Exact unbiased E[max_{S:|S|=k} reward] via sorted order statistics
            sorted_r = sorted(float(t.reward) for t in g)
            exp_max = sum(math.comb(idx, k - 1) * sorted_r[idx] for idx in range(k - 1, m)) / denom
            exp_rewards.append(exp_max)

        curve[f"best_of_{k}"] = {
            "strict_success_rate": round(sum(pass_probs) / n_tasks, 6),
            "mean_reward": round(sum(exp_rewards) / n_tasks, 6),
        }
    return curve


def _serialize_trajectory(
    traj: MolOptTrajectory,
    *,
    group: list[MolOptTrajectory] | None = None,
) -> dict[str, Any]:
    rb = traj.reward_breakdown
    record: dict[str, Any] = {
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
    if traj.task.is_docking_task:
        record["seed_docking"] = traj.task.seed_docking
        record["final_docking"] = rb.docking_score if rb else None
        record["delta_docking"] = rb.delta_docking if rb else None
        record["ligand_efficiency"] = rb.ligand_efficiency if rb else None
        valid_preps = [
            rec.pocket_report
            for rec in traj.tool_stats.records
            if rec.pocket_report is not None and rec.pocket_report.valid
        ]
        if valid_preps:
            record["pocket_3d"] = valid_preps[-1].to_tool_dict()
    if group is not None and len(group) > 1:
        record["best_of_k"] = len(group)
        record["candidate_rewards"] = [round(float(t.reward), 6) for t in group]
        record["candidate_strict_success_count"] = sum(
            1 for t in group if t.reward_breakdown is not None and t.reward_breakdown.strict_success
        )
    return record


def summarize_eval(trajectories: list[MolOptTrajectory]) -> dict[str, float]:
    n = max(len(trajectories), 1)
    valid_rbs = [t.reward_breakdown for t in trajectories if t.reward_breakdown and t.reward_breakdown.smiles_valid]
    summary = {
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
    dock_rbs = [rb for rb in valid_rbs if rb.docking_score is not None]
    if dock_rbs:
        summary["mean_docking_kcal"] = float(
            np.mean([rb.docking_score for rb in dock_rbs if rb.docking_score is not None])
        )
        deltas = [rb.delta_docking for rb in dock_rbs if rb.delta_docking is not None]
        if deltas:
            summary["mean_delta_docking_kcal"] = float(np.mean(deltas))
        les = [rb.ligand_efficiency for rb in dock_rbs if rb.ligand_efficiency is not None]
        if les:
            summary["mean_ligand_efficiency"] = float(np.mean(les))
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
        summary["hinge_hbond_rate"] = float(np.mean([1.0 if p.hinge_hbond else 0.0 for p in pocket_reports]))
        summary["mean_hbonds"] = float(np.mean([p.num_hbonds for p in pocket_reports]))
        summary["mean_buried_fraction"] = float(np.mean([p.buried_fraction for p in pocket_reports]))
        summary["clash_rate"] = float(np.mean([1.0 if p.num_clashes > 0 else 0.0 for p in pocket_reports]))
    return summary


async def run_eval(args: argparse.Namespace) -> None:
    if args.best_of_k < 1:
        raise ValueError(f"--best-of-k must be >= 1, got {args.best_of_k}")
    if args.best_of_k > 1 and args.temperature < 0.3:
        print(
            f"Warning: --best-of-k={args.best_of_k} with low temperature={args.temperature} "
            "may produce near-duplicate candidates; consider --temperature 0.7 for Test-Time Scaling."
        )

    tasks = load_tasks_jsonl(args.test_data, limit=args.limit)
    print(
        f"Loaded {len(tasks)} evaluation tasks from {args.test_data} "
        f"(best_of_k={args.best_of_k}, temperature={args.temperature})"
    )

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
        pocket_feedback=args.pocket_feedback,
    )

    semaphore = asyncio.Semaphore(args.max_concurrency)
    desc = f"Evaluating {args.run_name}" + (f" (Best-of-{args.best_of_k})" if args.best_of_k > 1 else "")
    progress = tqdm(total=len(tasks), desc=desc, unit="mol")

    async def _eval_one(task: Any) -> tuple[MolOptTrajectory, list[MolOptTrajectory]]:
        group = await run_task_group_rollout(
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            template=template,
            task=task,
            group_size=args.best_of_k,
            config=rollout_config,
            semaphore=semaphore,
        )
        winner = select_best_trajectory(group)
        progress.update(1)
        return winner, group

    results = list(await asyncio.gather(*(_eval_one(task) for task in tasks)))
    progress.close()

    trajectories = [winner for winner, _ in results]
    groups = [group for _, group in results]

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save per-task JSONL (winning trajectory + optional Best-of-K candidate stats)
    records_path = run_dir / "trajectories.jsonl"
    with records_path.open("w", encoding="utf-8") as fh:
        for traj, group in zip(trajectories, groups, strict=True):
            fh.write(json.dumps(_serialize_trajectory(traj, group=group), ensure_ascii=False) + "\n")

    # Save summary JSON
    unique_scaffolds = len({t.seed_scaffold for t in tasks if t.seed_scaffold})
    summary = summarize_eval(trajectories)
    scaling_curve = compute_scaling_curve(groups) if args.best_of_k > 1 else {}
    summary_path = run_dir / "summary.json"
    summary_payload: dict[str, Any] = {
        "config_path": str(args.config) if args.config else None,
        "run_name": args.run_name,
        "base_model": args.base_model,
        "model_path": args.model_path,
        "mode": args.mode,
        "test_data": str(args.test_data),
        "best_of_k": args.best_of_k,
        "temperature": args.temperature,
        "max_tool_calls": args.max_tool_calls if args.mode == "tool-use" else 0,
        "max_trajectory_tokens": args.max_trajectory_tokens,
        "pocket_feedback": args.pocket_feedback,
        "unique_test_scaffolds": unique_scaffolds,
        "metrics": summary,
    }
    if scaling_curve:
        summary_payload["scaling_curve"] = scaling_curve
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
        top_traj = ranked_valid[0]
        export_3d_comparison_html(
            top_traj.task.seed_smiles,
            top_traj.reward_breakdown.canonical_smiles,
            output_path=run_dir / "best_3d_comparison.html",
            title=f"{args.run_name}: 3D Conformer Comparison ({top_traj.task.task_id})",
        )
        if top_traj.task.is_docking_task and top_traj.task.docking_target:
            try:
                engine = get_docking_engine(top_traj.task.docking_target)
                if engine.target.receptor_pdb and engine.target.receptor_pdb.exists():
                    seed_dock = engine.dock_smiles(top_traj.task.seed_smiles)
                    opt_dock = engine.dock_smiles(top_traj.reward_breakdown.canonical_smiles)
                    if seed_dock.valid and opt_dock.valid and seed_dock.docked_pdbqt and opt_dock.docked_pdbqt:
                        export_3d_docking_complex_html(
                            receptor_pdb_path=engine.target.receptor_pdb,
                            seed_smiles=top_traj.task.seed_smiles,
                            seed_pose_pdbqt=seed_dock.docked_pdbqt,
                            seed_affinity=seed_dock.affinity_kcal,
                            opt_smiles=top_traj.reward_breakdown.canonical_smiles,
                            opt_pose_pdbqt=opt_dock.docked_pdbqt,
                            opt_affinity=opt_dock.affinity_kcal,
                            output_path=run_dir / "best_3d_docking_complex.html",
                            target_name=engine.target.description or engine.target.name,
                            title=f"{args.run_name}: 3D Protein-Ligand Docking ({top_traj.task.task_id})",
                        )
            except Exception as exc:  # noqa: BLE001
                print(f"Warning: could not export 3D docking complex HTML ({exc})")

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
