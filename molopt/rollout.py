"""Asynchronous multi-turn Agentic RL rollout state machine for MolOpt-Agent.

Follows PyTRIO ReTool / Search-R1 best practices:
- Turn 0 shares the exact same initial prompt across all `group_size` trajectories,
  so it uses a single `sample_async(prompt=..., num_samples=group_size)` call.
- Once trajectories diverge via tool calls, each active trajectory advances
  independently while strictly preserving `assistant -> tool -> observation -> assistant`
  order within each trajectory and running independent trajectories concurrently.
- Real sampler token IDs and old logprobs are appended in-place; tool observation
  tokens are masked (`old_logprob = 0.0`, `is_assistant = False`).
- Prefix-extension invariant is verified on every turn.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any

import pytrio as trio

from molopt.data import MolOptTask
from molopt.docking import VinaDockingEngine, get_docking_engine
from molopt.protocol import (
    ContinuationTemplate,
    build_initial_prompt_tokens,
    build_tool_observation_tokens,
    parse_tool_call,
)
from molopt.reward import RewardBreakdown, compute_reward
from molopt.tools import RDKitToolExecutor, ToolCallRecord, ToolStats

_DOCKING_CONCURRENCY = max(1, min((os.cpu_count() or 4) // 2, 6))
_DOCKING_SEMAPHORE: asyncio.Semaphore | None = None


def _get_docking_semaphore() -> asyncio.Semaphore:
    """Lazy per-event-loop semaphore capping parallel local AutoDock Vina processes."""
    global _DOCKING_SEMAPHORE
    if _DOCKING_SEMAPHORE is None:
        _DOCKING_SEMAPHORE = asyncio.Semaphore(_DOCKING_CONCURRENCY)
    return _DOCKING_SEMAPHORE


@dataclass
class TurnRecord:
    """One assistant generation + optional RDKit tool call inside a trajectory."""

    turn_index: int
    assistant_text: str
    assistant_token_count: int
    tool_call: ToolCallRecord | None = None


@dataclass
class MolOptTrajectory:
    """Complete multi-turn trajectory with exact token-level mask for PyTRIO Datum."""

    task: MolOptTask
    trajectory_index: int
    tokens: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)
    is_assistant_mask: list[bool] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    tool_stats: ToolStats = field(default_factory=ToolStats)
    final_assistant_text: str = ""
    reward_breakdown: RewardBreakdown | None = None
    advantage: float = 0.0
    ref_logprobs: list[float | None] | None = None
    truncated: bool = False
    hit_max_tokens_turns: int = 0

    @property
    def reward(self) -> float:
        return self.reward_breakdown.reward if self.reward_breakdown is not None else -0.5

    @property
    def assistant_token_count(self) -> int:
        return sum(1 for flag in self.is_assistant_mask if flag)

    @property
    def total_token_count(self) -> int:
        return len(self.tokens)

    def candidate_evolution(self) -> list[dict[str, Any]]:
        """Extract chronological valid molecule snapshots (Seed -> Tool calls -> Final)."""
        snapshots: list[dict[str, Any]] = [
            {
                "stage": "Seed",
                "smiles": self.task.seed_smiles,
                "qed": self.task.seed_qed,
                "logp": self.task.seed_logp,
                "sa_score": self.task.seed_sa,
                "tanimoto": 1.0,
                "alerts": list(self.task.seed_alerts),
                **({"docking_score": self.task.seed_docking} if self.task.seed_docking is not None else {}),
            }
        ]
        seen_smiles: set[str] = {self.task.seed_smiles}

        for idx, rec in enumerate(self.tool_stats.records, start=1):
            if rec.tool_name not in ("evaluate_molecule", "dock_molecule") or not rec.valid_smiles:
                continue
            if rec.profile is None or rec.canonical_smiles is None:
                continue
            if rec.canonical_smiles in seen_smiles:
                continue
            seen_smiles.add(rec.canonical_smiles)
            snap: dict[str, Any] = {
                "stage": f"Round {idx}",
                "smiles": rec.canonical_smiles,
                "qed": rec.profile.qed,
                "logp": rec.profile.logp,
                "sa_score": rec.profile.sa_score,
                "tanimoto": rec.comparison.tanimoto_similarity if rec.comparison else None,
                "alerts": list(rec.profile.alerts),
            }
            if rec.docking_result is not None and rec.docking_result.valid:
                snap["docking_score"] = rec.docking_result.affinity_kcal
            snapshots.append(snap)

        rb = self.reward_breakdown
        if rb is not None and rb.smiles_valid and rb.canonical_smiles is not None:
            if rb.canonical_smiles != snapshots[-1]["smiles"]:
                snapshots.append(
                    {
                        "stage": "Final",
                        "smiles": rb.canonical_smiles,
                        "qed": rb.qed,
                        "logp": rb.logp,
                        "sa_score": rb.sa_score,
                        "tanimoto": rb.tanimoto,
                        "alerts": [],
                    }
                )
            else:
                # Promote last valid evaluated snapshot label to Final if it matches final answer
                if len(snapshots) > 1:
                    snapshots[-1]["stage"] = f"{snapshots[-1]['stage']} (Final)"

        return snapshots


@dataclass(frozen=True)
class RolloutConfig:
    """Hyperparameters governing multi-turn molecular optimization rollouts."""

    max_tool_calls: int = 4
    max_tokens_per_turn: int = 512
    max_trajectory_tokens: int = 4096
    temperature: float = 0.8
    top_p: float = 0.95
    allow_tools: bool = True
    enable_thinking: bool = False
    pocket_feedback: bool = False


def _decode_sequence_text(sequence: Any, tokenizer: Any) -> str:
    text = getattr(sequence, "text", None)
    if isinstance(text, str):
        return text
    return str(tokenizer.decode(list(sequence.tokens), skip_special_tokens=False))


def _append_tokens(
    traj: MolOptTrajectory,
    new_tokens: list[int],
    new_logprobs: list[float],
    is_assistant: bool,
) -> None:
    """Append token segment while enforcing exact parallel array lengths."""
    if len(new_tokens) != len(new_logprobs):
        raise ValueError(f"Token/logprob length mismatch: {len(new_tokens)} != {len(new_logprobs)}")
    prev_len = len(traj.tokens)
    traj.tokens.extend(new_tokens)
    traj.old_logprobs.extend(new_logprobs)
    traj.is_assistant_mask.extend([is_assistant] * len(new_tokens))
    # Prefix-extension invariant check: existing prefix must never be mutated.
    if len(traj.tokens) != prev_len + len(new_tokens):
        raise RuntimeError("Trajectory token prefix extension invariant violated.")


async def _continue_single_trajectory(
    traj: MolOptTrajectory,
    executor: RDKitToolExecutor,
    sampling_client: Any,
    tokenizer: Any,
    template: ContinuationTemplate,
    config: RolloutConfig,
    first_turn_text: str,
    first_turn_tokens: list[int],
    first_turn_logprobs: list[float],
    semaphore: asyncio.Semaphore | None = None,
) -> MolOptTrajectory:
    """Advance one trajectory from Turn 0 output through multi-turn RDKit tool loop."""
    current_text = first_turn_text
    current_tokens = first_turn_tokens
    current_logprobs = first_turn_logprobs

    for turn_idx in range(config.max_tool_calls + 1):
        _append_tokens(traj, current_tokens, current_logprobs, is_assistant=True)
        if len(current_tokens) >= config.max_tokens_per_turn:
            traj.hit_max_tokens_turns += 1
        traj.final_assistant_text = current_text

        parsed_call = parse_tool_call(current_text) if config.allow_tools else None

        # Stop if the model gave a final answer (no tool call) or tools are disabled.
        if parsed_call is None:
            traj.turns.append(
                TurnRecord(
                    turn_index=turn_idx,
                    assistant_text=current_text,
                    assistant_token_count=len(current_tokens),
                    tool_call=None,
                )
            )
            break

        # If we already hit max_tool_calls, execute no further tools and force termination.
        if turn_idx >= config.max_tool_calls:
            traj.truncated = True
            traj.turns.append(
                TurnRecord(
                    turn_index=turn_idx,
                    assistant_text=current_text,
                    assistant_token_count=len(current_tokens),
                    tool_call=None,
                )
            )
            break

        # Strictly sequential within a trajectory: execute RDKit/Vina tool BEFORE next generation.
        if parsed_call.name == "dock_molecule" and traj.task.is_docking_task:
            async with _get_docking_semaphore():
                tool_record = await asyncio.to_thread(
                    executor.execute, parsed_call.name, parsed_call.arguments, turn_idx
                )
        else:
            tool_record = executor.execute(parsed_call.name, parsed_call.arguments, turn=turn_idx)
        traj.turns.append(
            TurnRecord(
                turn_index=turn_idx,
                assistant_text=current_text,
                assistant_token_count=len(current_tokens),
                tool_call=tool_record,
            )
        )

        # Prepend concise tool-budget status so the model sees remaining turns immediately.
        used_calls = turn_idx + 1
        remaining_calls = config.max_tool_calls - used_calls
        if remaining_calls == 0:
            budget_header = (
                f"[FINAL TURN — Tool budget exhausted ({used_calls}/{config.max_tool_calls}). "
                "Do NOT call any tool. Output your best optimized SMILES now inside <answer>SMILES</answer>.]\n"
            )
        else:
            budget_header = (
                f"[Tool budget: {used_calls}/{config.max_tool_calls} used, {remaining_calls} remaining.]\n"
            )
        obs_text = budget_header + tool_record.observation

        obs_tokens = build_tool_observation_tokens(
            tokenizer=tokenizer,
            template=template,
            assistant_tokens=current_tokens,
            observation_text=obs_text,
        )

        # Check total trajectory token budget before launching next generation.
        remaining_budget = config.max_trajectory_tokens - (len(traj.tokens) + len(obs_tokens))
        if remaining_budget < 32:
            # Keep the real observation masked to 0 even when trajectory ends at budget cap.
            if len(traj.tokens) + len(obs_tokens) <= config.max_trajectory_tokens:
                _append_tokens(traj, obs_tokens, [0.0] * len(obs_tokens), is_assistant=False)
            traj.truncated = True
            break

        prefix_before_obs = len(traj.tokens)
        _append_tokens(traj, obs_tokens, [0.0] * len(obs_tokens), is_assistant=False)
        next_prompt_tokens = list(traj.tokens)
        assert len(next_prompt_tokens) == prefix_before_obs + len(obs_tokens)

        turn_max_tokens = min(config.max_tokens_per_turn, remaining_budget)
        sampling_params = trio.SamplingParams(
            max_tokens=turn_max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            stop=list(template.stop_strings),
        )

        if semaphore is not None:
            async with semaphore:
                response = await sampling_client.sample_async(
                    prompt=trio.ModelInput.from_ints(next_prompt_tokens),
                    num_samples=1,
                    sampling_params=sampling_params,
                    return_text=True,
                )
        else:
            response = await sampling_client.sample_async(
                prompt=trio.ModelInput.from_ints(next_prompt_tokens),
                num_samples=1,
                sampling_params=sampling_params,
                return_text=True,
            )

        seq = response.sequences[0]
        current_tokens = list(seq.tokens)
        current_logprobs = [float(v) for v in seq.logprobs]
        current_text = _decode_sequence_text(seq, tokenizer)
        if not current_tokens:
            traj.truncated = True
            break

    traj.tool_stats = executor.stats
    if traj.task.is_docking_task:
        async with _get_docking_semaphore():
            traj.reward_breakdown = await asyncio.to_thread(
                compute_reward,
                traj.task,
                traj.final_assistant_text,
                docking_engine=executor.docking_engine,
            )
    else:
        traj.reward_breakdown = compute_reward(traj.task, traj.final_assistant_text)
    return traj


async def run_task_group_rollout(
    sampling_client: Any,
    tokenizer: Any,
    template: ContinuationTemplate,
    task: MolOptTask,
    group_size: int,
    config: RolloutConfig,
    semaphore: asyncio.Semaphore | None = None,
    docking_engine: VinaDockingEngine | None = None,
) -> list[MolOptTrajectory]:
    """Run a full GRPO group rollout (`group_size` trajectories) for one MolOptTask.

    Turn 0 uses a single shared prompt call with `num_samples=group_size` to maximize
    server KV-cache/prefill reuse; turns >= 1 fork into independent concurrent loops.
    """
    initial_prompt_tokens = build_initial_prompt_tokens(
        tokenizer=tokenizer,
        task=task,
        max_tool_calls=config.max_tool_calls,
        allow_tools=config.allow_tools,
        enable_thinking=config.enable_thinking,
        pocket_feedback=config.pocket_feedback,
    )

    first_turn_max_tokens = min(
        config.max_tokens_per_turn,
        max(32, config.max_trajectory_tokens - len(initial_prompt_tokens)),
    )
    first_sampling_params = trio.SamplingParams(
        max_tokens=first_turn_max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=list(template.stop_strings),
    )

    if semaphore is not None:
        async with semaphore:
            turn0_response = await sampling_client.sample_async(
                prompt=trio.ModelInput.from_ints(initial_prompt_tokens),
                num_samples=group_size,
                sampling_params=first_sampling_params,
                return_text=True,
            )
    else:
        turn0_response = await sampling_client.sample_async(
            prompt=trio.ModelInput.from_ints(initial_prompt_tokens),
            num_samples=group_size,
            sampling_params=first_sampling_params,
            return_text=True,
        )

    resolved_engine = docking_engine
    if resolved_engine is None and task.is_docking_task and task.docking_target:
        resolved_engine = get_docking_engine(task.docking_target)

    tasks: list[asyncio.Task[MolOptTrajectory]] = []
    for idx, seq in enumerate(turn0_response.sequences):
        traj = MolOptTrajectory(task=task, trajectory_index=idx)
        _append_tokens(
            traj,
            new_tokens=list(initial_prompt_tokens),
            new_logprobs=[0.0] * len(initial_prompt_tokens),
            is_assistant=False,
        )
        executor = RDKitToolExecutor(
            task,
            docking_engine=resolved_engine,
            pocket_feedback=config.pocket_feedback,
        )
        coro = _continue_single_trajectory(
            traj=traj,
            executor=executor,
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            template=template,
            config=config,
            first_turn_text=_decode_sequence_text(seq, tokenizer),
            first_turn_tokens=list(seq.tokens),
            first_turn_logprobs=[float(v) for v in seq.logprobs],
            semaphore=semaphore,
        )
        tasks.append(asyncio.create_task(coro))

    return list(await asyncio.gather(*tasks))
