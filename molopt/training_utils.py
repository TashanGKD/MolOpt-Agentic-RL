"""Advantage computation, multi-turn observation-masked Datum construction, and micro-batching.

Implements the exact PyTRIO Agentic RL (ReTool / Search-R1 / ALFWorld) training contract:
1. Compute group-relative advantage across the complete same-task group BEFORE splitting.
2. Skip degenerate groups where all trajectories share the same reward (all advantages == 0).
3. Construct ONE right-shifted `trio.Datum` per full multi-turn trajectory:
   - system / user / tool observation tokens -> old_logprob = 0.0, advantage = 0.0
   - assistant reasoning / tool-call / final-answer tokens -> rollout old_logprob, trajectory advantage
4. Pack Datums into token-budget micro-batches and scale each micro-batch's advantages
   by `n_k / N` so accumulated remote `forward_backward_async` gradients match the full
   logical batch sample mean prior to a single `optim_step_async`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytrio as trio

from molopt.rollout import MolOptTrajectory


@dataclass(frozen=True)
class GroupAdvantageStats:
    """Summary statistics from computing group-relative advantages over a logical batch."""

    total_groups: int
    degenerate_groups: int
    kept_trajectories: int
    skipped_empty_assistant: int

    @property
    def degenerate_rate(self) -> float:
        return self.degenerate_groups / self.total_groups if self.total_groups else 0.0


def assign_group_advantages(
    groups: list[list[MolOptTrajectory]],
    *,
    normalize_std: bool = False,
    eps: float = 1e-6,
) -> tuple[list[MolOptTrajectory], GroupAdvantageStats]:
    """Compute group-relative advantages on complete task groups and return trainable trajectories."""
    trainable: list[MolOptTrajectory] = []
    degenerate_groups = 0
    skipped_empty_assistant = 0

    for group in groups:
        if not group:
            continue
        rewards = [traj.reward for traj in group]
        mean_r = sum(rewards) / len(rewards)

        if max(rewards) - min(rewards) < 1e-8:
            degenerate_groups += 1
            for traj in group:
                traj.advantage = 0.0
            continue

        std_r = 1.0
        if normalize_std:
            variance = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
            std_r = max(math.sqrt(variance), eps)

        for traj in group:
            traj.advantage = (traj.reward - mean_r) / std_r
            if traj.assistant_token_count == 0 or len(traj.tokens) < 2:
                skipped_empty_assistant += 1
                continue
            trainable.append(traj)

    stats = GroupAdvantageStats(
        total_groups=len(groups),
        degenerate_groups=degenerate_groups,
        kept_trajectories=len(trainable),
        skipped_empty_assistant=skipped_empty_assistant,
    )
    return trainable, stats


def build_trajectory_datum(
    traj: MolOptTrajectory,
    *,
    advantage_scale: float = 1.0,
) -> trio.Datum:
    """Convert one multi-turn MolOptTrajectory into a right-shifted PyTRIO Datum.

    Autoregressive alignment:
        input_tokens  = full_tokens[:-1]
        target_tokens = full_tokens[1:]
        logprobs      = old_logprobs[1:]     (0.0 on prompt/observation tokens)
        advantages    = advantages[1:]       (0.0 on prompt/observation tokens)
    """
    n = len(traj.tokens)
    if n < 2:
        raise ValueError(f"Trajectory too short to construct Datum: len={n}")
    if not (n == len(traj.old_logprobs) == len(traj.is_assistant_mask)):
        raise ValueError("Trajectory token, logprob, and assistant mask lengths must match.")

    scaled_adv = float(traj.advantage * advantage_scale)
    input_tokens = traj.tokens[:-1]
    target_tokens = traj.tokens[1:]

    shifted_logprobs = [
        float(lp) if is_asst else 0.0
        for lp, is_asst in zip(traj.old_logprobs[1:], traj.is_assistant_mask[1:], strict=True)
    ]
    shifted_advantages = [
        scaled_adv if is_asst else 0.0
        for is_asst in traj.is_assistant_mask[1:]
    ]

    if not (
        len(input_tokens)
        == len(target_tokens)
        == len(shifted_logprobs)
        == len(shifted_advantages)
    ):
        raise ValueError("Right-shifted Datum arrays must have identical length.")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(shifted_logprobs, dtype=np.float32),
            "advantages": np.asarray(shifted_advantages, dtype=np.float32),
        },
    )


def build_micro_batches(
    trajectories: list[MolOptTrajectory],
    *,
    max_padded_tokens_per_micro_batch: int = 16384,
) -> list[list[trio.Datum]]:
    """Pack trajectories into padded-token-area micro-batches with `n_k / N` advantage scaling.

    Sorting by sequence length minimizes padding waste, and scaling each micro-batch's
    advantages by `len(micro_batch) / len(trajectories)` preserves the exact global
    logical-batch gradient mean when PyTRIO averages loss per `forward_backward` call.
    """
    if not trajectories:
        return []

    total_n = len(trajectories)
    ordered = sorted(trajectories, key=lambda t: t.total_token_count)

    buckets: list[list[MolOptTrajectory]] = []
    current: list[MolOptTrajectory] = []
    current_max_len = 0

    for traj in ordered:
        seq_len = max(traj.total_token_count - 1, 1)
        prospective_max = max(current_max_len, seq_len)
        prospective_area = prospective_max * (len(current) + 1)

        if current and prospective_area > max_padded_tokens_per_micro_batch:
            buckets.append(current)
            current = [traj]
            current_max_len = seq_len
        else:
            current.append(traj)
            current_max_len = prospective_max

    if current:
        buckets.append(current)

    micro_batches: list[list[trio.Datum]] = []
    for bucket in buckets:
        scale = len(bucket) / total_n
        micro_batches.append([build_trajectory_datum(t, advantage_scale=scale) for t in bucket])

    return micro_batches
