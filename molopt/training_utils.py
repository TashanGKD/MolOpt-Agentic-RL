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
    strict_success_bonus: float = 0.0,
    adv_clip: float = 0.0,
) -> tuple[list[MolOptTrajectory], GroupAdvantageStats]:
    """Compute group-relative advantages on complete task groups and return trainable trajectories.

    When `strict_success_bonus > 0`, adds a training-only bonus to trajectories that
    satisfy all 5 strict constraints (sharpening the gradient between near-miss partial
    optimizations and true strict successes while keeping logged `traj.reward` untouched).
    When `normalize_std` is True, divides by `max(std, eps)` so narrow high-reward bands
    on strong backbones (e.g. 27B in [0.65, 1.0]) retain strong unit-variance signal
    without amplifying near-zero noise when `eps` is set to a sensible floor (e.g. 0.05).
    """
    trainable: list[MolOptTrajectory] = []
    degenerate_groups = 0
    skipped_empty_assistant = 0

    for group in groups:
        if not group:
            continue
        rewards = [
            traj.reward
            + (
                strict_success_bonus
                if strict_success_bonus > 0.0
                and traj.reward_breakdown is not None
                and traj.reward_breakdown.strict_success
                else 0.0
            )
            for traj in group
        ]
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

        for traj, r_val in zip(group, rewards, strict=True):
            adv = (r_val - mean_r) / std_r
            if adv_clip > 0.0:
                adv = max(-adv_clip, min(adv_clip, adv))
            traj.advantage = adv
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
    kl_coef: float = 0.0,
    kl_clip: float = 10.0,
) -> trio.Datum:
    """Convert one multi-turn MolOptTrajectory into a right-shifted PyTRIO Datum.

    Autoregressive alignment:
        input_tokens  = full_tokens[:-1]
        target_tokens = full_tokens[1:]
        logprobs      = old_logprobs[1:]     (0.0 on prompt/observation tokens)
        advantages    = advantages[1:]       (0.0 on prompt/observation tokens)

    When `kl_coef > 0` and `traj.ref_logprobs` is populated, applies per-token
    reverse-KL regularization on assistant tokens:
        A_t = (traj.advantage - kl_coef * clip(old_lp_t - ref_lp_t, -kl_clip, kl_clip)) * advantage_scale
    """
    n = len(traj.tokens)
    if n < 2:
        raise ValueError(f"Trajectory too short to construct Datum: len={n}")
    if not (n == len(traj.old_logprobs) == len(traj.is_assistant_mask)):
        raise ValueError("Trajectory token, logprob, and assistant mask lengths must match.")
    use_kl = kl_coef > 0.0 and traj.ref_logprobs is not None
    if use_kl and len(traj.ref_logprobs) != n:  # type: ignore[arg-type]
        raise ValueError(
            f"Trajectory ref_logprobs length mismatch: {len(traj.ref_logprobs)} != {n}"  # type: ignore[arg-type]
        )

    input_tokens = traj.tokens[:-1]
    target_tokens = traj.tokens[1:]

    shifted_logprobs: list[float] = []
    shifted_advantages: list[float] = []
    ref_slice = traj.ref_logprobs[1:] if use_kl and traj.ref_logprobs is not None else [None] * (n - 1)

    for lp, ref_lp, is_asst in zip(
        traj.old_logprobs[1:],
        ref_slice,
        traj.is_assistant_mask[1:],
        strict=True,
    ):
        if not is_asst:
            shifted_logprobs.append(0.0)
            shifted_advantages.append(0.0)
            continue

        old_lp_f = float(lp)
        shifted_logprobs.append(old_lp_f)
        token_adv = float(traj.advantage)
        if use_kl and ref_lp is not None:
            rev_kl = old_lp_f - float(ref_lp)
            if kl_clip > 0.0:
                rev_kl = max(-kl_clip, min(kl_clip, rev_kl))
            token_adv -= kl_coef * rev_kl
        shifted_advantages.append(float(token_adv * advantage_scale))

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


def summarize_reverse_kl(
    trajectories: list[MolOptTrajectory],
    *,
    kl_clip: float = 10.0,
) -> dict[str, float]:
    """Compute assistant-token reverse-KL diagnostics across trajectories."""
    raw_kls: list[float] = []
    clipped_kls: list[float] = []
    for traj in trajectories:
        if traj.ref_logprobs is None or len(traj.ref_logprobs) != len(traj.tokens):
            continue
        for lp, ref_lp, is_asst in zip(
            traj.old_logprobs[1:],
            traj.ref_logprobs[1:],
            traj.is_assistant_mask[1:],
            strict=True,
        ):
            if not is_asst or ref_lp is None:
                continue
            rk = float(lp) - float(ref_lp)
            raw_kls.append(rk)
            clipped_kls.append(max(-kl_clip, min(kl_clip, rk)) if kl_clip > 0.0 else rk)

    if not raw_kls:
        return {}
    raw_arr = np.asarray(raw_kls, dtype=np.float64)
    clip_arr = np.asarray(clipped_kls, dtype=np.float64)
    return {
        "train/reverse_kl_mean": float(np.mean(raw_arr)),
        "train/reverse_kl_abs_mean": float(np.mean(np.abs(raw_arr))),
        "train/reverse_kl_clipped_mean": float(np.mean(clip_arr)),
    }


def build_micro_batches(
    trajectories: list[MolOptTrajectory],
    *,
    max_padded_tokens_per_micro_batch: int = 16384,
    kl_coef: float = 0.0,
    kl_clip: float = 10.0,
    length_normalize: str = "none",
) -> list[list[trio.Datum]]:
    """Pack trajectories into padded-token-area micro-batches with `n_k / N` advantage scaling.

    Sorting by sequence length minimizes padding waste, and scaling each micro-batch's
    advantages by `len(micro_batch) / len(trajectories)` preserves the exact global
    logical-batch gradient mean when PyTRIO averages loss per `forward_backward` call.

    When `length_normalize == "per_trajectory"`, each trajectory's advantage is further
    weighted by `mean_assistant_tokens / traj.assistant_token_count` so long rambling
    failed trajectories do not outweigh shorter successful trajectories (exact GRPO
    per-sequence weighting with preserved global gradient magnitude).
    """
    if not trajectories:
        return []
    if length_normalize not in ("none", "per_trajectory"):
        raise ValueError(f"Unsupported length_normalize mode: {length_normalize}")

    total_n = len(trajectories)
    mean_asst_tokens = (
        sum(max(t.assistant_token_count, 1) for t in trajectories) / float(total_n)
        if length_normalize == "per_trajectory"
        else 1.0
    )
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
        batch_scale = len(bucket) / total_n
        datums: list[trio.Datum] = []
        for t in bucket:
            len_scale = (
                mean_asst_tokens / float(max(t.assistant_token_count, 1))
                if length_normalize == "per_trajectory"
                else 1.0
            )
            datums.append(
                build_trajectory_datum(
                    t,
                    advantage_scale=batch_scale * len_scale,
                    kl_coef=kl_coef,
                    kl_clip=kl_clip,
                )
            )
        micro_batches.append(datums)

    return micro_batches
