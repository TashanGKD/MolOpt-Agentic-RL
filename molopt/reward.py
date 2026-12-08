"""Verifiable multi-objective scientific reward for MolOpt-Agent.

Design principles (anti-reward-hacking):
1. Outcome-only reward: we NEVER reward tool call count or intermediate thoughts.
   Tool usage policy emerges purely because RDKit observations improve final quality.
2. Scaffold/similarity gate: outputting an unrelated high-QED drug (e.g. caffeine)
   yields low Tanimoto similarity and is quadratically gated toward 0.
3. No-op penalty: copying the seed molecule unchanged yields negative reward (-0.2)
   even though similarity == 1.0.
4. Smooth continuous shaping: dense reward in [-0.5, 1.0] minimizes GRPO degenerate
   groups and accelerates convergence on 4B-8B open models.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from molopt.chemistry import MoleculeComparison, MoleculeProfile, analyze_molecule, compare_molecules
from molopt.data import MolOptTask
from molopt.docking import VinaDockingEngine, get_docking_engine

_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_FINAL_SMILES_RE = re.compile(r"(?:Final\s+SMILES|Optimized\s+SMILES)\s*:\s*`?([^\s`]+)`?", re.IGNORECASE)


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed verifiable reward breakdown for logging, analysis, and evaluation."""

    reward: float
    format_valid: bool
    smiles_valid: bool
    modified_from_seed: bool
    strict_success: bool
    extracted_smiles: str | None
    canonical_smiles: str | None
    qed: float | None
    delta_qed: float | None
    logp: float | None
    sa_score: float | None
    tanimoto: float | None
    num_alerts: int | None
    sim_gate: float
    qed_component: float
    logp_component: float
    sa_component: float
    alert_component: float
    reason: str
    docking_score: float | None = None
    delta_docking: float | None = None
    ligand_efficiency: float | None = None
    docking_component: float | None = None


def extract_final_smiles(text: str) -> str | None:
    """Extract the final candidate SMILES from assistant output.

    Primary contract: `<answer>SMILES</answer>`.
    Fallbacks supported only for robustness during base-model evaluation:
    `\\boxed{SMILES}` or `Final SMILES: <SMILES>`.
    """
    if not text:
        return None

    # Strip <think>...</think> blocks if any so we only inspect visible final answer.
    visible = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    tag_matches = _ANSWER_TAG_RE.findall(visible)
    if tag_matches:
        candidate = tag_matches[-1].strip().strip("`\"' ")
        # Take first whitespace-delimited token if the model appended extra text inside tag.
        if candidate:
            return candidate.splitlines()[0].strip().split()[0]

    boxed_matches = _BOXED_RE.findall(visible)
    if boxed_matches:
        candidate = boxed_matches[-1].strip().strip("`\"' ")
        if candidate:
            return candidate.splitlines()[0].strip().split()[0]

    line_matches = _FINAL_SMILES_RE.findall(visible)
    if line_matches:
        return line_matches[-1].strip().rstrip(".,;")

    return None


def _range_gaussian(value: float, low: float, high: float, scale: float = 1.5) -> float:
    """Return 1.0 inside [low, high], smoothly decaying outside."""
    if low <= value <= high:
        return 1.0
    dist = (low - value) if value < low else (value - high)
    return math.exp(-0.5 * (dist / scale) ** 2)


def _upper_bound_gaussian(value: float, ceiling: float, scale: float = 1.5) -> float:
    """Return 1.0 when value <= ceiling, smoothly decaying above ceiling."""
    if value <= ceiling:
        return 1.0
    return math.exp(-0.5 * ((value - ceiling) / scale) ** 2)


def compute_reward(
    task: MolOptTask,
    final_response_text: str,
    *,
    docking_engine: VinaDockingEngine | None = None,
) -> RewardBreakdown:
    """Compute the verifiable outcome reward for a completed rollout trajectory."""
    extracted = extract_final_smiles(final_response_text)
    if not extracted:
        return RewardBreakdown(
            reward=-0.5,
            format_valid=False,
            smiles_valid=False,
            modified_from_seed=False,
            strict_success=False,
            extracted_smiles=None,
            canonical_smiles=None,
            qed=None,
            delta_qed=None,
            logp=None,
            sa_score=None,
            tanimoto=None,
            num_alerts=None,
            sim_gate=0.0,
            qed_component=0.0,
            logp_component=0.0,
            sa_component=0.0,
            alert_component=0.0,
            reason="missing_answer_tag",
        )

    profile: MoleculeProfile = analyze_molecule(extracted)
    if not profile.valid:
        return RewardBreakdown(
            reward=-0.3,
            format_valid=True,
            smiles_valid=False,
            modified_from_seed=False,
            strict_success=False,
            extracted_smiles=extracted,
            canonical_smiles=None,
            qed=None,
            delta_qed=None,
            logp=None,
            sa_score=None,
            tanimoto=None,
            num_alerts=None,
            sim_gate=0.0,
            qed_component=0.0,
            logp_component=0.0,
            sa_component=0.0,
            alert_component=0.0,
            reason=f"invalid_smiles: {profile.error}",
        )

    comp: MoleculeComparison = compare_molecules(task.seed_smiles, extracted, compute_mcs=False)
    assert profile.qed is not None and profile.logp is not None and profile.sa_score is not None
    assert comp.valid and comp.tanimoto_similarity is not None and comp.delta_qed is not None

    if comp.is_identical:
        return RewardBreakdown(
            reward=-0.2,
            format_valid=True,
            smiles_valid=True,
            modified_from_seed=False,
            strict_success=False,
            extracted_smiles=extracted,
            canonical_smiles=profile.canonical_smiles,
            qed=profile.qed,
            delta_qed=0.0,
            logp=profile.logp,
            sa_score=profile.sa_score,
            tanimoto=1.0,
            num_alerts=len(profile.alerts),
            sim_gate=1.0,
            qed_component=0.0,
            logp_component=0.0,
            sa_component=0.0,
            alert_component=0.0,
            reason="unchanged_seed_molecule",
        )

    # 1. Anti-reward-hacking similarity gate
    if comp.tanimoto_similarity >= task.min_tanimoto:
        sim_gate = 1.0
    else:
        ratio = max(comp.tanimoto_similarity, 0.0) / max(task.min_tanimoto, 1e-6)
        sim_gate = ratio * ratio

    # 2. QED improvement + absolute drug-likeness component
    needed_gain = max(task.target_qed - task.seed_qed, 0.15)
    normalized_gain = max(0.0, min(1.0, comp.delta_qed / needed_gain))
    qed_abs = max(0.0, min(1.0, profile.qed / max(task.target_qed, 1e-6)))
    qed_component = 0.55 * normalized_gain + 0.45 * qed_abs
    # Penalize QED regressions so the agent strongly prefers positive ΔQED.
    if comp.delta_qed < 0.0:
        qed_component = max(0.0, qed_component + comp.delta_qed)

    # 3. Physicochemical & medicinal chemistry components
    logp_component = _range_gaussian(profile.logp, task.logp_min, task.logp_max, scale=1.5)
    sa_component = _upper_bound_gaussian(profile.sa_score, task.max_sa, scale=1.5)
    alert_component = max(0.0, 1.0 - 0.5 * len(profile.alerts))

    # 4A. Structure-based 3D docking task reward (B1)
    if task.is_docking_task and task.target_docking is not None:
        engine = docking_engine or (get_docking_engine(task.docking_target) if task.docking_target else None)
        if engine is None or profile.canonical_smiles is None:
            return RewardBreakdown(
                reward=-0.3,
                format_valid=True,
                smiles_valid=True,
                modified_from_seed=True,
                strict_success=False,
                extracted_smiles=extracted,
                canonical_smiles=profile.canonical_smiles,
                qed=profile.qed,
                delta_qed=comp.delta_qed,
                logp=profile.logp,
                sa_score=profile.sa_score,
                tanimoto=comp.tanimoto_similarity,
                num_alerts=len(profile.alerts),
                sim_gate=round(sim_gate, 4),
                qed_component=round(qed_component, 4),
                logp_component=round(logp_component, 4),
                sa_component=round(sa_component, 4),
                alert_component=round(alert_component, 4),
                reason="docking_engine_unavailable",
            )

        dock_res = engine.dock_smiles(profile.canonical_smiles)
        if not dock_res.valid or dock_res.affinity_kcal is None:
            return RewardBreakdown(
                reward=-0.3,
                format_valid=True,
                smiles_valid=True,
                modified_from_seed=True,
                strict_success=False,
                extracted_smiles=extracted,
                canonical_smiles=profile.canonical_smiles,
                qed=profile.qed,
                delta_qed=comp.delta_qed,
                logp=profile.logp,
                sa_score=profile.sa_score,
                tanimoto=comp.tanimoto_similarity,
                num_alerts=len(profile.alerts),
                sim_gate=round(sim_gate, 4),
                qed_component=round(qed_component, 4),
                logp_component=round(logp_component, 4),
                sa_component=round(sa_component, 4),
                alert_component=round(alert_component, 4),
                reason=f"docking_failed: {dock_res.error}",
            )

        affinity = dock_res.affinity_kcal
        seed_dock = task.seed_docking if task.seed_docking is not None else affinity
        delta_dock = round(affinity - seed_dock, 3)  # Negative = stronger binding
        gain = seed_dock - affinity  # Positive = improvement (kcal/mol)

        # Smooth docking score shaping: combines absolute target achievement + gain vs seed
        needed_gain = max(seed_dock - task.target_docking, task.min_docking_gain, 0.8)
        dock_abs = _upper_bound_gaussian(affinity, task.target_docking, scale=1.5)
        dock_gain_norm = max(0.0, min(1.0, gain / needed_gain))
        docking_component = 0.55 * dock_gain_norm + 0.45 * dock_abs
        if gain < 0.0:
            # Penalize binding regressions (weaker affinity than seed)
            docking_component = max(0.0, docking_component + 0.25 * gain)

        assert profile.mw is not None
        mw_component = _upper_bound_gaussian(profile.mw, task.max_mw, scale=60.0)

        strict_success = (
            affinity <= task.target_docking
            and gain >= task.min_docking_gain
            and profile.qed >= task.target_qed
            and comp.tanimoto_similarity >= task.min_tanimoto
            and task.logp_min <= profile.logp <= task.logp_max
            and profile.sa_score <= task.max_sa
            and profile.mw <= task.max_mw
            and len(profile.alerts) == 0
        )

        weighted_score = (
            0.40 * docking_component
            + 0.20 * qed_component
            + 0.15 * sa_component
            + 0.10 * logp_component
            + 0.10 * alert_component
            + 0.05 * mw_component
        )
        bonus = 0.15 if strict_success else 0.0
        total_reward = sim_gate * min(1.0, 0.85 * weighted_score + bonus)

        return RewardBreakdown(
            reward=round(float(total_reward), 6),
            format_valid=True,
            smiles_valid=True,
            modified_from_seed=True,
            strict_success=strict_success,
            extracted_smiles=extracted,
            canonical_smiles=profile.canonical_smiles,
            qed=profile.qed,
            delta_qed=comp.delta_qed,
            logp=profile.logp,
            sa_score=profile.sa_score,
            tanimoto=comp.tanimoto_similarity,
            num_alerts=len(profile.alerts),
            sim_gate=round(sim_gate, 4),
            qed_component=round(qed_component, 4),
            logp_component=round(logp_component, 4),
            sa_component=round(sa_component, 4),
            alert_component=round(alert_component, 4),
            reason="success" if strict_success else "partial_optimization",
            docking_score=affinity,
            delta_docking=delta_dock,
            ligand_efficiency=dock_res.ligand_efficiency,
            docking_component=round(docking_component, 4),
        )

    # 4B. Standard 2D physicochemical multi-objective success check (v1-v3.1)
    strict_success = (
        profile.qed >= task.target_qed
        and comp.tanimoto_similarity >= task.min_tanimoto
        and task.logp_min <= profile.logp <= task.logp_max
        and profile.sa_score <= task.max_sa
        and len(profile.alerts) == 0
    )

    weighted_score = (
        0.45 * qed_component
        + 0.20 * logp_component
        + 0.20 * sa_component
        + 0.15 * alert_component
    )
    bonus = 0.15 if strict_success else 0.0
    total_reward = sim_gate * min(1.0, 0.85 * weighted_score + bonus)

    return RewardBreakdown(
        reward=round(float(total_reward), 6),
        format_valid=True,
        smiles_valid=True,
        modified_from_seed=True,
        strict_success=strict_success,
        extracted_smiles=extracted,
        canonical_smiles=profile.canonical_smiles,
        qed=profile.qed,
        delta_qed=comp.delta_qed,
        logp=profile.logp,
        sa_score=profile.sa_score,
        tanimoto=comp.tanimoto_similarity,
        num_alerts=len(profile.alerts),
        sim_gate=round(sim_gate, 4),
        qed_component=round(qed_component, 4),
        logp_component=round(logp_component, 4),
        sa_component=round(sa_component, 4),
        alert_component=round(alert_component, 4),
        reason="success" if strict_success else "partial_optimization",
    )
