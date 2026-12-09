"""Local RDKit tool backend for MolOpt-Agent.

The tool environment is deterministic, purely local (CPU, <5ms per call),
and never participates in gradient updates — matching PyTRIO's ReTool / Search-R1
separation between remote LLM training and local scientific simulation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from molopt.chemistry import (
    MoleculeComparison,
    MoleculeProfile,
    analyze_molecule,
    compare_molecules,
)
from molopt.data import MolOptTask
from molopt.docking import DockingResult, VinaDockingEngine, get_docking_engine
from molopt.interactions import PocketInteractionReport, get_pocket_analyzer


@dataclass
class ToolCallRecord:
    """Audit record of one tool call inside a trajectory."""

    turn: int
    tool_name: str
    arguments: dict[str, Any]
    success: bool
    valid_smiles: bool
    canonical_smiles: str | None
    profile: MoleculeProfile | None
    comparison: MoleculeComparison | None
    observation: str
    latency_ms: float
    docking_result: DockingResult | None = None
    pocket_report: PocketInteractionReport | None = None


@dataclass
class ToolStats:
    """Aggregated tool execution metrics for logging to SwanLab."""

    total_calls: int = 0
    success_calls: int = 0
    error_calls: int = 0
    valid_smiles_calls: int = 0
    invalid_smiles_calls: int = 0
    docking_calls: int = 0
    total_latency_ms: float = 0.0
    records: list[ToolCallRecord] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.success_calls / self.total_calls if self.total_calls else 0.0

    @property
    def valid_smiles_rate(self) -> float:
        denom = self.valid_smiles_calls + self.invalid_smiles_calls
        return self.valid_smiles_calls / denom if denom else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return self.total_latency_ms / self.total_calls if self.total_calls else 0.0


def _build_diagnostic_hints(
    task: MolOptTask,
    profile: MoleculeProfile,
    comparison: MoleculeComparison | None,
    docking: DockingResult | None = None,
) -> list[str]:
    """Generate concise, deterministic cheminformatics & docking diagnostics."""
    hints: list[str] = []
    assert profile.qed is not None and profile.logp is not None and profile.sa_score is not None
    assert profile.mw is not None

    if comparison is not None and comparison.valid:
        if comparison.is_identical:
            hints.append("Candidate is identical to the seed molecule; make a structural modification.")
        if comparison.tanimoto_similarity is not None and comparison.tanimoto_similarity < task.min_tanimoto:
            hints.append(
                f"Tanimoto similarity ({comparison.tanimoto_similarity:.3f}) is below "
                f"the required floor ({task.min_tanimoto:.2f}); preserve more of the core scaffold."
            )

    if task.is_docking_task and task.target_docking is not None:
        if docking is None:
            hints.append(
                f"2D pre-screen only: call `dock_molecule` to verify 3D binding affinity "
                f"(target <= {task.target_docking:.2f} kcal/mol)."
            )
        elif not docking.valid or docking.affinity_kcal is None:
            hints.append(f"3D docking failed ({docking.error}); adjust geometry or strained rings and retry.")
        else:
            if docking.affinity_kcal > task.target_docking:
                hints.append(
                    f"Docking score ({docking.affinity_kcal:.2f} kcal/mol) is weaker than target "
                    f"(<= {task.target_docking:.2f} kcal/mol); add complementary H-bond donor/acceptor or "
                    "compact hydrophobic fit without exceeding MW 500 Da."
                )
            if task.seed_docking is not None:
                gain = task.seed_docking - docking.affinity_kcal
                if gain < task.min_docking_gain:
                    hints.append(
                        f"Binding gain vs seed ({gain:+.2f} kcal/mol) is below required "
                        f"+{task.min_docking_gain:.2f} kcal/mol improvement."
                    )

    if profile.qed < task.target_qed:
        hints.append(f"QED ({profile.qed:.3f}) is still below target ({task.target_qed:.2f}).")

    if profile.logp > task.logp_max:
        hints.append(
            f"LogP ({profile.logp:.2f}) is above target ceiling ({task.logp_max:.2f}); "
            "consider replacing lipophilic groups (e.g., halogens/alkyl chains) with polar bioisosteres."
        )
    elif profile.logp < task.logp_min:
        hints.append(
            f"LogP ({profile.logp:.2f}) is below target floor ({task.logp_min:.2f}); "
            "consider reducing excess polar groups or adding small lipophilic substituents."
        )

    if profile.sa_score > task.max_sa:
        hints.append(
            f"SA Score ({profile.sa_score:.2f}) exceeds ceiling ({task.max_sa:.2f}); "
            "simplify complex rings/stereocenters for easier synthesis."
        )

    if profile.mw > task.max_mw:
        hints.append(
            f"Molecular weight ({profile.mw:.1f} Da) exceeds {task.max_mw:.0f} Da limit; "
            "trim bulky groups rather than bloating MW for docking score."
        )

    if profile.alerts:
        alert_preview = ", ".join(profile.alerts[:4])
        hints.append(f"Structural alerts detected ({len(profile.alerts)}): {alert_preview}. Remove/replace alert motifs.")

    if not hints:
        if task.is_docking_task:
            hints.append("All 3D docking, drug-likeness, similarity, MW, and safety criteria are satisfied!")
        else:
            hints.append("All target physicochemical, similarity, and medicinal-chemistry criteria are satisfied!")

    return hints


class RDKitToolExecutor:
    """Per-trajectory RDKit (+ optional AutoDock Vina) tool executor bound to a MolOptTask."""

    def __init__(
        self,
        task: MolOptTask,
        *,
        docking_engine: VinaDockingEngine | None = None,
        pocket_feedback: bool = False,
    ) -> None:
        self.task = task
        self.docking_engine = docking_engine
        self.pocket_feedback = pocket_feedback
        self.stats = ToolStats()

    def _resolve_docking_engine(self) -> VinaDockingEngine | None:
        if self.docking_engine is not None:
            return self.docking_engine
        if self.task.docking_target:
            self.docking_engine = get_docking_engine(self.task.docking_target)
            return self.docking_engine
        return None

    def execute(self, tool_name: str, arguments: dict[str, Any], turn: int) -> ToolCallRecord:
        """Execute a tool call synchronously and return a structured record."""
        t0 = time.perf_counter()
        self.stats.total_calls += 1

        try:
            if tool_name == "evaluate_molecule":
                record = self._run_evaluate_molecule(arguments, turn, t0)
            elif tool_name == "dock_molecule":
                record = self._run_dock_molecule(arguments, turn, t0)
            elif tool_name == "compare_molecules":
                record = self._run_compare_molecules(arguments, turn, t0)
            else:
                avail = (
                    "evaluate_molecule, dock_molecule, compare_molecules"
                    if self.task.is_docking_task
                    else "evaluate_molecule, compare_molecules"
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                obs = json.dumps(
                    {"error": f"Unknown tool '{tool_name}'. Available tools: {avail}."},
                    ensure_ascii=False,
                )
                self.stats.error_calls += 1
                self.stats.total_latency_ms += latency_ms
                record = ToolCallRecord(
                    turn=turn,
                    tool_name=tool_name,
                    arguments=arguments,
                    success=False,
                    valid_smiles=False,
                    canonical_smiles=None,
                    profile=None,
                    comparison=None,
                    observation=obs,
                    latency_ms=latency_ms,
                )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            obs = json.dumps({"error": f"Tool execution error: {exc}"}, ensure_ascii=False)
            self.stats.error_calls += 1
            self.stats.total_latency_ms += latency_ms
            record = ToolCallRecord(
                turn=turn,
                tool_name=tool_name,
                arguments=arguments,
                success=False,
                valid_smiles=False,
                canonical_smiles=None,
                profile=None,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        self.stats.records.append(record)
        return record

    def _run_evaluate_molecule(
        self,
        arguments: dict[str, Any],
        turn: int,
        t0: float,
    ) -> ToolCallRecord:
        smiles = arguments.get("smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.error_calls += 1
            self.stats.invalid_smiles_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {"valid": False, "error": "Argument 'smiles' must be a non-empty string."},
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="evaluate_molecule",
                arguments=arguments,
                success=False,
                valid_smiles=False,
                canonical_smiles=None,
                profile=None,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        profile = analyze_molecule(smiles)
        if not profile.valid:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.success_calls += 1
            self.stats.invalid_smiles_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {
                    "valid": False,
                    "input_smiles": smiles,
                    "error": profile.error,
                    "hint": "Fix SMILES syntax, ring closure digits, parentheses, or atom valences and retry.",
                },
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="evaluate_molecule",
                arguments=arguments,
                success=True,
                valid_smiles=False,
                canonical_smiles=None,
                profile=profile,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        comparison = compare_molecules(self.task.seed_smiles, smiles, compute_mcs=False)
        hints = _build_diagnostic_hints(self.task, profile, comparison)

        assert profile.qed is not None and profile.logp is not None and profile.sa_score is not None
        assert comparison.tanimoto_similarity is not None
        checks = {
            "qed_ok": profile.qed >= self.task.target_qed,
            "tanimoto_ok": comparison.tanimoto_similarity >= self.task.min_tanimoto,
            "logp_ok": self.task.logp_min <= profile.logp <= self.task.logp_max,
            "sa_ok": profile.sa_score <= self.task.max_sa,
            "alerts_clean": len(profile.alerts) == 0,
            "modified_from_seed": not comparison.is_identical,
        }

        payload = {
            "valid": True,
            "canonical_smiles": profile.canonical_smiles,
            "properties": {
                "QED": profile.qed,
                "LogP": profile.logp,
                "SA_Score": profile.sa_score,
                "MW": profile.mw,
                "TPSA": profile.tpsa,
                "HBD": profile.hbd,
                "HBA": profile.hba,
                "RotBonds": profile.rotatable_bonds,
                "Lipinski_Violations": profile.lipinski_violations,
            },
            "alerts": list(profile.alerts),
            "vs_seed": {
                "is_identical": comparison.is_identical,
                "tanimoto_similarity": comparison.tanimoto_similarity,
                "scaffold_similarity": comparison.scaffold_similarity,
                "delta_QED": comparison.delta_qed,
                "delta_LogP": comparison.delta_logp,
                "delta_SA": comparison.delta_sa,
            },
            "constraint_checks": checks,
            "diagnostics": hints,
        }

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.success_calls += 1
        self.stats.valid_smiles_calls += 1
        self.stats.total_latency_ms += latency_ms
        obs = json.dumps(payload, ensure_ascii=False)
        return ToolCallRecord(
            turn=turn,
            tool_name="evaluate_molecule",
            arguments=arguments,
            success=True,
            valid_smiles=True,
            canonical_smiles=profile.canonical_smiles,
            profile=profile,
            comparison=comparison,
            observation=obs,
            latency_ms=latency_ms,
        )

    def _run_dock_molecule(
        self,
        arguments: dict[str, Any],
        turn: int,
        t0: float,
    ) -> ToolCallRecord:
        self.stats.docking_calls += 1
        smiles = arguments.get("smiles")
        if not isinstance(smiles, str) or not smiles.strip():
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.error_calls += 1
            self.stats.invalid_smiles_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {"valid": False, "error": "Argument 'smiles' must be a non-empty string."},
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="dock_molecule",
                arguments=arguments,
                success=False,
                valid_smiles=False,
                canonical_smiles=None,
                profile=None,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        engine = self._resolve_docking_engine()
        if engine is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.error_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {"valid": False, "error": "No docking target configured for this task."},
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="dock_molecule",
                arguments=arguments,
                success=False,
                valid_smiles=False,
                canonical_smiles=None,
                profile=None,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        profile = analyze_molecule(smiles)
        if not profile.valid or profile.canonical_smiles is None:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.success_calls += 1
            self.stats.invalid_smiles_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {
                    "valid": False,
                    "input_smiles": smiles,
                    "error": profile.error,
                    "hint": "Fix SMILES syntax/valences before docking.",
                },
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="dock_molecule",
                arguments=arguments,
                success=True,
                valid_smiles=False,
                canonical_smiles=None,
                profile=profile,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        comparison = compare_molecules(self.task.seed_smiles, profile.canonical_smiles, compute_mcs=False)
        dock_res = engine.dock_smiles(profile.canonical_smiles)
        hints = _build_diagnostic_hints(self.task, profile, comparison, docking=dock_res)

        pocket_report: PocketInteractionReport | None = None
        if self.pocket_feedback and dock_res.valid and dock_res.docked_pdbqt:
            analyzer = get_pocket_analyzer(engine.target)
            pocket_report = analyzer.analyze_pose(
                dock_res.docked_pdbqt,
                affinity_kcal=dock_res.affinity_kcal,
                target_docking=self.task.target_docking,
            )
            if pocket_report.valid and pocket_report.pocket_hints:
                hints.extend(pocket_report.pocket_hints)

        assert profile.qed is not None and profile.logp is not None and profile.sa_score is not None
        assert profile.mw is not None and comparison.tanimoto_similarity is not None

        delta_dock = (
            round(dock_res.affinity_kcal - self.task.seed_docking, 3)
            if (dock_res.valid and dock_res.affinity_kcal is not None and self.task.seed_docking is not None)
            else None
        )
        docking_ok = bool(
            dock_res.valid
            and dock_res.affinity_kcal is not None
            and self.task.target_docking is not None
            and dock_res.affinity_kcal <= self.task.target_docking
            and (delta_dock is None or delta_dock <= -self.task.min_docking_gain)
        )
        checks = {
            "docking_ok": docking_ok,
            "qed_ok": profile.qed >= self.task.target_qed,
            "tanimoto_ok": comparison.tanimoto_similarity >= self.task.min_tanimoto,
            "logp_ok": self.task.logp_min <= profile.logp <= self.task.logp_max,
            "sa_ok": profile.sa_score <= self.task.max_sa,
            "mw_ok": profile.mw <= self.task.max_mw,
            "alerts_clean": len(profile.alerts) == 0,
            "modified_from_seed": not comparison.is_identical,
        }

        payload = {
            "valid": True,
            "canonical_smiles": profile.canonical_smiles,
            "docking": {
                "target": engine.target.name,
                "valid": dock_res.valid,
                "affinity_kcal": dock_res.affinity_kcal,
                "delta_affinity_kcal": delta_dock,
                "ligand_efficiency": dock_res.ligand_efficiency,
                "error": dock_res.error,
            },
            "properties": {
                "QED": profile.qed,
                "LogP": profile.logp,
                "SA_Score": profile.sa_score,
                "MW": profile.mw,
                "TPSA": profile.tpsa,
                "HBD": profile.hbd,
                "HBA": profile.hba,
                "RotBonds": profile.rotatable_bonds,
            },
            "alerts": list(profile.alerts),
            "vs_seed": {
                "is_identical": comparison.is_identical,
                "tanimoto_similarity": comparison.tanimoto_similarity,
                "delta_QED": comparison.delta_qed,
                "delta_docking_kcal": delta_dock,
            },
            "constraint_checks": checks,
            "diagnostics": hints,
        }
        if pocket_report is not None and pocket_report.valid:
            payload["pocket_3d"] = pocket_report.to_tool_dict()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.success_calls += 1
        self.stats.valid_smiles_calls += 1
        self.stats.total_latency_ms += latency_ms
        obs = json.dumps(payload, ensure_ascii=False)
        return ToolCallRecord(
            turn=turn,
            tool_name="dock_molecule",
            arguments=arguments,
            success=True,
            valid_smiles=True,
            canonical_smiles=profile.canonical_smiles,
            profile=profile,
            comparison=comparison,
            observation=obs,
            latency_ms=latency_ms,
            docking_result=dock_res,
            pocket_report=pocket_report,
        )

    def _run_compare_molecules(
        self,
        arguments: dict[str, Any],
        turn: int,
        t0: float,
    ) -> ToolCallRecord:
        smiles_a = arguments.get("smiles_a")
        smiles_b = arguments.get("smiles_b")
        if not isinstance(smiles_a, str) or not isinstance(smiles_b, str):
            latency_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.error_calls += 1
            self.stats.invalid_smiles_calls += 1
            self.stats.total_latency_ms += latency_ms
            obs = json.dumps(
                {"valid": False, "error": "Arguments 'smiles_a' and 'smiles_b' must be strings."},
                ensure_ascii=False,
            )
            return ToolCallRecord(
                turn=turn,
                tool_name="compare_molecules",
                arguments=arguments,
                success=False,
                valid_smiles=False,
                canonical_smiles=None,
                profile=None,
                comparison=None,
                observation=obs,
                latency_ms=latency_ms,
            )

        comp = compare_molecules(smiles_a, smiles_b, compute_mcs=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.success_calls += 1
        if comp.valid:
            self.stats.valid_smiles_calls += 1
        else:
            self.stats.invalid_smiles_calls += 1
        self.stats.total_latency_ms += latency_ms

        obs = json.dumps(comp.to_dict(), ensure_ascii=False)
        return ToolCallRecord(
            turn=turn,
            tool_name="compare_molecules",
            arguments=arguments,
            success=True,
            valid_smiles=comp.valid,
            canonical_smiles=comp.candidate_canonical,
            profile=None,
            comparison=comp,
            observation=obs,
            latency_ms=latency_ms,
        )
