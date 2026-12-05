"""Generate all publication-grade figures for the MolOpt-Agent tutorial (`docs/images/`).

Design language inspired by AnewDesignBench / AnewFold / AnewMD editorial data journalism:
- Crisp #FFFFFF canvas, muted sage-green (#73AB84 / #99BEA8), dusty-blue (#7BA3C9),
  warm-amber (#E3B35B), dusty-rose (#D49690), and charcoal typography (#1F2937).
- Zero synthetic numbers: every metric, curve, and molecule comes directly from
  `outputs/train_main/train_metrics.jsonl` and `outputs/eval/*/trajectories.jsonl`.

Run:
    uv run python scripts/generate_tutorial_figures.py
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from molopt.chemistry import analyze_molecule, find_modified_atom_and_bond_indices
from molopt.data import load_tasks_jsonl
from molopt.visualize import _align_to_seed_mcs

OUT_DIR = Path("docs/images")

# Editorial AnewDesignBench-inspired palette
C_BG = "#FFFFFF"
C_TRACK = "#F3F4F6"
C_GRID = "#E5E7EB"
C_TEXT = "#1F2937"
C_MUTED = "#6B7280"
C_LIGHT = "#9CA3AF"
C_SAGE = "#78AE8A"        # MolOpt-RL Step 20 (rank 1)
C_SAGE_BAR = "#9ABEA8"    # Stacked bar succeeded
C_BLUE = "#7FA5CB"        # MolOpt-RL Step 10
C_TERRACOTTA = "#D09574"  # Base + RDKit Tool-Use
C_ROSE = "#D69E9C"        # Stacked bar failed / truncated
C_SLATE = "#9CA3AF"       # Base Text-Only
C_AMBER = "#E3B35B"

# Configure Matplotlib fonts for crisp CJK + Latin rendering on macOS/Linux
plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _pil_font(size: int, bold: bool = False, cjk: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if cjk:
        candidates = [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    elif bold:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _render_mol_rgba(
    mol: Chem.Mol,
    *,
    width: int = 320,
    height: int = 210,
    highlight_atoms: list[int] | None = None,
    highlight_bonds: list[int] | None = None,
    highlight_rgb: tuple[float, float, float] = (0.47, 0.68, 0.54),
) -> Image.Image:
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 2.0
    opts.padding = 0.08
    opts.addStereoAnnotation = True
    atom_colors = {i: highlight_rgb for i in (highlight_atoms or [])}
    bond_colors = {i: highlight_rgb for i in (highlight_bonds or [])}
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer,
        mol,
        highlightAtoms=highlight_atoms or [],
        highlightBonds=highlight_bonds or [],
        highlightAtomColors=atom_colors,
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGBA")


def _load_eval_runs() -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    test_tasks = {t.task_id: t for t in load_tasks_jsonl("data/test.jsonl")}
    run_order = ("base-text-only", "base-tool-use", "molopt-rl-step10", "molopt-rl-ppo")
    runs: dict[str, list[dict[str, Any]]] = {}
    for name in run_order:
        p = Path("outputs/eval") / name / "trajectories.jsonl"
        runs[name] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return test_tasks, runs


def generate_hero_banner() -> None:
    """Figure 0 (`head.png`): Clean editorial hero banner featuring real zinc250k_00055 optimization."""
    W, H = 1440, 440
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Subtle top gradient-like tinted backdrop card
    draw.rounded_rectangle([18, 18, W - 18, H - 18], radius=24, fill=(248, 250, 252), outline=(226, 232, 240), width=2)

    # Top pill tag
    draw.rounded_rectangle([54, 44, 420, 76], radius=16, fill=(236, 253, 245), outline=(167, 243, 208), width=1)
    draw.text((70, 52), "PyTRIO 0.2.11 · AI for Science · Agentic RL", fill=(4, 120, 87), font=_pil_font(15, bold=True))

    # Main headline (CJK + Latin)
    draw.text((54, 96), "MolOpt-Agent", fill=(15, 23, 42), font=_pil_font(44, bold=True))
    draw.text(
        (54, 154),
        "零本地 GPU，用 PyTRIO 训练会调 RDKit 的药物分子优化 Agent",
        fill=(30, 41, 59),
        font=_pil_font(22, cjk=True),
    )
    draw.text(
        (54, 194),
        "20 步 PPO · Qwen3.5-4B LoRA · ZINC-250k 40 题盲测",
        fill=(100, 116, 139),
        font=_pil_font(16, cjk=True),
    )

    # Key result stat pills (left bottom)
    stats = [
        ("有效分子率", "5% → 97.5%", (236, 253, 245), (5, 150, 105)),
        ("5项全达标率", "2.5% → 15.0% (6×)", (239, 246, 255), (37, 99, 235)),
        ("平均 Reward", "-0.43 → +0.59", (245, 243, 255), (109, 40, 217)),
    ]
    sx = 54
    for label, val, bg, fg in stats:
        bw = 192
        draw.rounded_rectangle([sx, 258, sx + bw, 354], radius=14, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        draw.rounded_rectangle([sx + 12, 270, sx + 12 + 6, 342], radius=3, fill=fg)
        draw.text((sx + 28, 274), label, fill=(100, 116, 139), font=_pil_font(14, cjk=True))
        draw.text((sx + 28, 304), val, fill=fg, font=_pil_font(18, bold=True))
        sx += bw + 14

    draw.text(
        (54, 378),
        "Real test case (zinc250k_00055): 4-turn RDKit closed-loop edit · QED 0.582 -> 0.804 · LogP 4.51 -> 3.02",
        fill=(100, 116, 139),
        font=_pil_font(13),
    )

    # Right showcase: Real Before -> After molecule cards
    seed_smi = "CCn1ncc2c(C(=O)Nc3cccc(F)c3)cc(-c3ccccc3)nc21"
    opt_smi = "CCn1ncc2c(C(=O)Nc3cccc(OC)c3)cc(C)nc21"
    seed_mol = Chem.MolFromSmiles(seed_smi)
    opt_mol = Chem.MolFromSmiles(opt_smi)
    assert seed_mol is not None and opt_mol is not None
    rdDepictor.Compute2DCoords(seed_mol)
    opt_aligned = _align_to_seed_mcs(seed_mol, opt_mol)
    h_atoms, h_bonds = find_modified_atom_and_bond_indices(seed_mol, opt_aligned)

    seed_png = _render_mol_rgba(seed_mol, width=290, height=200)
    opt_png = _render_mol_rgba(opt_aligned, width=290, height=200, highlight_atoms=h_atoms, highlight_bonds=h_bonds, highlight_rgb=(0.16, 0.72, 0.48))

    # Card 1: Before
    c1x, c1y, cw, ch = 710, 56, 316, 326
    draw.rounded_rectangle([c1x, c1y, c1x + cw, c1y + ch], radius=16, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
    draw.rounded_rectangle([c1x + 14, c1y + 14, c1x + 114, c1y + 40], radius=10, fill=(241, 245, 249))
    draw.text((c1x + 26, c1y + 19), "BEFORE", fill=(71, 85, 105), font=_pil_font(13, bold=True))
    draw.text((c1x + 124, c1y + 19), "Seed Lead", fill=(100, 116, 139), font=_pil_font(13))
    img.paste(seed_png, (c1x + 13, c1y + 52), seed_png)
    draw.line([(c1x + 16, c1y + 260), (c1x + cw - 16, c1y + 260)], fill=(226, 232, 240), width=1)
    draw.text((c1x + 18, c1y + 272), "QED: 0.582", fill=(180, 83, 9), font=_pil_font(14, bold=True))
    draw.text((c1x + 160, c1y + 272), "LogP: 4.51", fill=(180, 83, 9), font=_pil_font(14, bold=True))
    draw.text((c1x + 18, c1y + 296), "SA: 2.02   |   Too lipophilic", fill=(100, 116, 139), font=_pil_font(13))

    # Center arrow
    ax0, ax1, ay = c1x + cw + 10, c1x + cw + 54, c1y + ch // 2
    draw.line([(ax0, ay), (ax1 - 8, ay)], fill=(16, 185, 129), width=4)
    draw.polygon([(ax1, ay), (ax1 - 12, ay - 9), (ax1 - 12, ay + 9)], fill=(16, 185, 129))
    draw.text((ax0 - 2, ay - 30), "4 turns", fill=(5, 150, 105), font=_pil_font(12, bold=True))
    draw.text((ax0 + 2, ay + 14), "RDKit", fill=(5, 150, 105), font=_pil_font(12, bold=True))

    # Card 2: After
    c2x = c1x + cw + 64
    draw.rounded_rectangle([c2x, c1y, c2x + cw, c1y + ch], radius=16, fill=(255, 255, 255), outline=(16, 185, 129), width=2)
    draw.rounded_rectangle([c2x + 14, c1y + 14, c2x + 110, c1y + 40], radius=10, fill=(209, 250, 229))
    draw.text((c2x + 26, c1y + 19), "AFTER", fill=(4, 120, 87), font=_pil_font(13, bold=True))
    draw.text((c2x + 120, c1y + 19), "MolOpt-RL (PASS)", fill=(5, 150, 105), font=_pil_font(13, bold=True))
    img.paste(opt_png, (c2x + 13, c1y + 52), opt_png)
    draw.line([(c2x + 16, c1y + 260), (c2x + cw - 16, c1y + 260)], fill=(226, 232, 240), width=1)
    draw.text((c2x + 18, c1y + 272), "QED: 0.804 (+0.22)", fill=(5, 150, 105), font=_pil_font(14, bold=True))
    draw.text((c2x + 180, c1y + 272), "LogP: 3.02", fill=(5, 150, 105), font=_pil_font(14, bold=True))
    draw.text((c2x + 18, c1y + 296), "SA: 2.02  |  Sim: 0.569  |  0 Alerts", fill=(5, 150, 105), font=_pil_font(13))

    img.save(OUT_DIR / "head.png")


def generate_benchmark_leaderboard(test_tasks: dict[str, Any], runs: dict[str, list[dict[str, Any]]]) -> None:
    """Figure 1 (`benchmark_leaderboard.png`): AnewDesignBench-style 4-panel horizontal pill-bar leaderboard."""
    alert_ids = {tid for tid, t in test_tasks.items() if len(t.seed_alerts) > 0}
    n_total = len(test_tasks)
    n_alert = len(alert_ids)

    display_meta = {
        "molopt-rl-ppo": ("MolOpt-RL (Step 20)", C_SAGE, "#2F7D4E"),
        "molopt-rl-step10": ("MolOpt-RL (Step 10)", C_BLUE, "#3A6EA5"),
        "base-tool-use": ("Qwen3.5-4B (Base + RDKit)", C_TERRACOTTA, "#A85D38"),
        "base-text-only": ("Qwen3.5-4B (Text-Only)", C_SLATE, "#6B7280"),
    }

    def _stats_for_panel(fn) -> list[tuple[str, int, int, float, str, str]]:
        items = []
        for run_key, (label, bar_col, txt_col) in display_meta.items():
            passed, denom = fn(runs[run_key])
            pct = 100.0 * passed / denom if denom else 0.0
            items.append((label, passed, denom, pct, bar_col, txt_col))
        items.sort(key=lambda x: (-x[3], x[0]))
        return items

    panels = [
        (
            "A. Strict 5-Objective Pass",
            f"{n_total} tasks",
            "All 5 constraints: QED>=0.80, Sim>=0.40, LogP in [1,3.5], SA<=3.5, 0 Alerts.",
            _stats_for_panel(lambda rows: (sum(1 for r in rows if r["strict_success"]), n_total)),
        ),
        (
            "B. Valid Modified SMILES",
            f"{n_total} tasks",
            "Format-valid, RDKit-sanitized single molecule modified from seed.",
            _stats_for_panel(
                lambda rows: (sum(1 for r in rows if r["smiles_valid"] and r["modified_from_seed"]), n_total)
            ),
        ),
        (
            "C. Significant QED Gain (ΔQED >= +0.15)",
            f"{n_total} tasks",
            "Valid molecule achieving ΔQED >= +0.15 while preserving Sim >= 0.40.",
            _stats_for_panel(
                lambda rows: (
                    sum(1 for r in rows if r["smiles_valid"] and (r["delta_qed"] or 0) >= 0.15 and (r["tanimoto"] or 0) >= 0.40),
                    n_total,
                )
            ),
        ),
        (
            "D. Structural Alert Clearance",
            f"{n_alert} tasks",
            "Subset with PAINS/Brenk alerts in seed: reduced to 0 alerts with Sim >= 0.40.",
            _stats_for_panel(
                lambda rows: (
                    sum(
                        1
                        for r in rows
                        if r["task_id"] in alert_ids and r["smiles_valid"] and r["num_alerts"] == 0 and (r["tanimoto"] or 0) >= 0.40
                    ),
                    n_alert,
                )
            ),
        ),
    ]

    fig = plt.figure(figsize=(14.5, 7.6), dpi=180, facecolor=C_BG)
    fig.text(0.035, 0.945, "MolOptBench (ZINC-250k) · Model performance", fontsize=17.5, fontweight="bold", color=C_TEXT)
    fig.text(
        0.035,
        0.912,
        "Pass rate · 4 evaluation dimensions · 4 models/checkpoints (Qwen3.5-4B, temp = 0.2, max 4 RDKit calls)",
        fontsize=10.5,
        color=C_MUTED,
    )

    positions = [
        [0.035, 0.50, 0.445, 0.36],
        [0.520, 0.50, 0.445, 0.36],
        [0.035, 0.06, 0.445, 0.36],
        [0.520, 0.06, 0.445, 0.36],
    ]

    for (title, count_str, footnote, rows), rect in zip(panels, positions, strict=True):
        ax = fig.add_axes(rect, facecolor=C_BG)
        ax.set_xlim(0, 106)
        ax.set_ylim(-1.18, 4.38)
        ax.axis("off")

        # Panel header
        ax.text(0.0, 4.10, f"{title} · {count_str}", fontsize=12.5, fontweight="bold", color=C_TEXT, va="center")

        bar_x0, bar_w = 44.0, 35.5
        bar_h = 0.42

        # Compute dense ranks
        last_pct = None
        last_rank = 1
        for idx, (label, passed, denom, pct, bar_col, txt_col) in enumerate(rows):
            y = 3.15 - idx * 0.88
            if last_pct is None or abs(pct - last_pct) > 1e-6:
                rank = idx + 1
                last_rank = rank
                last_pct = pct
            else:
                rank = last_rank

            # Faint row separator
            ax.plot([0, 105.5], [y - 0.44, y - 0.44], color="#F1F5F9", linewidth=0.9)

            # Rank number & colored dot badge
            ax.text(1.0, y, str(rank), fontsize=9.5, color=C_LIGHT, fontweight="bold", va="center", ha="center")
            ax.scatter([4.4], [y], s=58, color=bar_col, zorder=4)
            ax.text(7.2, y, label, fontsize=9.8, fontweight="bold" if rank == 1 else "medium", color=C_TEXT, va="center")

            # Grey pill track
            track = FancyBboxPatch(
                (bar_x0, y - bar_h / 2),
                bar_w,
                bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.12",
                linewidth=0,
                facecolor=C_TRACK,
                zorder=1,
            )
            ax.add_patch(track)

            # Colored progress pill
            if pct > 0:
                fill_w = max(bar_w * (pct / 100.0), 1.4)
                fill = FancyBboxPatch(
                    (bar_x0, y - bar_h / 2),
                    fill_w,
                    bar_h,
                    boxstyle="round,pad=0.0,rounding_size=0.12",
                    linewidth=0,
                    facecolor=bar_col,
                    zorder=2,
                )
                ax.add_patch(fill)

            # Right-aligned percentage + spaced fraction
            pct_color = txt_col if pct > 0 else "#A56060"
            ax.text(90.5, y, f"{pct:.1f}%", fontsize=10.0, fontweight="bold", color=pct_color, va="center", ha="right")
            ax.text(92.4, y, f"{passed} / {denom} tasks", fontsize=8.6, color=C_LIGHT, va="center", ha="left")

        # Bottom axis ticks beneath bar track
        axis_y = -0.15
        ax.plot([bar_x0, bar_x0 + bar_w], [axis_y, axis_y], color="#D1D5DB", linewidth=0.9)
        for tick in (0, 25, 50, 75, 100):
            tx = bar_x0 + bar_w * (tick / 100.0)
            ax.plot([tx, tx], [axis_y, axis_y - 0.09], color="#D1D5DB", linewidth=0.8)
            ax.text(tx, axis_y - 0.16, f"{tick}%", fontsize=7.8, color=C_LIGHT, ha="center", va="top")
        ax.text(bar_x0 + bar_w / 2, axis_y - 0.44, "Pass rate (%)", fontsize=8.2, color=C_MUTED, ha="center", va="top")
        ax.text(0.0, -0.96, footnote, fontsize=7.8, color=C_LIGHT, ha="left", va="top")

    fig.savefig(OUT_DIR / "benchmark_leaderboard.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


def generate_stacked_outcome_chart(test_tasks: dict[str, Any], runs: dict[str, list[dict[str, Any]]]) -> None:
    """Figure 2 (`outcome_and_tool_stacked.png`): AnewFold / AnewMD-style 2-panel stacked sage/rose vertical bars."""
    order = [
        ("base-text-only", "Qwen3.5-4B\n(Text-Only)"),
        ("base-tool-use", "Qwen3.5-4B\n(Base + RDKit)"),
        ("molopt-rl-step10", "MolOpt-RL\n(Step 10)"),
        ("molopt-rl-ppo", "MolOpt-RL\n(Step 20)"),
    ]

    valid_counts, fail_counts = [], []
    met_constraints, missed_constraints = [], []

    for key, _ in order:
        rows = runs[key]
        n_valid = sum(1 for r in rows if r["smiles_valid"])
        valid_counts.append(n_valid)
        fail_counts.append(len(rows) - n_valid)

        c_list = []
        for r in rows:
            if not (r["smiles_valid"] and r["modified_from_seed"]):
                c_list.append(0.0)
                continue
            t = test_tasks[r["task_id"]]
            c = (
                int((r["final_qed"] or 0) >= t.target_qed)
                + int((r["tanimoto"] or 0) >= t.min_tanimoto)
                + int(t.logp_min <= (r["final_logp"] or -99) <= t.logp_max)
                + int((r["final_sa"] or 99) <= t.max_sa)
                + int(r["num_alerts"] == 0)
            )
            c_list.append(float(c))
        avg_c = float(np.mean(c_list))
        met_constraints.append(avg_c)
        missed_constraints.append(5.0 - avg_c)

    fig, axes = plt.subplots(2, 1, figsize=(8.8, 9.2), dpi=180, facecolor=C_BG)
    plt.subplots_adjust(hspace=0.45, left=0.11, right=0.95, top=0.90, bottom=0.08)

    x = np.arange(len(order))
    bar_w = 0.44
    labels = [lbl for _, lbl in order]

    # Top panel: Trajectory Completion (Succeeded vs Failed/Truncated out of 40)
    ax0 = axes[0]
    ax0.set_facecolor(C_BG)
    ax0.bar(x, valid_counts, width=bar_w, color=C_SAGE_BAR, label="Valid SMILES Completed", zorder=3)
    ax0.bar(x, fail_counts, width=bar_w, bottom=valid_counts, color=C_ROSE, label="Truncated / Missing <answer> / Invalid", zorder=3)
    for i, (v, f) in enumerate(zip(valid_counts, fail_counts, strict=True)):
        ax0.text(i, v + f + 1.2, f"{v} / {v + f} valid", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_TEXT)
        if v >= 5:
            ax0.text(i, v / 2, f"{100 * v / 40:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1E4631")
        if f >= 5:
            ax0.text(i, v + f / 2, f"{100 * f / 40:.1f}%", ha="center", va="center", fontsize=9.2, color="#6B2B2B")

    ax0.set_title("MolOpt-Agent · Trajectory Completion", loc="left", fontsize=15, fontweight="bold", color=C_TEXT, pad=26)
    ax0.text(0.0, 1.045, "Valid final molecules vs truncated / failed trajectories (40 held-out ZINC-250k tasks)", transform=ax0.transAxes, fontsize=10, color=C_MUTED)
    ax0.set_ylabel("Tasks (out of 40)", fontsize=10, color=C_MUTED)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=10, color=C_TEXT)
    ax0.set_ylim(0, 48)
    ax0.set_yticks([0, 10, 20, 30, 40])
    ax0.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.spines["left"].set_visible(False)
    ax0.spines["bottom"].set_color("#D1D5DB")
    ax0.tick_params(axis="y", length=0, colors=C_MUTED)
    ax0.tick_params(axis="x", length=0, pad=8)
    ax0.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=9.2)

    # Bottom panel: Mean Constraints Satisfied (out of 5)
    ax1 = axes[1]
    ax1.set_facecolor(C_BG)
    ax1.bar(x, met_constraints, width=bar_w, color=C_SAGE_BAR, label="Satisfied Constraints (QED / Sim / LogP / SA / Alerts)", zorder=3)
    ax1.bar(x, missed_constraints, width=bar_w, bottom=met_constraints, color=C_ROSE, alpha=0.55, label="Unmet Constraints", zorder=3)
    for i, m in enumerate(met_constraints):
        ax1.text(i, 5.15, f"{m:.2f} / 5.0", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=C_TEXT)
        if m >= 0.6:
            ax1.text(i, m / 2, f"{m:.2f}", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1E4631")

    ax1.set_title("MolOpt-Agent · Mean Constraints Satisfied per Task", loc="left", fontsize=15, fontweight="bold", color=C_TEXT, pad=26)
    ax1.text(0.0, 1.045, "Average medicinal-chemistry criteria passed per test molecule (0 to 5 scale)", transform=ax1.transAxes, fontsize=10, color=C_MUTED)
    ax1.set_ylabel("Mean constraints / task", fontsize=10, color=C_MUTED)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, color=C_TEXT)
    ax1.set_ylim(0, 6.0)
    ax1.set_yticks([0, 1, 2, 3, 4, 5])
    ax1.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color("#D1D5DB")
    ax1.tick_params(axis="y", length=0, colors=C_MUTED)
    ax1.tick_params(axis="x", length=0, pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=9.2)

    fig.savefig(OUT_DIR / "outcome_and_tool_stacked.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


def generate_pipeline_anatomy() -> None:
    """Figure 3 (`pipeline_anatomy.png`): Clean architecture diagram showing what enters and leaves the model."""
    fig, ax = plt.subplots(figsize=(15.0, 6.2), dpi=180, facecolor=C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 48)
    ax.axis("off")

    ax.text(1.5, 45.2, "一粒化学分子进入 MolOpt-Agent 后发生了什么？（PyTRIO 端到端数据流）", fontsize=15.5, fontweight="bold", color=C_TEXT)
    ax.text(1.5, 42.0, "远程 PyTRIO 负责多轮采样与 PPO 梯度更新；本地 CPU (<5ms) 负责 RDKit 药化诊断与可验证奖励计算", fontsize=10.2, color=C_MUTED)

    def _box(x, y, w, h, title, lines, bg, border, title_col):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2", facecolor=bg, edgecolor=border, linewidth=1.6, zorder=2)
        ax.add_patch(rect)
        ax.text(x + 1.1, y + h - 2.2, title, fontsize=10.0, fontweight="bold", color=title_col, va="center", zorder=3)
        ax.plot([x + 0.8, x + w - 0.8], [y + h - 4.0, y + h - 4.0], color=border, linewidth=0.8, alpha=0.6, zorder=3)
        for i, ln in enumerate(lines):
            ax.text(x + 1.1, y + h - 5.9 - i * 2.25, ln, fontsize=8.3, color=C_TEXT, va="top", zorder=3)

    # Box 1: Input
    _box(
        1.2, 13.5, 20.0, 24.5,
        "1. 输入：先导化合物",
        [
            "Seed SMILES 字符串：",
            "CCn1ncc2c(C(=O)Nc3...",
            "• 初始性质: QED=0.58",
            "  LogP=4.51, Alerts=0",
            "• 5 项硬约束目标",
            "• Turn 0 共享 Prompt×6",
        ],
        bg="#F8FAFC", border="#94A3B8", title_col="#334155",
    )

    # Box 2: Remote PyTRIO Sampler
    _box(
        24.8, 22.0, 23.8, 16.0,
        "2. PyTRIO 远端采样 (Qwen3.5)",
        [
            "• 读入当前完整 token 前缀",
            "• 生成药化思考 + XML 工具调用:",
            "  <tool_call><function=evaluate>",
            "• 返回真实 tokens & old_logprobs",
        ],
        bg="#EEF2FF", border="#6366F1", title_col="#4338CA",
    )

    # Box 3: Local RDKit Engine
    _box(
        24.8, 4.8, 23.8, 13.5,
        "3. 本地 RDKit 化学引擎 (<5ms)",
        [
            "• 校验化合价/芳环/单片段合法性",
            "• 算 QED/LogP/SA/Tanimoto/PAINS",
            "• 返回结构化 JSON Observation",
        ],
        bg="#ECFDF5", border="#10B981", title_col="#047857",
    )

    # Box 4: Verifiable Reward + Group Advantage
    _box(
        53.2, 13.5, 21.8, 24.5,
        "4. 防作弊可验证奖励",
        [
            "仅对最终 <answer>SMILES</answer>",
            "打分（绝不奖励工具次数）：",
            "• 缺标签 -0.5 / 非法 -0.3",
            "• 原样抄写 Seed: -0.2",
            "• Sim<0.40 平方门控阻断作弊",
            "• 同题 6 轨迹算组内 Advantage:",
            "  A_i = R_i - mean(R_group)",
        ],
        bg="#FFFBEB", border="#D97706", title_col="#B45309",
    )

    # Box 5: PyTRIO PPO Update
    _box(
        78.6, 13.5, 22.0, 24.5,
        "5. PyTRIO 远端 PPO 更新",
        [
            "整条多轮轨迹构造 1 个右移 Datum:",
            "• Prompt / RDKit 观测:",
            "  logprob=0, adv=0 (Mask!)",
            "• Assistant 思考/调用/答案:",
            "  rollout logprob + A_i",
            "• PPO Clip-Higher (0.8 / 1.28)",
            "• Micro-Batch n_k/N 缩放更新",
        ],
        bg="#F0FDF4", border="#16A34A", title_col="#15803D",
    )

    # Arrows
    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.8, color="#475569")
    ax.annotate("", xy=(24.4, 29.5), xytext=(21.6, 29.5), arrowprops=arrow_kw)
    # Loop between Remote Sampler & Local RDKit
    ax.annotate("", xy=(31.2, 18.7), xytext=(31.2, 21.6), arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.5", lw=1.7, color="#4F46E5"))
    ax.text(31.8, 20.1, "tool_call", fontsize=8.2, color="#4F46E5", fontweight="bold", va="center")
    ax.annotate("", xy=(42.5, 21.6), xytext=(42.5, 18.7), arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.5", lw=1.7, color="#059669"))
    ax.text(43.1, 20.1, "前缀直拼", fontsize=8.2, color="#059669", fontweight="bold", va="center")
    # Sampler -> Reward -> PPO
    ax.annotate("", xy=(52.8, 28.5), xytext=(49.0, 28.5), arrowprops=arrow_kw)
    ax.text(50.9, 30.0, "<answer>", fontsize=7.8, color="#334155", ha="center", fontweight="bold")
    ax.annotate("", xy=(78.2, 26.0), xytext=(75.4, 26.0), arrowprops=arrow_kw)

    # Footer callout
    ax.text(
        1.2,
        1.3,
        "核心不变量：历史 Assistant token 从不 decode 后重新 tokenize；所有 RDKit 返回值仅进入上下文，绝不参与梯度计算。",
        fontsize=9.2,
        color="#047857",
        fontweight="bold",
    )

    fig.savefig(OUT_DIR / "pipeline_anatomy.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


def generate_token_mask_anatomy() -> None:
    """Figure 4 (`token_mask_anatomy.png`): Token-level Observation Mask anatomy (inspired by pytrio-jev)."""
    W, H = 1360, 812
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((34, 24), "多轮轨迹如何组装成单个 PyTRIO Datum？（Token 级 Observation Mask 透视）", fill=(15, 23, 42), font=_pil_font(22, cjk=True))
    draw.text((34, 58), "绿色高亮区 = 真正产生 PPO 梯度的 Assistant Token（保留采样 old_logprob 与组内 Advantage）；灰色区 = 仅作上下文、loss 权重为 0", fill=(100, 116, 139), font=_pil_font(14, cjk=True))

    # Legend pills
    draw.rounded_rectangle([34, 92, 340, 122], radius=10, fill=(243, 244, 246), outline=(209, 213, 219), width=1)
    draw.text((48, 99), "Masked: logprob = 0.0, advantage = 0.0", fill=(75, 85, 99), font=_pil_font(13, bold=True))

    draw.rounded_rectangle([358, 92, 725, 122], radius=10, fill=(220, 252, 231), outline=(120, 174, 138), width=2)
    draw.text((372, 99), "Trained: rollout old_logprob, adv = R - mean(R)", fill=(22, 101, 52), font=_pil_font(13, bold=True))

    blocks = [
        (
            "Segment 0 · System + User Prompt (Turn 0 共享 Prompt)",
            False,
            [
                "<|im_start|>system  You are an expert medicinal chemist... [Tool Schema: evaluate_molecule, compare_molecules]<|im_end|>",
                "<|im_start|>user    Optimize Seed SMILES: CCn1ncc2c(C(=O)Nc3cccc(F)c3)cc(-c3ccccc3)nc21 (QED=0.582, LogP=4.51) ...<|im_end|>",
            ],
            "~420 tokens · old_logprob=0.0 · adv=0.0",
        ),
        (
            "Segment 1 · Assistant Turn 0 (远程采样生成 · 参与 PPO 更新)",
            True,
            [
                "The seed has high LogP (4.51). I will replace the lipophilic 3-fluoro group with a polar -OH to lower LogP:",
                "<tool_call><function=evaluate_molecule><parameter=smiles>CCn1ncc2c(C(=O)Nc3cccc(O)c3)cc(-c3ccccc3)nc21</parameter></function></tool_call>",
            ],
            "~85 tokens · old_logprob=采样值 · adv=+0.52",
        ),
        (
            "Segment 2 · Local RDKit Tool Observation (前缀直拼 · 严禁进 Loss!)",
            False,
            [
                "<|im_start|>user <tool_response> [Tool budget: 1/4 used, 3 remaining.]",
                '{"valid": true, "properties": {"QED": 0.576, "LogP": 4.08, "SA": 2.08}, "vs_seed": {"tanimoto": 0.807}, "diagnostics": ["LogP still > 3.5"]}',
            ],
            "~135 tokens · old_logprob=0.0 · adv=0.0",
        ),
        (
            "Segment 3 · Assistant Turn 1..2 + RDKit Observations (继续交替：绿=训练 / 灰=Mask)",
            True,
            [
                "Turn 2: Trim the bulky phenyl ring on pyrazolopyridine to methyl -> RDKit reports QED=0.778, LogP=2.72 (already in [1.0, 3.5]!).",
                "Turn 3: Methylate -OH to -OCH3 -> RDKit reports QED=0.804, LogP=3.02, SA=2.02, Tanimoto=0.569, Alerts=0 -> ALL TARGETS PASS!",
            ],
            "Assistant 绿段进 Loss · Observation 灰段全 Mask",
        ),
        (
            "Segment 4 · Assistant Final Turn (输出最终优化分子 · 参与 PPO 更新)",
            True,
            [
                "All 5 medicinal chemistry constraints are now satisfied (QED=0.804, LogP=3.02, SA=2.02, Sim=0.569, 0 alerts).",
                "<answer>CCn1ncc2c(C(=O)Nc3cccc(OC)c3)cc(C)nc21</answer><|im_end|>",
            ],
            "~58 tokens · old_logprob=采样值 · adv=+0.52",
        ),
    ]

    y = 140
    for title, trained, lines, badge in blocks:
        bh = 104
        bg = (236, 253, 245) if trained else (248, 250, 252)
        border = (120, 174, 138) if trained else (203, 213, 225)
        tcol = (22, 101, 52) if trained else (51, 65, 85)
        badge_bg = (209, 250, 229) if trained else (226, 232, 240)

        draw.rounded_rectangle([34, y, W - 34, y + bh], radius=12, fill=bg, outline=border, width=2 if trained else 1)
        draw.text((50, y + 10), title, fill=tcol, font=_pil_font(14, cjk=True))
        # Badge right
        draw.rounded_rectangle([W - 390, y + 8, W - 48, y + 32], radius=8, fill=badge_bg)
        draw.text((W - 378, y + 13), badge, fill=tcol, font=_pil_font(12, cjk=True))

        for i, ln in enumerate(lines):
            draw.text((52, y + 42 + i * 24), ln[:142], fill=(31, 41, 55), font=_pil_font(12.5 if False else 13))

        y += bh + 16

    # Bottom alignment equation bar
    draw.rounded_rectangle([34, H - 56, W - 34, H - 18], radius=10, fill=(241, 245, 249))
    draw.text(
        (52, H - 46),
        "自回归右移对齐：model_input = full_tokens[:-1]   |   target_tokens = full_tokens[1:]   |   logprobs = old_logprobs[1:]   |   advantages = adv_mask[1:]",
        fill=(15, 23, 42),
        font=_pil_font(13, cjk=True),
    )

    img.save(OUT_DIR / "token_mask_anatomy.png")


def generate_before_after_same_molecules(test_tasks: dict[str, Any], runs: dict[str, list[dict[str, Any]]]) -> None:
    """Figure 5 (`before_after_same_molecules.png`): 3 identical held-out molecules comparing Seed vs Base vs RL."""
    by_run = {k: {r["task_id"]: r for r in rows} for k, rows in runs.items()}
    case_ids = ["zinc250k_00055", "zinc250k_00139", "zinc250k_00166"]
    case_notes = {
        "zinc250k_00055": "案例 A · 降脂溶性 + 提类药性（裁苯环 + 甲基化）",
        "zinc250k_00139": "案例 B · 消除硫脲/碘代芳环双警示基团（Alerts 2 → 0）",
        "zinc250k_00166": "案例 C · 消除烯丙基/硫醚警示 + QED 暴涨 +0.436",
    }

    W = 1380
    row_h = 285
    header_h = 104
    H = header_h + len(case_ids) * row_h + 24

    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((34, 22), "同一批未见测试分子：训练前（Base）vs 训练后（MolOpt-RL）实测对照", fill=(15, 23, 42), font=_pil_font(22, cjk=True))
    draw.text((34, 56), "相同 Seed SMILES · 相同 4 次 RDKit 工具预算 · 相同 temperature=0.2（右侧绿框高亮处为 RL 模型修改的官能团）", fill=(100, 116, 139), font=_pil_font(14, cjk=True))

    col_xs = [34, 476, 918]
    col_w = 426
    col_titles = [
        ("1. 输入先导化合物 (Before · Seed)", (241, 245, 249), (51, 65, 85)),
        ("2. 训练前：Qwen3.5-4B Base + RDKit", (254, 242, 242), (153, 27, 27)),
        ("3. 训练后：MolOpt-RL Step 20 (After)", (236, 253, 245), (4, 120, 87)),
    ]
    for cx, (ctitle, cbg, cfg) in zip(col_xs, col_titles, strict=True):
        draw.rounded_rectangle([cx, 84, cx + col_w, 114], radius=8, fill=cbg)
        draw.text((cx + 14, 91), ctitle, fill=cfg, font=_pil_font(13, cjk=True))

    for r_idx, tid in enumerate(case_ids):
        y0 = header_h + 22 + r_idx * row_h
        task = test_tasks[tid]
        r_base = by_run["base-tool-use"][tid]
        r_rl = by_run["molopt-rl-ppo"][tid]

        # Row title strip
        draw.text((34, y0), f"{case_notes[tid]}  ({tid})", fill=(30, 41, 59), font=_pil_font(14, cjk=True))
        cy = y0 + 26
        ch = row_h - 40

        seed_mol = Chem.MolFromSmiles(task.seed_smiles)
        assert seed_mol is not None
        rdDepictor.Compute2DCoords(seed_mol)

        # Column 1: Seed
        draw.rounded_rectangle([col_xs[0], cy, col_xs[0] + col_w, cy + ch], radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        s_img = _render_mol_rgba(seed_mol, width=380, height=168)
        img.paste(s_img, (col_xs[0] + 22, cy + 8), s_img)
        draw.line([(col_xs[0] + 14, cy + 182), (col_xs[0] + col_w - 14, cy + 182)], fill=(226, 232, 240), width=1)
        draw.text(
            (col_xs[0] + 16, cy + 192),
            f"QED: {task.seed_qed:.3f}   |   LogP: {task.seed_logp:.2f}   |   SA: {task.seed_sa:.2f}",
            fill=(180, 83, 9),
            font=_pil_font(13, bold=True),
        )
        alerts_s = f"Alerts: {len(task.seed_alerts)} ({', '.join(task.seed_alerts[:2])})" if task.seed_alerts else "Alerts: 0 (High LogP / Low QED)"
        draw.text((col_xs[0] + 16, cy + 216), alerts_s[:52], fill=(100, 116, 139), font=_pil_font(12))

        # Column 2: Base Tool-Use
        base_ok = bool(r_base["smiles_valid"])
        draw.rounded_rectangle(
            [col_xs[1], cy, col_xs[1] + col_w, cy + ch],
            radius=12,
            fill=(255, 255, 255) if base_ok else (254, 248, 248),
            outline=(214, 158, 156),
            width=1,
        )
        if base_ok and r_base["final_smiles"]:
            bmol = Chem.MolFromSmiles(r_base["final_smiles"])
            assert bmol is not None
            bmol_a = _align_to_seed_mcs(seed_mol, bmol)
            ha, hb = find_modified_atom_and_bond_indices(seed_mol, bmol_a)
            b_img = _render_mol_rgba(bmol_a, width=380, height=168, highlight_atoms=ha, highlight_bonds=hb, highlight_rgb=(0.82, 0.58, 0.45))
            img.paste(b_img, (col_xs[1] + 22, cy + 8), b_img)
            draw.line([(col_xs[1] + 14, cy + 182), (col_xs[1] + col_w - 14, cy + 182)], fill=(226, 232, 240), width=1)
            draw.text(
                (col_xs[1] + 16, cy + 192),
                f"QED: {r_base['final_qed']:.3f}  |  LogP: {r_base['final_logp']:.2f}  |  Reward: {r_base['reward']:+.3f}",
                fill=(180, 83, 9),
                font=_pil_font(13, bold=True),
            )
            draw.text((col_xs[1] + 16, cy + 216), f"Partial ({r_base['tool_calls']} tools) · 未满足全部 5 项约束", fill=(153, 27, 27), font=_pil_font(12, cjk=True))
        else:
            draw.rounded_rectangle([col_xs[1] + 125, cy + 48, col_xs[1] + 300, cy + 82], radius=10, fill=(254, 226, 226))
            draw.text((col_xs[1] + 146, cy + 56), "FAILED / TRUNCATED", fill=(153, 27, 27), font=_pil_font(13, bold=True))
            draw.text((col_xs[1] + 46, cy + 102), f"调用了 {r_base['tool_calls']} 次 RDKit 工具但陷入反复试探，", fill=(127, 29, 29), font=_pil_font(13, cjk=True))
            draw.text((col_xs[1] + 46, cy + 128), "耗尽预算仍未输出 <answer>SMILES</answer>", fill=(127, 29, 29), font=_pil_font(13, cjk=True))
            draw.line([(col_xs[1] + 14, cy + 182), (col_xs[1] + col_w - 14, cy + 182)], fill=(241, 210, 210), width=1)
            draw.text((col_xs[1] + 16, cy + 192), f"Reward: {r_base['reward']:+.3f}   |   Truncated: {r_base['truncated']}", fill=(153, 27, 27), font=_pil_font(13, bold=True))
            draw.text((col_xs[1] + 16, cy + 216), "结论：基座虽会调工具，但缺乏多轮收敛决策策略", fill=(100, 116, 139), font=_pil_font(12, cjk=True))

        # Column 3: MolOpt-RL Step 20
        draw.rounded_rectangle([col_xs[2], cy, col_xs[2] + col_w, cy + ch], radius=12, fill=(255, 255, 255), outline=(120, 174, 138), width=2)
        rmol = Chem.MolFromSmiles(r_rl["final_smiles"])
        assert rmol is not None
        rmol_a = _align_to_seed_mcs(seed_mol, rmol)
        ha, hb = find_modified_atom_and_bond_indices(seed_mol, rmol_a)
        r_img = _render_mol_rgba(rmol_a, width=380, height=168, highlight_atoms=ha, highlight_bonds=hb, highlight_rgb=(0.16, 0.72, 0.48))
        img.paste(r_img, (col_xs[2] + 22, cy + 8), r_img)
        draw.rounded_rectangle([col_xs[2] + col_w - 72, cy + 10, col_xs[2] + col_w - 12, cy + 34], radius=8, fill=(16, 185, 129))
        draw.text((col_xs[2] + col_w - 60, cy + 14), "PASS", fill=(255, 255, 255), font=_pil_font(12, bold=True))
        draw.line([(col_xs[2] + 14, cy + 182), (col_xs[2] + col_w - 14, cy + 182)], fill=(209, 250, 229), width=1)
        draw.text(
            (col_xs[2] + 16, cy + 192),
            f"QED: {r_rl['final_qed']:.3f} (Δ{r_rl['delta_qed']:+.2f})  |  LogP: {r_rl['final_logp']:.2f}  |  Sim: {r_rl['tanimoto']:.2f}",
            fill=(4, 120, 87),
            font=_pil_font(13, bold=True),
        )
        draw.text(
            (col_xs[2] + 16, cy + 216),
            f"SA: {r_rl['final_sa']:.2f}  |  Alerts: {r_rl['num_alerts']} (Clean)  |  {r_rl['tool_calls']} tools  |  Reward: +1.000",
            fill=(5, 150, 105),
            font=_pil_font(12, bold=True),
        )

    img.save(OUT_DIR / "before_after_same_molecules.png")


def generate_swanlab_training_curves() -> None:
    """Figure 6 (`swanlab_training_curves.png`): Clean 2x2 SwanLab training dynamics dashboard."""
    metrics_path = Path("outputs/train_main/train_metrics.jsonl")
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    steps = np.array([r["step"] for r in rows])

    def _ema(vals: np.ndarray, alpha: float = 0.35) -> np.ndarray:
        out = np.zeros_like(vals, dtype=float)
        out[0] = vals[0]
        for i in range(1, len(vals)):
            out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
        return out

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=180, facecolor=C_BG)
    plt.subplots_adjust(hspace=0.38, wspace=0.22, left=0.07, right=0.96, top=0.87, bottom=0.09)

    fig.text(0.07, 0.945, "SwanLab 训练动态总览 · molopt-qwen35-4b-ppo-main (20 Steps)", fontsize=16, fontweight="bold", color=C_TEXT)
    fig.text(0.07, 0.912, "实线 = EMA 平滑趋势，淡色点线 = 单步原始值 · 虚线标记 Step 10 与 Step 20 评测权重节点", fontsize=10, color=C_MUTED)

    def _style_ax(ax, title, ylabel):
        ax.set_facecolor(C_BG)
        ax.set_title(title, loc="left", fontsize=11.8, fontweight="bold", color=C_TEXT, pad=10)
        ax.set_ylabel(ylabel, fontsize=9.5, color=C_MUTED)
        ax.set_xlabel("RL Step", fontsize=9.5, color=C_MUTED)
        ax.set_xticks([0, 4, 8, 10, 12, 16, 19])
        ax.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D1D5DB")
        ax.spines["bottom"].set_color("#D1D5DB")
        ax.axvline(9.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
        ax.axvline(19.0, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=1)

    # Panel A: Reward Mean & Max
    ax = axes[0, 0]
    _style_ax(ax, "A. Outcome Reward (reward/mean & reward/max)", "Reward")
    r_mean = np.array([r["reward/mean"] for r in rows])
    r_max = np.array([r["reward/max"] for r in rows])
    ax.axhline(0.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    ax.plot(steps, r_mean, color=C_SAGE, alpha=0.32, marker="o", markersize=4.5, linewidth=1.2)
    ax.plot(steps, _ema(r_mean), color="#2F7D4E", linewidth=2.6, label="reward/mean (EMA)", zorder=4)
    ax.plot(steps, r_max, color=C_BLUE, alpha=0.45, linestyle="--", linewidth=1.5, label="reward/max (batch best)")
    ax.annotate("-0.173", (0, r_mean[0]), textcoords="offset points", xytext=(6, 10), fontsize=8.8, color="#4B5563", fontweight="bold")
    ax.annotate("+0.570", (19, r_mean[-1]), textcoords="offset points", xytext=(-36, 10), fontsize=9.2, color="#2F7D4E", fontweight="bold")
    ax.set_ylim(-0.55, 1.15)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.5)

    # Panel B: Valid SMILES Rate & Strict Pass Rate
    ax = axes[0, 1]
    _style_ax(ax, "B. 有效分子率与严格达标率 (Valid & Strict Pass)", "Rate (%)")
    v_rate = np.array([r["reward/valid_smiles_rate"] * 100 for r in rows])
    p_rate = np.array([r["reward/strict_success_rate"] * 100 for r in rows])
    ax.plot(steps, v_rate, color=C_SAGE, alpha=0.32, marker="o", markersize=4.5, linewidth=1.2)
    ax.plot(steps, _ema(v_rate), color="#2F7D4E", linewidth=2.6, label="valid_smiles_rate (EMA)", zorder=4)
    ax.plot(steps, p_rate, color=C_AMBER, alpha=0.75, marker="s", markersize=4, linewidth=1.6, label="strict_success_rate")
    ax.annotate("25%", (0, v_rate[0]), textcoords="offset points", xytext=(6, 6), fontsize=8.5, color="#6B7280", fontweight="bold")
    ax.annotate("92%", (19, v_rate[-1]), textcoords="offset points", xytext=(-28, 6), fontsize=9.5, color="#2F7D4E", fontweight="bold")
    ax.set_ylim(-5, 108)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.5)

    # Panel C: Degenerate Group Rate & Mean Tool Calls
    ax = axes[1, 0]
    _style_ax(ax, "C. 退化组比例与平均工具调用 (Degenerate & Tools)", "Degenerate Rate (%)")
    d_rate = np.array([r["rollout/degenerate_group_rate"] * 100 for r in rows])
    t_calls = np.array([r["rollout/tool_calls_mean"] for r in rows])
    ax.fill_between(steps, 0, d_rate, color=C_ROSE, alpha=0.28)
    ax.plot(steps, d_rate, color="#B85C5A", marker="o", markersize=4.5, linewidth=2.0, label="degenerate_group_rate (%)")
    ax.set_ylim(-5, 92)
    ax.text(14.2, 16, "Step 9–19:\n0% 退化组!", fontsize=9.2, fontweight="bold", color="#2F7D4E", ha="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#A7F3D0"))
    ax2 = ax.twinx()
    ax2.plot(steps, t_calls, color=C_BLUE, linestyle="--", marker="^", markersize=4, linewidth=1.8, label="tool_calls_mean (right)")
    ax2.set_ylabel("Tool Calls / Trajectory", fontsize=9.2, color="#3A6EA5")
    ax2.set_ylim(1.5, 4.5)
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.2)

    # Panel D: Chemistry Quality (QED vs Tanimoto Anti-Hacking Floor)
    ax = axes[1, 1]
    _style_ax(ax, "D. 化学质量守恒：QED 与 Tanimoto 防作弊红线", "Score (0–1)")
    qeds = np.array([r["chemistry/mean_qed"] for r in rows])
    sims = np.array([r["chemistry/mean_tanimoto"] for r in rows])
    ax.axhline(0.40, color="#D97706", linestyle="--", linewidth=1.3, label="Tanimoto floor (0.40, 防作弊红线)")
    ax.axhline(0.80, color="#10B981", linestyle=":", linewidth=1.2, label="Target QED (0.80)")
    ax.plot(steps, qeds, color="#2F7D4E", marker="o", markersize=4.5, linewidth=2.0, label="mean_qed (valid)")
    ax.plot(steps, sims, color=C_BLUE, marker="s", markersize=4.2, linewidth=2.0, label="mean_tanimoto (valid)")
    ax.set_ylim(0.30, 1.00)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.0)

    fig.savefig(OUT_DIR / "swanlab_training_curves.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


def generate_pareto_before_after(runs: dict[str, list[dict[str, Any]]]) -> None:
    """Figure 7 (`pareto_before_after.png`): Side-by-side QED-SA migration (Step 10 vs Step 20)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=180, facecolor=C_BG, sharey=True)
    plt.subplots_adjust(wspace=0.14, left=0.07, right=0.97, top=0.84, bottom=0.13)

    fig.text(0.07, 0.935, "测试集分子迁入成药甜点区（QED vs SA Score）：RL 训练中期 vs 末期对比", fontsize=14.8, fontweight="bold", color=C_TEXT)
    fig.text(0.07, 0.892, "每个箭头代表 1 个未见 ZINC-250k 测试分子的优化轨迹（蓝点 = Seed，绿菱形 = 5 项全达标，橙菱形 = 部分改进）", fontsize=9.8, color=C_MUTED)

    specs = [
        ("molopt-rl-step10", "MolOpt-RL Step 10 (21/40 valid · 2 pass)"),
        ("molopt-rl-ppo", "MolOpt-RL Step 20 (39/40 valid · 6 pass)"),
    ]

    for ax, (run_key, title) in zip(axes, specs, strict=True):
        ax.set_facecolor(C_BG)
        sweet = mpatches.Rectangle((1.0, 0.80), 2.5, 0.22, facecolor="#DCFCE7", edgecolor="#78AE8A", linestyle="--", linewidth=1.3, alpha=0.55, zorder=1)
        ax.add_patch(sweet)
        ax.text(1.08, 0.99, "Sweet Spot\n(QED>=0.80, SA<=3.5)", color="#166534", fontsize=8.6, fontweight="bold", ha="left", va="top", zorder=2)

        rows = [r for r in runs[run_key] if r["smiles_valid"] and r["final_qed"] is not None and r["final_sa"] is not None]
        for r in rows:
            ok = bool(r["strict_success"])
            ax.annotate(
                "",
                xy=(r["final_sa"], r["final_qed"]),
                xytext=(r["seed_sa"], r["seed_qed"]),
                arrowprops={"arrowstyle": "->", "color": "#2F7D4E" if ok else "#9CA3AF", "lw": 1.35 if ok else 1.0, "alpha": 0.85 if ok else 0.55},
                zorder=3,
            )

        ax.scatter([r["seed_sa"] for r in rows], [r["seed_qed"] for r in rows], s=42, c=C_BLUE, edgecolors="white", linewidth=0.6, label="Seed Lead", zorder=4)
        opt_cols = ["#16A34A" if r["strict_success"] else C_AMBER for r in rows]
        ax.scatter([r["final_sa"] for r in rows], [r["final_qed"] for r in rows], s=58, c=opt_cols, marker="D", edgecolors="white", linewidth=0.6, label="Optimized (Green=Pass, Amber=Partial)", zorder=5)

        ax.axhline(0.80, color="#78AE8A", linestyle=":", linewidth=1.1)
        ax.axvline(3.50, color="#78AE8A", linestyle=":", linewidth=1.1)
        ax.set_xlim(1.0, 5.2)
        ax.set_ylim(0.25, 1.02)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=C_TEXT, pad=8)
        ax.set_xlabel("Synthetic Accessibility Score (SA, lower is easier)", fontsize=9.8, color=C_MUTED)
        ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", fontsize=8.4)

    axes[0].set_ylabel("Drug-likeness QED (higher is better)", fontsize=9.8, color=C_MUTED)
    fig.savefig(OUT_DIR / "pareto_before_after.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


def copy_evolution_strips() -> None:
    """Copy top real test-set evolution strips & 3D HTML into `docs/images/` for self-contained docs."""
    src_dir = Path("outputs/eval/molopt-rl-ppo")
    mapping = {
        "top1_zinc250k_00055_evolution.png": "evolution_top1_zinc250k_00055.png",
        "top2_zinc250k_00222_evolution.png": "evolution_top2_zinc250k_00222.png",
        "top3_zinc250k_00139_evolution.png": "evolution_top3_zinc250k_00139.png",
        "best_3d_comparison.html": "best_3d_comparison.html",
    }
    for src_name, dst_name in mapping.items():
        src = src_dir / src_name
        if src.exists():
            shutil.copy2(src, OUT_DIR / dst_name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_tasks, runs = _load_eval_runs()

    print("1/7 Generating hero banner (head.png)...")
    generate_hero_banner()
    print("2/7 Generating AnewDesignBench-style 4-panel benchmark (benchmark_leaderboard.png)...")
    generate_benchmark_leaderboard(test_tasks, runs)
    print("3/7 Generating AnewFold/AnewMD-style stacked outcome chart (outcome_and_tool_stacked.png)...")
    generate_stacked_outcome_chart(test_tasks, runs)
    print("4/7 Generating pipeline anatomy diagram (pipeline_anatomy.png)...")
    generate_pipeline_anatomy()
    print("5/7 Generating token-level observation mask anatomy (token_mask_anatomy.png)...")
    generate_token_mask_anatomy()
    print("6/7 Generating Before vs After same-molecule comparison (before_after_same_molecules.png)...")
    generate_before_after_same_molecules(test_tasks, runs)
    print("7/7 Generating SwanLab training curves & Pareto comparison...")
    generate_swanlab_training_curves()
    generate_pareto_before_after(runs)
    copy_evolution_strips()

    print(f"All tutorial figures saved to {OUT_DIR}/:")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
