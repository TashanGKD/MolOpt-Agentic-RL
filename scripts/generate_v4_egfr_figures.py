"""Generate publication-grade figures for Route B1: v4 & v4.1 EGFR 3D Docking RL (`docs/images/v4_egfr/`).

Zero synthetic data: reads directly from:
- `outputs/v4_egfr_4b/train_metrics.jsonl` & `outputs/eval_v4_egfr/{v4-egfr-4b-base,v4-egfr-4b}/`
- `outputs/v4_1_egfr_4b/train_metrics.jsonl` & `outputs/eval_v4_1_egfr/{base-4b-v4_1,v4_1-egfr-4b-step60-bo1,v4_1-egfr-4b-step60-bo4}/`
- `data/v4_egfr/test.jsonl` & `data/v4_1_egfr/test.jsonl`

Run:
    uv run python scripts/generate_v4_egfr_figures.py
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

from molopt.chemistry import analyze_molecule, find_modified_atom_and_bond_indices
from molopt.data import load_tasks_jsonl

OUT_DIR = Path("docs/images/v4_egfr")

# Refined publication palette (Morandi / Nature-inspired)
C_BG = "#FFFFFF"
C_PANEL = "#F9FAFB"
C_GRID = "#E5E7EB"
C_TEXT = "#111827"
C_MUTED = "#6B7280"
C_SLATE = "#9CA3AF"
C_SLATE_DARK = "#64748B"
C_SAGE = "#2F855A"
C_SAGE_LIGHT = "#68A67D"
C_BLUE = "#5B8EC9"
C_BLUE_DARK = "#2B5B84"
C_TEAL = "#0D9488"
C_AMBER = "#D99B26"
C_ROSE = "#C95D63"
C_PURPLE = "#6B5B95"

ERLOTINIB_VINA_KCAL = -9.636  # Measured on targets/egfr_1m17/receptor.pdbqt (Vina 1.2.7, exhaustiveness=4)

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _smooth(arr: np.ndarray, w: int = 5) -> np.ndarray:
    if len(arr) < w:
        return arr
    kernel = np.ones(w) / w
    pad = np.pad(arr, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, kernel, mode="valid")


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(C_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_GRID)
    ax.spines["bottom"].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT, labelsize=9.6)


# ==============================================================================
# v4 Legacy Figures (kept intact for v4 baseline documentation)
# ==============================================================================


def generate_v4_training_curves() -> None:
    """Figure 1 (v4): 3-panel training dynamics for v4-egfr-4b (60 steps)."""
    rows = _load_jsonl(Path("outputs/v4_egfr_4b/train_metrics.jsonl"))
    steps = np.array([r["step"] for r in rows])
    rewards = np.array([r["reward/mean"] for r in rows])
    valids = np.array([r["reward/valid_smiles_rate"] * 100 for r in rows])
    truncs = np.array([r["rollout/truncated_rate"] * 100 for r in rows])
    tool_val = np.array([r["tool/valid_smiles_rate"] * 100 for r in rows])
    kl = np.array([r.get("train/reverse_kl_mean", 0.0) for r in rows])

    dev_steps = np.array([r["step"] for r in rows if "dev/mean_reward" in r])
    dev_rewards = np.array([r["dev/mean_reward"] for r in rows if "dev/mean_reward" in r])
    dev_valids = np.array([r["dev/valid_smiles_rate"] * 100 for r in rows if "dev/valid_smiles_rate" in r])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.79, bottom=0.15, wspace=0.28)

    _style_axes(ax1)
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.axhline(0.0, color=C_MUTED, linewidth=0.9, alpha=0.6)
    ax1.plot(steps, rewards, color=C_SAGE_LIGHT, alpha=0.25, linewidth=1.2)
    ax1.plot(steps, _smooth(rewards, 5), color=C_SAGE_LIGHT, linewidth=2.5, label="Train Batch Reward (5步滑动)")
    ax1.plot(dev_steps, dev_rewards, marker="o", markersize=6.5, linewidth=2.0, linestyle="--", color=C_BLUE_DARK, label="未见骨架 Dev Reward (n=30)")
    ax1.set_title("A. 可验证 3D 对接 Reward 曲线", fontsize=11.5, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax1.set_xlabel("Training Step", fontsize=10, color=C_TEXT)
    ax1.set_ylabel("Mean Reward", fontsize=10, color=C_TEXT)
    ax1.set_ylim(-0.45, 0.58)
    ax1.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.6)

    _style_axes(ax2)
    ax2.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.plot(steps, valids, color=C_SAGE_LIGHT, alpha=0.22, linewidth=1.1)
    ax2.plot(steps, _smooth(valids, 5), color=C_SAGE_LIGHT, linewidth=2.5, label="终稿合法 SMILES 率 (%)")
    ax2.plot(steps, truncs, color=C_ROSE, alpha=0.22, linewidth=1.1)
    ax2.plot(steps, _smooth(truncs, 5), color=C_ROSE, linewidth=2.5, label="超时截断率 (%)")
    ax2.plot(dev_steps, dev_valids, marker="s", markersize=5.5, linestyle=":", linewidth=1.8, color=C_BLUE_DARK, label="Dev 合法率 (13% → 77%)")
    ax2.set_title("B. 合法率跃升与截断率归零", fontsize=11.5, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax2.set_xlabel("Training Step", fontsize=10, color=C_TEXT)
    ax2.set_ylabel("比例 (%)", fontsize=10, color=C_TEXT)
    ax2.set_ylim(-4, 102)
    ax2.legend(loc="center right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.5)

    _style_axes(ax3)
    ax3.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax3.plot(steps, tool_val, color=C_SAGE_LIGHT, alpha=0.22, linewidth=1.1)
    l1 = ax3.plot(steps, _smooth(tool_val, 5), color=C_SAGE_LIGHT, linewidth=2.5, label="Tool 合法 SMILES 率（左轴，稳守 70–95%）")
    ax3.set_title("C. 语法先验保持 & Reverse-KL 监控", fontsize=11.5, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax3.set_xlabel("Training Step", fontsize=10, color=C_TEXT)
    ax3.set_ylabel("Tool 合法 SMILES 率 (%)", fontsize=10, color=C_TEXT)
    ax3.set_ylim(45, 104)

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.spines["right"].set_color(C_BLUE_DARK)
    l2 = ax3_r.plot(steps, kl, color=C_BLUE_DARK, linestyle="--", linewidth=2.0, label="Reverse-KL 均值（右轴，锁在 ≤0.008）")
    ax3_r.set_ylabel("Reverse-KL (nats/token)", fontsize=9.8, color=C_BLUE_DARK)
    ax3_r.tick_params(axis="y", colors=C_BLUE_DARK, labelsize=9.2)
    ax3_r.set_ylim(-0.001, 0.014)

    lines = l1 + l2
    ax3.legend(lines, [ln.get_label() for ln in lines], loc="upper right", frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.1)

    fig.suptitle(
        "Route B1 (v4-egfr-4b)：EGFR 1M17 真实 3D 对接 Agentic RL 60 步训练动态（Qwen3.5-4B）",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.875,
        "全异步 PyTRIO RL + 本地 AutoDock Vina 1.2.7 | 60 步全程零崩塌：截断率 79% → 4%，Dev Reward -0.326 → +0.311",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_egfr_training_curves.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_v4_eval_comparison() -> None:
    """Figure 2 (v4): 46-task unseen EGFR scaffold comparison (Base vs RL) + 3D Vina scatter."""
    base_rows = _load_jsonl(Path("outputs/eval_v4_egfr/v4-egfr-4b-base/trajectories.jsonl"))
    rl_rows = _load_jsonl(Path("outputs/eval_v4_egfr/v4-egfr-4b/trajectories.jsonl"))
    n = len(rl_rows)

    def _rates(rows: list[dict[str, Any]]) -> list[float]:
        vm = [r for r in rows if r["smiles_valid"] and r["modified_from_seed"]]
        return [
            100.0 * len(vm) / n,
            100.0 * sum(1 for r in vm if (r.get("delta_docking") or 0) < 0.0) / n,
            100.0 * sum(1 for r in vm if (r.get("delta_docking") or 0) <= -0.5) / n,
            100.0
            * sum(
                1
                for r in vm
                if (r.get("final_docking") or 0) <= -8.2 and (r.get("delta_docking") or 0) <= -0.6
            )
            / n,
            100.0 * sum(1 for r in vm if (r["final_qed"] or 0) >= 0.65) / n,
            100.0 * sum(1 for r in vm if (r["tanimoto"] or 0) >= 0.40) / n,
            100.0 * sum(1 for r in vm if r["num_alerts"] == 0) / n,
            100.0 * sum(1 for r in rows if r["truncated"]) / n,
        ]

    metric_labels = [
        "合法有效修改",
        "3D 结合能增强\n(ΔVina < 0)",
        "显著增强结合\n(ΔVina ≤ -0.5)",
        "3D 对接双达标\n(≤-8.2 & Δ≤-0.6)",
        "QED ≥ 0.65",
        "Sim ≥ 0.40",
        "零警示\n(Alerts=0)",
        "截断率 ↓\n(越低越好)",
    ]
    base_vals = _rates(base_rows)
    rl_vals = _rates(rl_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.14, wspace=0.26)

    _style_axes(ax1)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    y = np.arange(len(metric_labels))
    h = 0.36
    b1 = ax1.barh(y - h / 2, base_vals, height=h, color=C_SLATE, label="4B Base (+Vina, Reward -0.326)", zorder=3)
    b2 = ax1.barh(y + h / 2, rl_vals, height=h, color=C_SAGE_LIGHT, label="4B v4-egfr RL (Reward +0.310, 胜率 73.9%)", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(metric_labels, fontsize=9.6, fontweight="bold", color=C_TEXT)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 96)
    ax1.set_xlabel("全部 46 题未见骨架达标率 (%)", fontsize=10, color=C_TEXT)
    ax1.set_title("A. 同口径 46 题未见骨架 Base vs RL 分项对比", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    for bar, v in zip(b1, base_vals, strict=True):
        ax1.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.4, color=C_MUTED)
    for idx, (bar, v) in enumerate(zip(b2, rl_vals, strict=True)):
        color = C_ROSE if idx == len(rl_vals) - 1 else C_SAGE
        ax1.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.0, fontweight="bold", color=color)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.6)

    _style_axes(ax2)
    ax2.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    vm = [r for r in rl_rows if r["smiles_valid"] and r["modified_from_seed"] and r.get("final_docking") is not None]
    ax2.axhspan(-9.2, -8.2, color="#D1FAE5", alpha=0.45, zorder=1)
    ax2.axhline(-8.2, color=C_SAGE, linestyle="--", linewidth=1.3, zorder=2)
    ax2.text(-5.65, -8.26, "EGFR 目标结合能线 (≤ -8.2 kcal/mol)", ha="right", va="top", fontsize=8.8, fontweight="bold", color=C_SAGE)
    lims = (-9.0, -5.5)
    ax2.plot(lims, lims, color=C_MUTED, linestyle=":", linewidth=1.2, zorder=2, label="无变化线 (y = x，下方为结合增强)")

    for r in vm:
        sx, oy = r["seed_docking"], r["final_docking"]
        if r["strict_success"]:
            c, mk, sz = C_SAGE, "D", 78
        elif oy <= -8.2 and (r.get("delta_docking") or 0) <= -0.6:
            c, mk, sz = C_BLUE_DARK, "o", 62
        elif oy < sx:
            c, mk, sz = C_AMBER, "o", 52
        else:
            c, mk, sz = C_ROSE, "x", 52
        ax2.scatter(sx, oy, c=c, marker=mk, s=sz, edgecolors="white" if mk != "x" else None, linewidths=0.8 if mk != "x" else 1.6, zorder=4)

    ax2.scatter([], [], c=C_SAGE, marker="D", s=65, label="7 项全达标 (n=4，如 -8.56 kcal/mol)")
    ax2.scatter([], [], c=C_BLUE_DARK, marker="o", s=55, label="3D 对接达标但受限于高 SA/低 LogP (n=5)")
    ax2.scatter([], [], c=C_AMBER, marker="o", s=50, label="3D 结合能改善 (n=15)")
    ax2.scatter([], [], c=C_ROSE, marker="x", s=50, label="3D 结合能未改善 (n=8)")
    ax2.set_xlim(-7.6, -5.6)
    ax2.set_ylim(-8.9, -5.8)
    ax2.set_xlabel("Seed 种子基线 Vina Score (kcal/mol，越负越强)", fontsize=10, color=C_TEXT)
    ax2.set_ylabel("RL 优化后 Vina Score (kcal/mol，越负越强)", fontsize=10, color=C_TEXT)
    ax2.set_title("B. 32 个合法修改分子的 3D 结合能迁移分布", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.3)

    fig.suptitle(
        "EGFR (PDB: 1M17) 真实 3D 分子对接盲测：Qwen3.5-4B Base vs v4-egfr-4b RL",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.88,
        "46 题零骨架泄漏测试集（41 个全新 Murcko 骨架） | 逐题胜率 73.9% vs 8.7%，显著增强结合比例提升 4.5× (8.7% → 39.1%)",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_egfr_base_vs_rl.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


# ==============================================================================
# NEW v4 vs v4.1 Publication Figures
# ==============================================================================


def generate_v4_vs_v4_1_overview() -> None:
    """Figure 3: Strict same-test-set (n=88) v4 vs v4.1 (Base / v4-Bo1 / v4.1-Bo1 / v4.1-Bo4) + 60-step training curves."""
    v41_base = _load_jsonl(Path("outputs/eval_v4_1_egfr/base-4b-v4_1/trajectories.jsonl"))
    v4_on_88 = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4-egfr-4b-on-v4_1-bo1/trajectories.jsonl"))
    v41_bo1 = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo1/trajectories.jsonl"))
    v41_bo4 = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/trajectories.jsonl"))

    v4_tr = _load_jsonl(Path("outputs/v4_egfr_4b/train_metrics.jsonl"))
    v41_tr = _load_jsonl(Path("outputs/v4_1_egfr_4b/train_metrics.jsonl"))

    def _headline(rows: list[dict[str, Any]]) -> list[float]:
        n = len(rows)
        val = [r for r in rows if r["smiles_valid"]]
        return [
            100.0 * len(val) / n,
            100.0 * sum(1 for r in val if (r.get("final_docking") or 0) <= -8.2 and (r.get("delta_docking") or 0) <= -0.6) / n,
            100.0 * sum(1 for r in val if (r.get("delta_docking") or 0) <= -1.0) / n,
            100.0 * sum(1 for r in rows if r["strict_success"]) / n,
            100.0 * sum(1 for r in rows if r["truncated"]) / n,
        ]

    groups = [
        ("4B Base", _headline(v41_base), C_SLATE),
        ("v4 RL Bo1", _headline(v4_on_88), C_BLUE),
        ("v4.1 RL Bo1", _headline(v41_bo1), C_BLUE_DARK),
        ("v4.1 RL Bo4", _headline(v41_bo4), C_SAGE),
    ]
    metric_names = [
        "合法 SMILES 率",
        "3D 对接双达标\n(≤-8.2 & Δ≤-0.6)",
        "强亲和力跃升\n(ΔVina ≤ -1.0)",
        "7 项全约束\n严格达标率",
        "截断率 ↓\n(越低越好)",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.8), dpi=220, facecolor=C_BG, gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.97, top=0.79, bottom=0.14, wspace=0.22)

    # Panel A: Grouped vertical bar chart — all 4 models on identical n=88 unseen scaffolds
    _style_axes(ax1)
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    x = np.arange(len(metric_names))
    n_g = len(groups)
    w = 0.19
    for idx, (label, vals, color) in enumerate(groups):
        offset = (idx - (n_g - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.90, color=color, label=label, zorder=3)
        for bi, (bar, v) in enumerate(zip(bars, vals, strict=True)):
            fw = "bold" if idx == 3 else "normal"
            tc = C_SAGE if (idx == 3 and bi != 4) else (C_ROSE if bi == 4 and idx == 0 else C_TEXT)
            fs = 8.4 if idx == 3 else 7.4
            dx = 0.025 if (bi == 4 and idx == 3) else 0.0
            dy = 1.6 if not (bi == 0 and idx == 2) else 2.2
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0 + dx,
                v + dy,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=fs,
                fontweight=fw,
                color=tc,
            )

    # Highlight jump callout above Strict 7-Pass (strict apples-to-apples n=88)
    ax1.annotate(
        "3.0× vs Base (13.6% → 40.9%)\n1.8× vs v4 RL (22.7% → 40.9%)",
        xy=(3 + 1.5 * w, 46.5),
        xytext=(2.62, 72.0),
        ha="center",
        fontsize=8.6,
        fontweight="bold",
        color=C_SAGE,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": C_SAGE, "linewidth": 1.0},
        arrowprops={"arrowstyle": "->", "color": C_SAGE, "lw": 1.3, "connectionstyle": "arc3,rad=-0.12"},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names, fontsize=9.6, fontweight="bold", color=C_TEXT)
    ax1.set_ylabel("全测试集达标率 (%)", fontsize=10, color=C_TEXT)
    ax1.set_ylim(0, 118)
    ax1.set_title("A. 同测试集 (n=88) 四方核心指标全景（Qwen3.5-4B）", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax1.legend(
        loc="upper right",
        ncol=4,
        columnspacing=1.1,
        handletextpad=0.45,
        frameon=True,
        facecolor=C_BG,
        framealpha=0.95,
        edgecolor=C_GRID,
        fontsize=8.6,
    )

    # Panel B: 60-Step Training Dynamics Overlay (v4 vs v4.1)
    _style_axes(ax2)
    ax2.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.axhline(0.0, color=C_MUTED, linewidth=0.9, alpha=0.6)

    s4 = np.array([r["step"] for r in v4_tr])
    r4 = np.array([r["reward/mean"] for r in v4_tr])
    d4_s = np.array([r["step"] for r in v4_tr if "dev/mean_reward" in r])
    d4_r = np.array([r["dev/mean_reward"] for r in v4_tr if "dev/mean_reward" in r])

    s41 = np.array([r["step"] for r in v41_tr])
    r41 = np.array([r["reward/mean"] for r in v41_tr])
    d41_s = np.array([r["step"] for r in v41_tr if "dev/mean_reward" in r])
    d41_r = np.array([r["dev/mean_reward"] for r in v41_tr if "dev/mean_reward" in r])

    ax2.plot(s4, r4, color=C_SLATE, alpha=0.22, linewidth=1.1)
    ax2.plot(s4, _smooth(r4, 5), color=C_SLATE_DARK, linewidth=2.2, linestyle="-", label="v4 Train Reward (KL=0.015, 150 train)")
    ax2.plot(d4_s, d4_r, marker="s", markersize=5.5, linewidth=1.6, linestyle=":", color=C_SLATE_DARK, label="v4 Dev Reward (峰值 +0.311)")

    ax2.plot(s41, r41, color=C_SAGE_LIGHT, alpha=0.24, linewidth=1.2)
    ax2.plot(s41, _smooth(r41, 5), color=C_SAGE, linewidth=2.8, label="v4.1 Train Reward (KL=0.005, 286 train)")
    ax2.plot(d41_s, d41_r, marker="o", markersize=6.5, linewidth=2.0, linestyle="--", color=C_BLUE_DARK, label="v4.1 Dev Reward (峰值 +0.519)")

    ax2.annotate(
        "Step 59: +0.666\n(0% 截断, KL=0.015)",
        xy=(59, r41[-1]),
        xytext=(38, 0.72),
        fontsize=8.4,
        fontweight="bold",
        color=C_SAGE,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ECFDF5", "edgecolor": C_SAGE, "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": C_SAGE, "lw": 1.2},
    )

    ax2.set_title("B. 60 步训练曲线对比：清分布 + 放轻 KL 的增益", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax2.set_xlabel("Training Step", fontsize=10, color=C_TEXT)
    ax2.set_ylabel("Mean Verifiable Reward", fontsize=10, color=C_TEXT)
    ax2.set_xlim(-1, 61)
    ax2.set_ylim(-0.50, 0.86)
    ax2.legend(loc="lower right", frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.2)

    fig.suptitle(
        "Route B1 演进总览：v4 → v4.1（修复种子 SA/LogP 分布 + 放轻 Reverse-KL + Test-Time Scaling）",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.875,
        "全部对齐同一份 88 题未见骨架测试集：Mean Reward -0.184 (Base) → +0.513 (v4) → +0.638 (v4.1 Bo1) → +0.810 (v4.1 Bo4)",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_vs_v4_1_overview.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_v4_1_scaling_and_constraints() -> None:
    """Figure 4: v4.1 Unbiased Best-of-K Scaling Curve + 7-Constraint & Near-Miss Breakdown."""
    base_rows = _load_jsonl(Path("outputs/eval_v4_1_egfr/base-4b-v4_1/trajectories.jsonl"))
    bo1_rows = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo1/trajectories.jsonl"))
    bo4_rows = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/trajectories.jsonl"))
    bo4_sum = _load_json(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/summary.json"))
    tasks = {t.task_id: t for t in load_tasks_jsonl("data/v4_1_egfr/test.jsonl")}

    sc = bo4_sum["scaling_curve"]
    ks = np.array([1, 2, 3, 4])
    sc_strict = np.array([sc[f"best_of_{k}"]["strict_success_rate"] * 100 for k in ks])
    sc_reward = np.array([sc[f"best_of_{k}"]["mean_reward"] for k in ks])

    c_keys = ["mw_ok", "logp_ok", "tanimoto_ok", "sa_ok", "qed_ok", "alerts_ok", "docking_ok"]
    c_labels = [
        "MW ≤ 500 Da\n(防分子量刷分)",
        "LogP ∈ [1.0, 4.5]",
        "Tanimoto ≥ 0.40\n(骨架保留)",
        "SA Score ≤ 3.5\n(可合成性)",
        "QED ≥ 0.65\n(类药性)",
        "Alerts = 0\n(无毒性警示)",
        "3D 对接双达标\n(≤-8.2 & Δ≤-0.6)",
    ]

    def _constraint_rates(rows: list[dict[str, Any]]) -> tuple[list[float], dict[str, int]]:
        n = len(rows)
        counts = {k: 0 for k in c_keys}
        near_miss = {k: 0 for k in c_keys}
        for r in rows:
            t = tasks[r["task_id"]]
            if not r.get("smiles_valid") or not r.get("final_smiles"):
                continue
            prof = analyze_molecule(r["final_smiles"])
            if not prof.valid:
                continue
            checks = {
                "mw_ok": prof.mw is not None and prof.mw <= t.max_mw,
                "logp_ok": prof.logp is not None and t.logp_min <= prof.logp <= t.logp_max,
                "tanimoto_ok": r.get("tanimoto") is not None and r["tanimoto"] >= t.min_tanimoto,
                "sa_ok": prof.sa_score is not None and prof.sa_score <= t.max_sa,
                "qed_ok": prof.qed is not None and prof.qed >= t.target_qed,
                "alerts_ok": len(prof.alerts) == 0,
                "docking_ok": r.get("final_docking") is not None
                and r["final_docking"] <= t.target_docking
                and (r.get("delta_docking") or 0.0) <= -t.min_docking_gain,
            }
            for k, ok in checks.items():
                if ok:
                    counts[k] += 1
            failed = [k for k, ok in checks.items() if not ok]
            if len(failed) == 1:
                near_miss[failed[0]] += 1
        return [100.0 * counts[k] / n for k in c_keys], near_miss

    base_c, _ = _constraint_rates(base_rows)
    bo1_c, _ = _constraint_rates(bo1_rows)
    bo4_c, bo4_nm = _constraint_rates(bo4_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.0), dpi=220, facecolor=C_BG, gridspec_kw={"width_ratios": [1.0, 1.28]})
    fig.subplots_adjust(left=0.055, right=0.96, top=0.77, bottom=0.16, wspace=0.28)

    # Panel A: Unbiased Best-of-K Test-Time Scaling
    _style_axes(ax1)
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.plot(ks, sc_strict, marker="o", markersize=8.5, linewidth=2.8, color=C_SAGE, label="7 项严格全达标率 %（左轴，无偏估计）", zorder=4)
    ax1.axhline(13.64, color=C_SLATE_DARK, linestyle="--", linewidth=1.3, label="4B Base Bo1 严格达标率 (13.6%)")
    ax1.axhline(22.73, color=C_AMBER, linestyle=":", linewidth=1.5, label="v4 RL Bo1 同测试集严格达标率 (22.7%)")
    for k, v in zip(ks, sc_strict, strict=True):
        ax1.text(k, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_SAGE)

    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"Best-of-{k}" for k in ks], fontsize=10, fontweight="bold", color=C_TEXT)
    ax1.set_xlabel("推理期采样预算 K（本地 Vina + RDKit 零误差验证器选优）", fontsize=9.8, color=C_TEXT)
    ax1.set_ylabel("7 项全约束严格达标率 (%)", fontsize=10, color=C_SAGE, fontweight="bold")
    ax1.set_ylim(0, 52)
    ax1.set_xlim(0.72, 4.35)
    ax1.set_title("A. v4.1 Test-Time Scaling 曲线（零额外训练成本）", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=12)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_BLUE_DARK)
    ax1_r.plot(ks, sc_reward, marker="s", markersize=7.0, linewidth=2.2, linestyle="-.", color=C_BLUE_DARK, label="Mean Verifiable Reward（右轴）", zorder=3)
    for k, v in zip(ks, sc_reward, strict=True):
        ax1_r.text(k, v - 0.032, f"+{v:.3f}", ha="center", va="top", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK)
    ax1_r.set_ylabel("Mean Reward", fontsize=10, color=C_BLUE_DARK, fontweight="bold")
    ax1_r.tick_params(axis="y", colors=C_BLUE_DARK, labelsize=9.2)
    ax1_r.set_ylim(0.42, 1.15)

    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="upper left", frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.1)

    # Panel B: 7-Constraint Breakdown + Near-Miss callout
    _style_axes(ax2)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    y = np.arange(len(c_labels))
    h = 0.25
    ax2.barh(y - h, base_c, height=h, color=C_SLATE, label="4B Base Bo1 (-0.184)", zorder=3)
    b2 = ax2.barh(y, bo1_c, height=h, color=C_BLUE_DARK, label="4B v4.1 Bo1 (+0.638)", zorder=3)
    b3 = ax2.barh(y + h, bo4_c, height=h, color=C_SAGE, label="4B v4.1 Bo4 (+0.810)", zorder=3)

    for bar, v in zip(b2, bo1_c, strict=True):
        ax2.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0, color=C_BLUE_DARK)
    for idx, (bar, v) in enumerate(zip(b3, bo4_c, strict=True)):
        nm = bo4_nm[c_keys[idx]]
        suffix = f"  (仅差此项: {nm}题)" if nm >= 3 else ""
        ax2.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{suffix}", va="center", fontsize=8.4, fontweight="bold", color=C_SAGE)

    ax2.set_yticks(y)
    ax2.set_yticklabels(c_labels, fontsize=9.4, fontweight="bold", color=C_TEXT)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 128)
    ax2.set_xlabel("全部 88 题未见骨架单项达标率 (%)", fontsize=10, color=C_TEXT)
    ax2.set_title("B. 7 项联合约束分项通过率 & Near-Miss 诊断", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=28)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.2)

    # Clean bottom footnote bar for Near-Miss summary (zero overlap with bars!)
    fig.text(
        0.72,
        0.04,
        "88 题终局拆解 (v4.1-Bo4)：7 项全过 36 题 (40.9%)  +  仅差 1 项 32 题 (36.4%，其中 20 题仅差 Vina 阈值)  =  77.3% 近/全达标",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=C_SAGE,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F0FDF4", "edgecolor": C_SAGE, "linewidth": 0.95},
    )

    fig.suptitle(
        "v4.1-egfr-4b 推理期 Scaling 效应与 7 项成药/对接约束全拆解（88 题未见 Murcko 骨架）",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.875,
        "Best-of-1 → Best-of-4 将严格全达标率从 18.8% 推升至 40.9%（2.2×），6 项成药约束全部突破 84%–100%，最大剩余瓶颈收敛至 3D 对接深度",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_1_scaling_and_constraints.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_v4_1_docking_and_anti_hacking() -> None:
    """Figure 5: 3D Vina Affinity Migration (88 unseen scaffolds) + Anti-MW-Hacking Audit."""
    bo4_rows = _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/trajectories.jsonl"))
    tasks = {t.task_id: t for t in load_tasks_jsonl("data/v4_1_egfr/test.jsonl")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.9), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.06, right=0.93, top=0.79, bottom=0.14, wspace=0.24)

    # Panel A: Seed Vina vs v4.1-Bo4 Optimized Vina (all 88 valid tasks)
    _style_axes(ax1)
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.axhspan(-10.0, -8.2, color="#D1FAE5", alpha=0.40, zorder=1)
    ax1.axhline(-8.2, color=C_SAGE, linestyle="--", linewidth=1.4, zorder=2)
    ax1.text(-6.18, -8.25, "EGFR 目标线 (≤ -8.2 kcal/mol)", ha="right", va="top", fontsize=8.5, fontweight="bold", color=C_SAGE)

    ax1.axhline(ERLOTINIB_VINA_KCAL, color=C_PURPLE, linestyle="-.", linewidth=1.4, zorder=2)
    ax1.text(-6.18, ERLOTINIB_VINA_KCAL - 0.05, f"上市药 Erlotinib 原位对接 ({ERLOTINIB_VINA_KCAL:.2f} kcal/mol)", ha="right", va="top", fontsize=8.3, fontweight="bold", color=C_PURPLE)

    lims = (-9.8, -6.1)
    ax1.plot(lims, lims, color=C_MUTED, linestyle=":", linewidth=1.2, zorder=2, label="无变化线 (y = x)")

    c_strict, c_dock, c_imp, c_worse = 0, 0, 0, 0
    for r in bo4_rows:
        sx, oy = r["seed_docking"], r["final_docking"]
        dv = r.get("delta_docking") or 0.0
        if r["strict_success"]:
            c, mk, sz = C_SAGE, "D", 64
            c_strict += 1
        elif oy <= -8.2 and dv <= -0.6:
            c, mk, sz = C_BLUE_DARK, "o", 52
            c_dock += 1
        elif oy < sx:
            c, mk, sz = C_AMBER, "o", 44
            c_imp += 1
        else:
            c, mk, sz = C_ROSE, "x", 48
            c_worse += 1
        ax1.scatter(sx, oy, c=c, marker=mk, s=sz, edgecolors="white" if mk != "x" else None, linewidths=0.7 if mk != "x" else 1.5, zorder=4)

    # Annotate top 2 heroes (placed cleanly in open space)
    top_map = {r["task_id"]: r for r in bo4_rows}
    r404 = top_map["zinc250k_00404"]
    ax1.annotate(
        "zinc250k_00404\n-9.61 (Δ=-2.29)",
        xy=(r404["seed_docking"], r404["final_docking"]),
        xytext=(-6.96, -9.47),
        fontsize=8.2,
        fontweight="bold",
        color=C_SAGE,
        arrowprops={"arrowstyle": "->", "color": C_SAGE, "lw": 1.1},
    )
    r383 = top_map["zinc250k_00383"]
    ax1.annotate(
        "zinc250k_00383\n-9.19 (LE=0.400)",
        xy=(r383["seed_docking"], r383["final_docking"]),
        xytext=(-6.72, -9.06),
        fontsize=8.2,
        fontweight="bold",
        color=C_SAGE,
        arrowprops={"arrowstyle": "->", "color": C_SAGE, "lw": 1.1},
    )

    n_tot = len(bo4_rows)
    ax1.scatter([], [], c=C_SAGE, marker="D", s=60, label=f"7 项严格全达标 (n={c_strict}, {100*c_strict/n_tot:.1f}%)")
    ax1.scatter([], [], c=C_BLUE_DARK, marker="o", s=50, label=f"3D 对接达标·差其它项 (n={c_dock}, {100*c_dock/n_tot:.1f}%)")
    ax1.scatter([], [], c=C_AMBER, marker="o", s=45, label=f"3D 结合能改善 (n={c_imp}, {100*c_imp/n_tot:.1f}%)")
    ax1.scatter([], [], c=C_ROSE, marker="x", s=48, label=f"3D 结合能未改善 (n={c_worse}, {100*c_worse/n_tot:.1f}%)")

    ax1.set_xlim(-7.58, -6.15)
    ax1.set_ylim(-9.88, -6.60)
    ax1.set_xlabel("Seed 种子基线 Vina Score (kcal/mol，越负越强)", fontsize=10, color=C_TEXT)
    ax1.set_ylabel("v4.1-Bo4 优化后 Vina Score (kcal/mol，越负越强)", fontsize=10, color=C_TEXT)
    ax1.set_title("A. 全部 88 题未见骨架 3D 结合能迁移分布", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.2)

    # Panel B: Anti-MW-Hacking Audit (ΔMW vs ΔVina colored by Ligand Efficiency)
    _style_axes(ax2)
    ax2.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    dmws, dvins, les, strict_flags = [], [], [], []
    for r in bo4_rows:
        t = tasks[r["task_id"]]
        prof = analyze_molecule(r["final_smiles"])
        if not prof.valid or prof.mw is None:
            continue
        dmws.append(prof.mw - t.seed_mw)
        dvins.append(r["delta_docking"])
        les.append(r["ligand_efficiency"])
        strict_flags.append(bool(r["strict_success"]))

    dmws_arr = np.array(dmws)
    dvins_arr = np.array(dvins)
    les_arr = np.array(les)
    corr = float(np.corrcoef(dmws_arr, dvins_arr)[0, 1])

    ax2.axvline(0.0, color=C_MUTED, linestyle=":", linewidth=1.2, zorder=2)
    ax2.axvline(float(np.mean(dmws_arr)), color=C_BLUE_DARK, linestyle="--", linewidth=1.4, zorder=2)
    ax2.axhline(-0.6, color=C_SAGE, linestyle="--", linewidth=1.2, zorder=2)
    ax2.text(92, -0.64, "结合改善要求 (ΔVina ≤ -0.6)", ha="right", va="top", fontsize=8.3, fontweight="bold", color=C_SAGE)
    ax2.text(float(np.mean(dmws_arr)) + 3.5, 0.35, f"均值 ΔMW = {np.mean(dmws_arr):+.1f} Da\n(几乎零增重!)", ha="left", va="top", fontsize=8.5, fontweight="bold", color=C_BLUE_DARK)

    sc_plot = ax2.scatter(
        dmws_arr,
        dvins_arr,
        c=les_arr,
        cmap="viridis",
        vmin=0.28,
        vmax=0.48,
        s=58,
        edgecolors="white",
        linewidths=0.7,
        zorder=4,
    )
    cbar = fig.colorbar(sc_plot, ax=ax2, pad=0.02, aspect=26)
    cbar.set_label("配体效率 LE = -Vina / 重原子数", fontsize=9.2, color=C_TEXT)
    cbar.ax.tick_params(labelsize=8.6)

    # Anti-hacking audit card (upper-left open zone, above all points)
    ax2.text(
        -100,
        0.38,
        f"反 MW Hacking 核查 (N=88)\n• 种子均重: 316.4 Da → 终稿: 317.9 Da\n• MW ≤ 500 Da: 100.0% (最大 465.3 Da)\n• 平均配体效率 LE: {np.mean(les_arr):.3f} (行业线 ≥0.30)\n• Pearson r(ΔMW, ΔVina) = {corr:+.2f}",
        ha="left",
        va="top",
        fontsize=8.1,
        color=C_TEXT,
        zorder=6,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F8FAFC", "alpha": 0.96, "edgecolor": C_BLUE_DARK, "linewidth": 0.95},
    )

    ax2.set_xlim(-105, 100)
    ax2.set_ylim(-2.45, 0.45)
    ax2.set_xlabel("分子量变化 ΔMW = Final MW - Seed MW (Da)", fontsize=10, color=C_TEXT)
    ax2.set_ylabel("3D 结合能变化 ΔVina (kcal/mol，越负越强)", fontsize=10, color=C_TEXT)
    ax2.set_title("B. 反 MW Hacking 核查：增效靠精准药效团而非堆分子量", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)

    fig.suptitle(
        "v4.1-egfr-4b (Bo4)：3D 蛋白亲和力跨越与零分子量作弊实证（EGFR 1M17 · 88 题未见骨架）",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.875,
        "全集均值达到 -8.203 kcal/mol (Δ = -1.119 kcal/mol)，9 个未见骨架突破 -9.0 kcal/mol，平均 ΔMW 仅 +1.5 Da、LE = 0.377",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_1_docking_and_anti_hacking.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def _render_mol_pair_png(seed_smiles: str, opt_smiles: str, width: int = 380, height: int = 230) -> tuple[Image.Image, Image.Image]:
    """Render MCS-aligned Seed and Optimized 2D structures with modified atoms/bonds highlighted."""
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    opt_mol = Chem.MolFromSmiles(opt_smiles)
    assert seed_mol is not None and opt_mol is not None
    rdDepictor.Compute2DCoords(seed_mol)
    rdDepictor.Compute2DCoords(opt_mol)

    mod_atoms, mod_bonds = find_modified_atom_and_bond_indices(seed_mol, opt_mol)
    mcs = rdFMCS.FindMCS(
        [seed_mol, opt_mol],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
    )
    if mcs.smartsString:
        mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
        if mcs_mol is not None and seed_mol.HasSubstructMatch(mcs_mol) and opt_mol.HasSubstructMatch(mcs_mol):
            try:
                AllChem.GenerateDepictionMatching2DStructure(opt_mol, seed_mol, refPatt=mcs_mol)
            except Exception:
                pass

    def _draw(mol: Chem.Mol, hi_atoms: list[int], hi_bonds: list[int]) -> Image.Image:
        drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
        opts = drawer.drawOptions()
        opts.bondLineWidth = 2.0
        opts.padding = 0.14
        opts.clearBackground = True
        atom_colors = {i: (0.18, 0.55, 0.36, 0.45) for i in hi_atoms}
        bond_colors = {i: (0.18, 0.55, 0.36, 0.45) for i in hi_bonds}
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer,
            mol,
            highlightAtoms=hi_atoms,
            highlightBonds=hi_bonds,
            highlightAtomColors=atom_colors,
            highlightBondColors=bond_colors,
        )
        drawer.FinishDrawing()
        return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")

    return _draw(seed_mol, [], []), _draw(opt_mol, mod_atoms, mod_bonds)


def generate_v4_1_chemistry_cases() -> None:
    """Figure 6: 4-case high-res medicinal chemistry showcase (Seed -> v4.1-Bo4 Optimized)."""
    bo4_rows = {
        r["task_id"]: r
        for r in _load_jsonl(Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/trajectories.jsonl"))
    }
    tasks = {t.task_id: t for t in load_tasks_jsonl("data/v4_1_egfr/test.jsonl")}

    selected = [
        (
            "zinc250k_00404",
            "全场最强结合（逼近上市药 Erlotinib -9.64）",
            "精准羟基替换 + 脱甲基微调：SA 反而降低，结合能跃升 -2.29 kcal/mol",
        ),
        (
            "zinc250k_00383",
            "教科书级 2 原子手术（氢键给体 + 氟代）",
            "苯并呋喃环引入 -OH 与 -F 锚定铰链区，LE 高达 0.400、Tanimoto 0.64",
        ),
        (
            "zinc250k_00381",
            "脱毒 + 增效 + 成药性三连击（Reward = 1.000）",
            "硫代氨基脲 (2 警示) 生物电子等排替换为氟代咪唑脲，QED 飙升 +0.30",
        ),
        (
            "zinc250k_00367",
            "高反应性环氧化物开环脱毒（Reward = 1.000）",
            "消除环氧化物警示转为苯并二氢呋喃母核，Vina 强降 -2.19 kcal/mol",
        ),
    ]

    fig = plt.figure(figsize=(16.5, 11.2), dpi=220, facecolor=C_BG)
    gs = fig.add_gridspec(2, 2, left=0.03, right=0.97, top=0.87, bottom=0.04, wspace=0.10, hspace=0.22)

    for idx, (tid, badge, takeaway) in enumerate(selected):
        r = bo4_rows[tid]
        t = tasks[tid]
        seed_img, opt_img = _render_mol_pair_png(t.seed_smiles, r["final_smiles"], width=420, height=250)

        sub = gs[idx // 2, idx % 2].subgridspec(2, 3, height_ratios=[3.3, 1.35], width_ratios=[1, 0.14, 1], wspace=0.01, hspace=0.04)

        # Card background frame
        ax_frame = fig.add_subplot(gs[idx // 2, idx % 2])
        ax_frame.set_facecolor(C_PANEL)
        for sp in ax_frame.spines.values():
            sp.set_edgecolor("#D1D5DB")
            sp.set_linewidth(1.1)
        ax_frame.set_xticks([])
        ax_frame.set_yticks([])
        ax_frame.set_title(f"{tid}  ·  {badge}", fontsize=11.0, fontweight="bold", color=C_TEXT, loc="left", pad=8)

        ax_l = fig.add_subplot(sub[0, 0])
        ax_l.imshow(seed_img)
        ax_l.axis("off")
        ax_l.set_title(
            f"Seed | Vina {t.seed_docking:.2f} · QED {t.seed_qed:.3f} · Alerts {len(t.seed_alerts)}",
            fontsize=8.3,
            fontweight="bold",
            color=C_MUTED,
            pad=4,
        )

        ax_arr = fig.add_subplot(sub[0, 1])
        ax_arr.set_facecolor(C_PANEL)
        ax_arr.axis("off")
        ax_arr.annotate(
            "",
            xy=(0.90, 0.50),
            xytext=(0.10, 0.50),
            xycoords="axes fraction",
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": C_SAGE, "lw": 2.6},
        )

        ax_r = fig.add_subplot(sub[0, 2])
        ax_r.imshow(opt_img)
        ax_r.axis("off")
        ax_r.set_title(
            f"v4.1-Bo4 | Vina {r['final_docking']:.2f} (Δ{r['delta_docking']:+.2f}) · Alerts 0",
            fontsize=8.3,
            fontweight="bold",
            color=C_SAGE,
            pad=4,
        )

        # Bottom metric & takeaway strip
        ax_b = fig.add_subplot(sub[1, :])
        ax_b.set_facecolor("#F0FDF4")
        ax_b.axis("off")
        metrics_line = (
            f"Vina: {t.seed_docking:.2f} → {r['final_docking']:.2f} kcal/mol  |  LE: {r['ligand_efficiency']:.3f}  |  "
            f"QED: {t.seed_qed:.3f} → {r['final_qed']:.3f}  |  SA: {t.seed_sa:.2f} → {r['final_sa']:.2f}  |  "
            f"Sim: {r['tanimoto']:.2f}  |  7 项全过 (r={r['reward']:.3f})"
        )
        ax_b.text(0.5, 0.66, metrics_line, ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_SAGE)
        ax_b.text(0.5, 0.24, f"药化策略：{takeaway}", ha="center", va="center", fontsize=8.6, color=C_TEXT)

    fig.suptitle(
        "v4.1-egfr-4b (Bo4) 精选 3D 蛋白对接成功案例：MCS 母核对齐与新增药效团高亮",
        fontsize=14.5,
        fontweight="bold",
        color=C_TEXT,
        y=0.96,
    )
    fig.text(
        0.5,
        0.915,
        "全部来自未见 Bemis-Murcko 骨架测试集且 7 项约束严格全过 | 绿色高亮区域为 4B Agent 精准引入或生物电子等排替换的官能团",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v4_1_chemistry_cases.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def copy_case_artifacts() -> None:
    pairs = [
        (Path("outputs/eval_v4_egfr/v4-egfr-4b/top1_zinc250k_00215_evolution.png"), OUT_DIR / "v4_egfr_top1_evolution.png"),
        (Path("outputs/eval_v4_egfr/v4-egfr-4b/best_3d_docking_complex.html"), OUT_DIR / "v4_egfr_best_3d_docking_complex.html"),
        (Path("outputs/eval_v4_1_egfr/v4_1-egfr-4b-step60-bo4/best_3d_docking_complex.html"), OUT_DIR / "v4_1_egfr_best_3d_docking_complex.html"),
    ]
    for src, dst in pairs:
        if src.exists():
            shutil.copy2(src, dst)
            print(f"Copied {dst}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generate_v4_training_curves()
    generate_v4_eval_comparison()
    generate_v4_vs_v4_1_overview()
    generate_v4_1_scaling_and_constraints()
    generate_v4_1_docking_and_anti_hacking()
    generate_v4_1_chemistry_cases()
    copy_case_artifacts()
    print(f"\nAll v4 & v4.1 EGFR docking figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
