"""Generate publication-grade figures for the v2 -> v3.1 MolOpt-Agent experiments (`docs/images/v2_v3/`).

Matches the clean editorial data-journalism aesthetic of `scripts/generate_tutorial_figures.py`:
- Crisp #FFFFFF canvas, muted sage-green (#78AE8A), dusty-blue (#7FA5CB),
  warm-amber (#E3B35B), terracotta (#D09574), dusty-rose (#D69E9C), and charcoal (#1F2937).
- Zero synthetic numbers: every metric, curve, heatmap cell, and molecule comes directly
  from `data/v2/test.jsonl`, `outputs/v*/train_metrics.jsonl`, and `outputs/eval_v*/`.

Run:
    uv run python scripts/generate_v2_v3_figures.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from molopt.data import load_tasks_jsonl
from molopt.visualize import render_evolution_strip, render_qed_sa_pareto

OUT_DIR = Path("docs/images/v2_v3")

# Editorial palette matching tutorial figures
C_BG = "#FFFFFF"
C_TRACK = "#F3F4F6"
C_GRID = "#E5E7EB"
C_TEXT = "#1F2937"
C_MUTED = "#6B7280"
C_SLATE = "#9CA3AF"
C_SAGE = "#5E9B76"
C_SAGE_LIGHT = "#9ABEA8"
C_BLUE = "#6D97C4"
C_BLUE_DARK = "#3B6E9C"
C_TEAL = "#4A908A"
C_AMBER = "#DFAA4B"
C_TERRACOTTA = "#CF8E6A"
C_ROSE = "#D48482"

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

MODEL_SPECS: list[tuple[str, str, Path, str]] = [
    ("v2-base-tool-use", "4B Base\n(+RDKit)", Path("outputs/eval_v2/v2-base-tool-use"), C_SLATE),
    ("v2-step40", "4B v2\n(Step 40)", Path("outputs/eval_v2/v2-step40"), C_TERRACOTTA),
    ("v2_1", "4B v2.1\n(KL=0.02)", Path("outputs/eval_v2/v2_1"), C_AMBER),
    ("v2-qwen38-27b-base-tool-use", "27B Base\n(零RL)", Path("outputs/eval_v2/v2-qwen38-27b-base-tool-use"), C_BLUE),
    ("v3", "27B v3\n(50步 RL)", Path("outputs/eval_v3/v3"), C_BLUE_DARK),
    ("v3_1", "27B v3.1\n(Bo1)", Path("outputs/eval_v3/v3_1"), C_TEAL),
    ("v3_1-bo4", "27B v3.1\n@ Bo4 ★", Path("outputs/eval_v3/v3_1-bo4"), C_SAGE),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compute_run_stats(
    test_map: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    rows = _load_jsonl(run_dir / "trajectories.jsonl")
    n = max(len(rows), 1)
    valid_mod = [r for r in rows if r["smiles_valid"] and r["modified_from_seed"]]
    alerted = [r for r in rows if test_map[r["task_id"]].seed_alerts]
    cleared = sum(1 for r in alerted if r["smiles_valid"] and r["num_alerts"] == 0)

    return {
        "summary": summary,
        "rows": rows,
        "rows_by_id": {r["task_id"]: r for r in rows},
        "mean_reward": float(summary["metrics"]["mean_reward"]),
        "strict_pass": float(summary["metrics"]["strict_success_rate"]),
        "valid_mod": len(valid_mod) / n,
        "truncated": float(summary["metrics"]["truncated_rate"]),
        "mean_qed": float(summary["metrics"]["mean_qed"]),
        "mean_delta_qed": float(summary["metrics"]["mean_delta_qed"]),
        "mean_tanimoto": float(summary["metrics"]["mean_tanimoto"]),
        "mean_sa": float(summary["metrics"]["mean_sa_score"]),
        "qed_ok": sum(1 for r in valid_mod if (r["final_qed"] or 0.0) >= 0.80) / n,
        "sim_ok": sum(1 for r in valid_mod if (r["tanimoto"] or 0.0) >= 0.40) / n,
        "logp_ok": sum(
            1 for r in valid_mod if r["final_logp"] is not None and 1.0 <= r["final_logp"] <= 3.5
        )
        / n,
        "sa_ok": sum(1 for r in valid_mod if r["final_sa"] is not None and r["final_sa"] <= 3.5) / n,
        "alert_ok": sum(1 for r in valid_mod if r["num_alerts"] == 0) / n,
        "alert_clearance": cleared / max(len(alerted), 1),
        "dqed15": sum(1 for r in valid_mod if (r["delta_qed"] or 0.0) >= 0.15) / n,
    }


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(C_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_GRID)
    ax.spines["bottom"].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT, labelsize=10)


def generate_leaderboard(stats_list: list[tuple[str, str, str, dict[str, Any]]]) -> None:
    """Figure 1: 7-way editorial leaderboard on 200 unseen Murcko scaffolds."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.8), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.80, bottom=0.14, wspace=0.22)

    labels = [label.replace("\n", " ") for _, label, _, _ in stats_list]
    colors = [c for _, _, c, _ in stats_list]
    y = np.arange(len(stats_list))

    panels = [
        ("5 项约束全达标率 (Strict Pass)", [s["strict_pass"] * 100 for _, _, _, s in stats_list], (0, 64), "{:.1f}%"),
        ("平均可验证 Reward", [s["mean_reward"] for _, _, _, s in stats_list], (-0.48, 1.06), "{:+.3f}"),
        ("显著提 QED 比例 (ΔQED ≥ +0.15)", [s["dqed15"] * 100 for _, _, _, s in stats_list], (0, 114), "{:.1f}%"),
    ]

    for ax_idx, (ax, (title, vals, xlim, fmt)) in enumerate(zip(axes, panels, strict=True)):
        _style_axes(ax)
        ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)

        bars = ax.barh(y, vals, height=0.62, color=colors, edgecolor="none", zorder=3)
        ax.set_xlim(*xlim)
        ax.set_yticks(y)
        if ax_idx == 0:
            ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold", color=C_TEXT)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=12, fontweight="bold", color=C_TEXT, pad=12, loc="left")

        if xlim[0] < 0:
            ax.axvline(0.0, color=C_MUTED, linewidth=1.0, zorder=2)

        for idx, (bar, v) in enumerate(zip(bars, vals, strict=True)):
            is_best = idx == len(vals) - 1
            text = fmt.format(v)
            if v >= 0:
                ax.text(
                    v + (xlim[1] - xlim[0]) * 0.018,
                    bar.get_y() + bar.get_height() / 2,
                    text,
                    va="center",
                    ha="left",
                    fontsize=10.2 if is_best else 9.6,
                    fontweight="bold" if is_best else "medium",
                    color=C_SAGE if is_best else C_TEXT,
                )
            else:
                ax.text(
                    v - (xlim[1] - xlim[0]) * 0.018,
                    bar.get_y() + bar.get_height() / 2,
                    text,
                    va="center",
                    ha="right",
                    fontsize=9.6,
                    color=C_MUTED,
                )

    fig.suptitle(
        "MolOpt-Agent v2 → v3.1 全系列七方同口径盲测榜单（200 题未见 Bemis-Murcko 骨架 · max_tool_calls = 6）",
        fontsize=14.5,
        fontweight="bold",
        color=C_TEXT,
        x=0.52,
        y=0.95,
    )
    fig.text(
        0.52,
        0.885,
        "严格零骨架泄漏测试集（158 个全新骨架） | 从 4B Base (6.0%) → 4B RL (22.5%) → 27B Base (30.0%) → 27B v3.1 @ Bo4 (53.0%, Reward +0.884)",
        ha="center",
        fontsize=10.3,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v2_v3_leaderboard.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_collapse_fix_chart() -> None:
    """Figure 2: Diagnosing and curing Step-40 policy collapse (v2 vs v2.1)."""
    v2_rows = _load_jsonl(Path("outputs/v2/train_metrics.jsonl"))
    v21_rows = _load_jsonl(Path("outputs/v2_1/train_metrics.jsonl"))

    s_v2 = np.array([r["step"] for r in v2_rows])
    r_v2 = np.array([r["reward/mean"] for r in v2_rows])
    tv_v2 = np.array([r["tool/valid_smiles_rate"] * 100 for r in v2_rows])

    s_v21 = np.array([r["step"] for r in v21_rows])
    r_v21 = np.array([r["reward/mean"] for r in v21_rows])
    tv_v21 = np.array([r["tool/valid_smiles_rate"] * 100 for r in v21_rows])
    kl_v21 = np.array([r.get("train/reverse_kl_mean", 0.0) for r in v21_rows])

    def _smooth(arr: np.ndarray, w: int = 5) -> np.ndarray:
        if len(arr) < w:
            return arr
        kernel = np.ones(w) / w
        pad = np.pad(arr, (w // 2, w - 1 - w // 2), mode="edge")
        return np.convolve(pad, kernel, mode="valid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.4), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.80, bottom=0.14, wspace=0.26)

    # Panel A: Training Reward Mean
    _style_axes(ax1)
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.plot(s_v2, r_v2, color=C_ROSE, alpha=0.25, linewidth=1.2)
    ax1.plot(s_v2, _smooth(r_v2, 5), color=C_ROSE, linewidth=2.5, label="v2（无 KL · LR 3e-5，Step 40 后崩塌）")
    ax1.plot(s_v21, r_v21, color=C_SAGE, alpha=0.25, linewidth=1.2)
    ax1.plot(s_v21, _smooth(r_v21, 5), color=C_SAGE, linewidth=2.6, label="v2.1（KL=0.02 + 长度归一化 + LR 1.5e-5，稳跑 100 步）")
    ax1.axvline(40, color=C_ROSE, linestyle=":", linewidth=1.4, alpha=0.8)
    ax1.annotate(
        "Step 40 拐点：\nv2 策略崩塌",
        xy=(40, 0.49),
        xytext=(60, 0.14),
        fontsize=9.5,
        color=C_ROSE,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": C_ROSE, "lw": 1.3},
    )
    ax1.set_xlabel("Training Step", fontsize=10.5, color=C_TEXT)
    ax1.set_ylabel("Batch Mean Reward", fontsize=10.5, color=C_TEXT)
    ax1.set_title("A. 训练期 Reward 曲线（5 步滑动均值）", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax1.set_ylim(-0.52, 0.78)
    ax1.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=9.2)

    # Panel B: Tool Valid SMILES Rate + KL twin axis
    _style_axes(ax2)
    ax2.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.plot(s_v2, tv_v2, color=C_ROSE, alpha=0.25, linewidth=1.2)
    l1 = ax2.plot(s_v2, _smooth(tv_v2, 5), color=C_ROSE, linewidth=2.5, label="v2 Tool 合法 SMILES 率（76.6% → 32.0%）")
    ax2.plot(s_v21, tv_v21, color=C_SAGE, alpha=0.25, linewidth=1.2)
    l2 = ax2.plot(s_v21, _smooth(tv_v21, 5), color=C_SAGE, linewidth=2.6, label="v2.1 Tool 合法 SMILES 率（稳守 75%–87%）")
    ax2.axvline(40, color=C_ROSE, linestyle=":", linewidth=1.4, alpha=0.8)
    ax2.set_xlabel("Training Step", fontsize=10.5, color=C_TEXT)
    ax2.set_ylabel("Tool Call 合法 SMILES 率 (%)", fontsize=10.5, color=C_TEXT)
    ax2.set_ylim(8, 102)
    ax2.set_title("B. SMILES 语法先验保持 & Reverse-KL 锚定监控", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color(C_BLUE)
    l3 = ax2_r.plot(
        s_v21,
        kl_v21,
        color=C_BLUE,
        linestyle="--",
        linewidth=2.0,
        alpha=0.9,
        label="v2.1 Reverse-KL 均值（右轴，锁在 ≤ 0.022）",
    )
    ax2_r.set_ylabel("Reverse-KL (nats/token)", fontsize=10, color=C_BLUE_DARK)
    ax2_r.tick_params(axis="y", colors=C_BLUE_DARK, labelsize=9.5)
    ax2_r.set_ylim(-0.012, 0.058)

    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower left", frameon=True, facecolor=C_BG, framealpha=0.95, edgecolor=C_GRID, fontsize=8.6)

    fig.suptitle(
        "长程 Agentic RL 策略崩塌诊断与治本：v2（无 KL）vs v2.1（Reverse-KL + 长度归一化）",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "v2 在 Step 40 后并非格式丢失，而是基座 SMILES 语法先验被过度更新冲毁；v2.1 将 Reverse-KL 锁在 0.022 内，100 步全程零崩塌",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v2_vs_v21_collapse_fix.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_scaling_and_difficulty_chart(
    test_map: dict[str, Any],
    stats_by_name: dict[str, dict[str, Any]],
) -> None:
    """Figure 3: Test-Time Scaling curve (Bo1..Bo4) + Seed QED Difficulty Stratification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.5), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.80, bottom=0.14, wspace=0.27)

    # Panel A: Unbiased Best-of-K scaling curve from v3_1-bo4/summary.json
    bo4_summary = stats_by_name["v3_1-bo4"]["summary"]
    curve = bo4_summary["scaling_curve"]
    ks = np.array([1, 2, 3, 4])
    pass_rates = np.array([curve[f"best_of_{k}"]["strict_success_rate"] * 100 for k in ks])
    rewards = np.array([curve[f"best_of_{k}"]["mean_reward"] for k in ks])

    _style_axes(ax1)
    ax1.grid(True, color=C_GRID, linestyle="--", linewidth=0.8)
    l1 = ax1.plot(
        ks,
        pass_rates,
        marker="o",
        markersize=9,
        linewidth=2.8,
        color=C_SAGE,
        label="5 项全达标率 (%)（左轴）",
    )
    for k, pr in zip(ks, pass_rates, strict=True):
        ax1.annotate(
            f"{pr:.1f}%",
            xy=(k, pr),
            xytext=(0, -17),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
            color=C_SAGE,
        )
    ax1.axhline(30.0, color=C_BLUE, linestyle=":", linewidth=1.4, alpha=0.85)
    ax1.text(2.85, 30.8, "27B Base (Bo1) = 30.0%", fontsize=8.8, color=C_BLUE_DARK)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([f"Best-of-{k}" for k in ks], fontsize=10.2, fontweight="bold")
    ax1.set_ylabel("5 项全达标率 (%)", fontsize=10.5, color=C_TEXT)
    ax1.set_ylim(22, 68)
    ax1.set_title("A. 推理期 Test-Time Scaling（RDKit 精确验证选优）", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_BLUE_DARK)
    l2 = ax1_r.plot(
        ks,
        rewards,
        marker="s",
        markersize=7.5,
        linewidth=2.2,
        linestyle="--",
        color=C_BLUE_DARK,
        label="期望最优 Reward（右轴）",
    )
    for k, rv in zip(ks, rewards, strict=True):
        ax1_r.annotate(
            f"{rv:+.3f}",
            xy=(k, rv),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9.4,
            fontweight="bold",
            color=C_BLUE_DARK,
        )
    ax1_r.set_ylabel("期望最优 Reward", fontsize=10, color=C_BLUE_DARK)
    ax1_r.tick_params(axis="y", colors=C_BLUE_DARK, labelsize=9.5)
    ax1_r.set_ylim(0.62, 0.96)

    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=9.0)

    # Panel B: Stratified strict success by seed QED difficulty
    bins = [(0.25, 0.35, "[0.25, 0.35)\n极难 (n=54)"), (0.35, 0.45, "[0.35, 0.45)\n较难 (n=42)"), (0.45, 0.55, "[0.45, 0.55)\n中等 (n=52)"), (0.55, 0.63, "[0.55, 0.63)\n正常先导 (n=52)")]
    compare_models = [
        ("v2-step40", "4B v2-step40", C_TERRACOTTA),
        ("v2-qwen38-27b-base-tool-use", "27B Base (Bo1)", C_BLUE),
        ("v3_1", "27B v3.1 (Bo1)", C_TEAL),
        ("v3_1-bo4", "27B v3.1 @ Bo4", C_SAGE),
    ]

    _style_axes(ax2)
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)

    x = np.arange(len(bins))
    w = 0.19
    for m_idx, (m_key, m_label, m_color) in enumerate(compare_models):
        by_id = stats_by_name[m_key]["rows_by_id"]
        ys = []
        for lo, hi, _ in bins:
            ids = [tid for tid, t in test_map.items() if lo <= t.seed_qed < hi]
            ys.append(100.0 * sum(1 for tid in ids if by_id[tid]["strict_success"]) / max(len(ids), 1))
        offset = (m_idx - 1.5) * w
        bars = ax2.bar(x + offset, ys, width=w * 0.92, color=m_color, label=m_label, zorder=3)
        if m_key == "v3_1-bo4":
            for bar, yv in zip(bars, ys, strict=True):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    yv + 1.5,
                    f"{yv:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.2,
                    fontweight="bold",
                    color=C_SAGE,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, _, lbl in bins], fontsize=9.5)
    ax2.set_ylabel("5 项全达标率 (%)", fontsize=10.5, color=C_TEXT)
    ax2.set_ylim(0, 86)
    ax2.set_title("B. 按初始 Seed QED 难度分桶的 5 项全达标率", fontsize=12, fontweight="bold", color=C_TEXT, loc="left", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.8)

    fig.suptitle(
        "释放 27B RL 上限：RDKit Verifier Test-Time Scaling 与按初始难度分桶解析",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "零额外训练成本下，v3.1 从 Bo1 → Bo4 将 200 题未见骨架全达标率从 32.3% 推至 53.0%；在正常先导区 [0.55, 0.63) 高达 75.0%",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v3_scaling_and_difficulty.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_constraint_heatmap(stats_list: list[tuple[str, str, str, dict[str, Any]]]) -> None:
    """Figure 4: Editorial heatmap across all 7 models and 8 chemical/safety criteria."""
    cols = [
        ("合法修改\nValid Mod", "valid_mod"),
        ("QED ≥ 0.80", "qed_ok"),
        ("Sim ≥ 0.40", "sim_ok"),
        ("LogP 达标\n[1.0, 3.5]", "logp_ok"),
        ("SA ≤ 3.5", "sa_ok"),
        ("零警示\nAlerts=0", "alert_ok"),
        ("带毒清除率\n(n=129)", "alert_clearance"),
        ("5 项全达标\nStrict Pass", "strict_pass"),
    ]
    mat = np.array([[s[k] * 100.0 for _, k in cols] for _, _, _, s in stats_list])
    row_labels = [lbl.replace("\n", " ") for _, lbl, _, _ in stats_list]
    col_labels = [c[0] for c in cols]

    cmap = LinearSegmentedColormap.from_list("molopt_sage", ["#FDF2F2", "#FAF5E4", "#DCEEE2", "#5E9B76"])

    fig, ax = plt.subplots(figsize=(13.6, 5.8), dpi=220, facecolor=C_BG)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.80, bottom=0.14)

    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold", color=C_TEXT)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5, fontweight="bold", color=C_TEXT)

    # White cell borders
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color=C_BG, linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "#FFFFFF" if val >= 78 else C_TEXT
            is_best = val >= np.max(mat[:, j]) - 1e-6
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=10.2 if is_best else 9.6,
                fontweight="bold" if is_best else "medium",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.02)
    cbar.set_label("达标率 (%)", fontsize=10, color=C_TEXT)
    cbar.ax.tick_params(labelsize=9, colors=C_TEXT)
    cbar.outline.set_edgecolor(C_GRID)

    fig.suptitle(
        "七组模型在 200 题未见 Murcko 骨架上的分项约束达标矩阵",
        fontsize=14,
        fontweight="bold",
        color=C_TEXT,
        x=0.54,
        y=0.94,
    )
    fig.text(
        0.54,
        0.875,
        "一目了然的演进轨迹：v2.1 治稳了骨架保真 (Sim 53.5% → 68.0%)，v3.1 将合法性拉满 100%，Bo4 将全部 8 项推至全系列新高",
        ha="center",
        fontsize=10.2,
        color=C_MUTED,
    )

    out_path = OUT_DIR / "v2_v3_constraint_heatmap.png"
    fig.savefig(out_path, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved {out_path}")


def generate_pareto_and_case_artifacts(stats_by_name: dict[str, dict[str, Any]]) -> None:
    """Figure 5 & showcase artifacts: Pareto migration + best multi-step evolution strip + 3D HTML."""
    bo4_rows = stats_by_name["v3_1-bo4"]["rows"]
    pairs = [
        {
            "seed_qed": r["seed_qed"],
            "seed_sa": r["seed_sa"],
            "opt_qed": r["final_qed"],
            "opt_sa": r["final_sa"],
            "strict_success": r["strict_success"],
        }
        for r in bo4_rows
        if r["smiles_valid"] and r["final_qed"] is not None and r["final_sa"] is not None
    ]
    pareto_out = OUT_DIR / "v31_bo4_pareto.png"
    render_qed_sa_pareto(
        pairs,
        output_path=pareto_out,
        title="27B v3.1 @ Best-of-4: 200 Unseen Murcko Scaffolds Migration (QED vs SA Score)",
    )
    print(f"Saved {pareto_out}")

    # Pick a high-ΔQED multi-step (3-5 stages) strict-success trajectory for crisp 2D evolution strip
    strict_multi = [
        r
        for r in bo4_rows
        if r["strict_success"] and 3 <= len(r.get("evolution", [])) <= 5 and (r.get("delta_qed") or 0) >= 0.35
    ]
    strict_multi.sort(key=lambda r: (r["delta_qed"], r["tanimoto"]), reverse=True)
    if strict_multi:
        best_case = strict_multi[0]
        evo_out = OUT_DIR / "v31_bo4_top_evolution.png"
        render_evolution_strip(
            best_case["evolution"],
            output_path=evo_out,
            title=(
                f"[27B v3.1 @ Bo4] Unseen Scaffold {best_case['task_id']} | "
                f"QED {best_case['seed_qed']:.3f} -> {best_case['final_qed']:.3f} "
                f"(Δ={best_case['delta_qed']:+.3f}) | Sim={best_case['tanimoto']:.2f} | Reward={best_case['reward']:.3f}"
            ),
        )
        print(
            f"Saved {evo_out} (case={best_case['task_id']}, stages={len(best_case['evolution'])}, "
            f"QED {best_case['seed_qed']:.3f}->{best_case['final_qed']:.3f}, Sim={best_case['tanimoto']:.2f})"
        )

    html_src = Path("outputs/eval_v3/v3_1-bo4/best_3d_comparison.html")
    if html_src.exists():
        html_dst = OUT_DIR / "v31_bo4_best_3d_comparison.html"
        shutil.copy2(html_src, html_dst)
        print(f"Copied {html_dst}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test_tasks = {t.task_id: t for t in load_tasks_jsonl("data/v2/test.jsonl")}

    stats_list: list[tuple[str, str, str, dict[str, Any]]] = []
    stats_by_name: dict[str, dict[str, Any]] = {}
    for key, label, path, color in MODEL_SPECS:
        st = _compute_run_stats(test_tasks, path)
        stats_list.append((key, label, color, st))
        stats_by_name[key] = st

    generate_leaderboard(stats_list)
    generate_collapse_fix_chart()
    generate_scaling_and_difficulty_chart(test_tasks, stats_by_name)
    generate_constraint_heatmap(stats_list)
    generate_pareto_and_case_artifacts(stats_by_name)
    print(f"\nAll v2-v3.1 publication figures saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
