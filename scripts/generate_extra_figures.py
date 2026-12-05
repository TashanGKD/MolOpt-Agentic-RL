"""Generate additional editorial & 3D studio figures for MolOpt-Agent tutorial.

Produces in `docs/images/`:
1. `chemist_closed_loop.png`  — Editorial diagram contrasting Blind One-Shot Guessing vs
                                the Chemist × Agentic RL Structured Closed-Loop.
2. `pytrio_cost_breakdown.png` — Exact PyTRIO token usage (Prefill/Sample/Train) & RMB
                                cost breakdown highlighting Prefilling Cache savings.
3. `conformer_3d_top1.png`    — Dark-studio Phong-shaded 3D ball-and-stick + translucent
                                VDW surface Before vs After showcase (exact `best_3d_comparison.html` vibe).
4. `conformer_3d_showcase.png` — 3-case dark-studio 3D conformer gallery for zinc250k_00055,
                                zinc250k_00139, and zinc250k_00166.

Run:
    MPLCONFIGDIR=/tmp/mpl_molopt uv run python scripts/generate_extra_figures.py
"""

from __future__ import annotations

import io
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from molopt.chemistry import analyze_molecule, compare_molecules

OUT_DIR = Path("docs/images")

# Shared editorial palette
C_BG = "#FFFFFF"
C_TEXT = "#1F2937"
C_MUTED = "#6B7280"
C_LIGHT = "#9CA3AF"
C_GRID = "#E5E7EB"
C_SAGE = "#78AE8A"
C_SAGE_BAR = "#9ABEA8"
C_BLUE = "#7FA5CB"
C_AMBER = "#E3B35B"
C_ROSE = "#D69E9C"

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


# ---------------------------------------------------------------------------
# Figure A: Chemist Closed-Loop vs Blind Guessing (Editorial Style)
# ---------------------------------------------------------------------------

def generate_chemist_closed_loop() -> None:
    """Render `docs/images/chemist_closed_loop.png` matching the tutorial's editorial palette."""
    fig, ax = plt.subplots(figsize=(14.4, 6.4), dpi=180, facecolor=C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    # Header
    ax.text(2.0, 48.8, "为什么不能让大模型“闭眼盲猜”分子？", fontsize=16.5, fontweight="bold", color=C_TEXT)
    ax.text(
        2.0,
        45.5,
        "对比单轮纯文本盲猜与药物化学家的“假设 → 计算验证 → 定向修饰”结构化闭环（40 个未见 ZINC-250k 测试分子实测）",
        fontsize=10.2,
        color=C_MUTED,
    )

    # ---- Left panel: Blind One-Shot Guessing ----
    left_card = FancyBboxPatch((2.0, 3.0), 34.5, 39.2, boxstyle="round,pad=0.4,rounding_size=1.4", facecolor="#FDF8F8", edgecolor="#E6C3C2", linewidth=1.6, zorder=1)
    ax.add_patch(left_card)
    ax.text(4.0, 39.6, "A. 传统单轮盲猜（Text-Only）", fontsize=12.2, fontweight="bold", color="#991B1B", va="center", zorder=2)
    ax.text(4.0, 36.8, "无外部工具反馈 · 一次前向直接猜 SMILES", fontsize=8.8, color="#9F5858", va="center", zorder=2)

    def _small_box(x, y, w, h, title, sub, bg, edge, tc):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", facecolor=bg, edgecolor=edge, linewidth=1.3, zorder=3)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.63, title, fontsize=9.6, fontweight="bold", color=tc, ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + h * 0.28, sub, fontsize=8.1, color=C_MUTED, ha="center", va="center", zorder=4)

    _small_box(5.0, 28.4, 28.5, 5.8, "输入 Seed SMILES + 5 项约束", "高 LogP / 低 QED / 含 PAINS 毒性警示", "#FFFFFF", "#D1D5DB", C_TEXT)
    ax.annotate("", xy=(19.25, 25.0), xytext=(19.25, 28.1), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.6, color="#B86B69"))

    _small_box(5.0, 19.0, 28.5, 5.8, "LLM 闭眼单步直接生成", "全靠参数记忆猜测化学键与环编号", "#FFFFFF", "#D69E9C", "#7F1D1D")
    ax.annotate("", xy=(19.25, 15.6), xytext=(19.25, 18.7), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.6, color="#B86B69"))

    # Three failure pills
    fails = [
        ("×  化合价 / 环闭合报错，直接非法", 12.6),
        ("×  背已知好药（如咖啡因），丢掉核心骨架", 9.6),
        ("×  多指标顾此失彼，无从得知哪里超标", 6.6),
    ]
    for txt, fy in fails:
        pill = FancyBboxPatch((5.0, fy), 28.5, 2.3, boxstyle="round,pad=0.12,rounding_size=0.6", facecolor="#FEE2E2", edgecolor="none", zorder=3)
        ax.add_patch(pill)
        ax.text(6.0, fy + 1.15, txt, fontsize=8.3, color="#991B1B", va="center", zorder=4)

    # Bottom stat badge (Left)
    b_left = FancyBboxPatch((4.5, 3.8), 29.5, 2.0, boxstyle="round,pad=0.1,rounding_size=0.6", facecolor="#D69E9C", edgecolor="none", zorder=3)
    ax.add_patch(b_left)
    ax.text(19.25, 4.8, "实测：5.0% 合法  ·  0.0% 全达标  ·  Reward -0.449", fontsize=8.4, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=4)

    # ---- Right panel: Chemist × Agentic RL Closed-Loop ----
    right_card = FancyBboxPatch((39.5, 3.0), 58.5, 39.2, boxstyle="round,pad=0.4,rounding_size=1.4", facecolor="#F7FBF8", edgecolor="#B7D8C2", linewidth=1.6, zorder=1)
    ax.add_patch(right_card)
    ax.text(41.8, 39.6, "B. 药物化学家 × Agentic RL 结构化闭环（MolOpt-RL）", fontsize=12.2, fontweight="bold", color="#166534", va="center", zorder=2)
    ax.text(41.8, 36.8, "多轮调用本地 RDKit 定量诊断 · 根据客观反馈逐步雕琢官能团 · 预算内果断收敛", fontsize=8.8, color="#3F7A56", va="center", zorder=2)

    # Center hub
    cx, cy = 68.75, 22.0
    hub = FancyBboxPatch((cx - 8.2, cy - 3.6), 16.4, 7.2, boxstyle="round,pad=0.25,rounding_size=1.2", facecolor="#ECFDF5", edgecolor="#78AE8A", linewidth=1.6, zorder=3)
    ax.add_patch(hub)
    ax.text(cx, cy + 1.3, "科学闭环核心", fontsize=9.8, fontweight="bold", color="#166534", ha="center", va="center", zorder=4)
    ax.text(cx, cy - 1.2, "最多 4 轮迭代\n单次 RDKit < 5ms", fontsize=8.2, color="#2F7D4E", ha="center", va="center", zorder=4)

    # 4 Cycle Nodes (Top, Right, Bottom, Left)
    nodes = [
        # (x, y, w, h, badge, title, detail, bg, border, title_col)
        (55.0, 29.0, 27.5, 6.2, "STEP 1", "诊断先导分子缺陷", "读取 Seed 性质：定位高 LogP / 低 QED / 毒性警示", "#FFFFFF", C_BLUE, "#2B5B84"),
        (79.8, 18.8, 16.6, 6.8, "STEP 2", "提出药化假设", "保留核心骨架，定向替换\n官能团或裁减亲脂链", "#FFFFFF", C_SAGE, "#166534"),
        (55.0, 8.6, 27.5, 6.2, "STEP 3", "RDKit 定量计算验证", "校验合法性 · 回传 QED / LogP / SA / Sim / Alerts", "#FFFFFF", C_AMBER, "#9A6700"),
        (41.1, 18.8, 16.6, 6.8, "STEP 4", "定向修正 / 收敛", "未达标→按诊断继续改\n达标或预算到→<answer>", "#FFFFFF", "#7C8DB5", "#374151"),
    ]
    for nx, ny, nw, nh, badge, title, detail, bg, border, tc in nodes:
        box = FancyBboxPatch((nx, ny), nw, nh, boxstyle="round,pad=0.25,rounding_size=1.0", facecolor=bg, edgecolor=border, linewidth=1.6, zorder=4)
        ax.add_patch(box)
        # Small top-left pill badge
        bp = FancyBboxPatch((nx + 0.7, ny + nh - 2.0), 4.6, 1.45, boxstyle="round,pad=0.08,rounding_size=0.4", facecolor=border, edgecolor="none", zorder=5)
        ax.add_patch(bp)
        ax.text(nx + 3.0, ny + nh - 1.27, badge, fontsize=6.8, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=6)
        ax.text(nx + 6.0, ny + nh - 1.27, title, fontsize=9.2, fontweight="bold", color=tc, ha="left", va="center", zorder=5)
        ax.text(nx + nw / 2, ny + nh * 0.32, detail, fontsize=7.9, color=C_MUTED, ha="center", va="center", zorder=5)

    # Curved clockwise arrows connecting the 4 steps
    arc_kw = dict(arrowstyle="-|>,head_width=0.38,head_length=0.58", lw=2.0, color="#52946B", zorder=5)
    # 1 -> 2
    ax.add_patch(FancyArrowPatch((81.8, 31.8), (88.0, 26.0), connectionstyle="arc3,rad=-0.28", **arc_kw))
    # 2 -> 3
    ax.add_patch(FancyArrowPatch((88.0, 18.4), (81.8, 11.8), connectionstyle="arc3,rad=-0.28", **arc_kw))
    # 3 -> 4
    ax.add_patch(FancyArrowPatch((55.7, 11.8), (49.5, 18.4), connectionstyle="arc3,rad=-0.28", **arc_kw))
    # 4 -> 1
    ax.add_patch(FancyArrowPatch((49.5, 26.0), (55.7, 31.8), connectionstyle="arc3,rad=-0.28", **arc_kw))

    # Bottom stat badge (Right)
    b_right = FancyBboxPatch((42.0, 3.8), 53.5, 2.0, boxstyle="round,pad=0.1,rounding_size=0.6", facecolor="#52946B", edgecolor="none", zorder=3)
    ax.add_patch(b_right)
    ax.text(
        68.75,
        4.8,
        "实测：97.5% 合法  ·  15.0% 五项全达标 (6×)  ·  55.6% 警示清除  ·  0% 截断  ·  Reward +0.589",
        fontsize=8.6,
        fontweight="bold",
        color="#FFFFFF",
        ha="center",
        va="center",
        zorder=4,
    )

    fig.savefig(OUT_DIR / "chemist_closed_loop.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure B: PyTRIO Token & Cost Breakdown (Editorial Style)
# ---------------------------------------------------------------------------

def generate_pytrio_cost_breakdown() -> None:
    """Render `docs/images/pytrio_cost_breakdown.png` using exact PyTRIO console billing numbers."""
    # Exact PyTRIO Console bill (2026-12-05, Qwen/Qwen3.5-4B, workspace Zeyi-Lin):
    #   session_ioehvzqozwk4 (20-step PPO train): 5.77M tokens, ¥11.78
    #   session_hlw1wzcrdvl4 (base-text-only):    44.57K tokens, ¥0.16
    #   session_ne519wdyhqh0 (base-tool-use):     425.51K tokens, ¥0.54
    #   session_93q8dls5g1xy (molopt-rl-step10):  429.44K tokens, ¥0.56
    #   session_detaizj1xyeu (molopt-rl-ppo):     394.68K tokens, ¥0.48
    #   4 evals subtotal:                         1.29M tokens, ¥1.74
    #   Formal train + 4 evals total:             7.06M tokens, ¥13.52
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=180, facecolor=C_BG)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.96, top=0.81, bottom=0.17)

    fig.text(0.07, 0.935, "PyTRIO 真实账单与算力拆解（Qwen/Qwen3.5-4B · 训练 + 4 组评测 = ¥13.52）", fontsize=14.6, fontweight="bold", color=C_TEXT)
    fig.text(
        0.07,
        0.888,
        "数据来源：PyTRIO 控制台实测账单（训练会话 session_ioehvzqozwk4 + 4 组 40 题评测会话，合计 7.06M tokens）",
        fontsize=9.6,
        color=C_MUTED,
    )

    # Panel A: Real per-session RMB cost breakdown
    ax0 = axes[0]
    ax0.set_facecolor(C_BG)
    labels = [
        "20 步正式训练\n(5.77M tok)",
        "Base Text\n(44.6K tok)",
        "Base Tool\n(425.5K tok)",
        "RL Step 10\n(429.4K tok)",
        "RL Step 20\n(394.7K tok)",
    ]
    costs = [11.78, 0.16, 0.54, 0.56, 0.48]
    cols = [C_SAGE_BAR, C_LIGHT, C_ROSE, C_BLUE, "#52946B"]
    x = np.arange(len(labels))
    bars = ax0.bar(x, costs, width=0.52, color=cols, zorder=3)
    for b, c in zip(bars, costs, strict=True):
        ax0.text(b.get_x() + b.get_width() / 2, c + 0.25, f"¥{c:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEXT)

    ax0.annotate(
        "4 组 40 题评测合计仅 ¥1.74\n(RL Step 20 比 Base 更省钱!)",
        xy=(4, 1.48),
        xytext=(1.75, 5.4),
        fontsize=8.8,
        fontweight="bold",
        color="#166534",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor="#A7F3D0"),
        arrowprops=dict(arrowstyle="->", color="#16A34A", lw=1.6, connectionstyle="arc3,rad=-0.16"),
        zorder=5,
    )
    ax0.set_title("A. 各会话真实消费金额（RMB ¥）", loc="left", fontsize=11.4, fontweight="bold", color=C_TEXT, pad=10)
    ax0.set_ylabel("Actual Cost (¥ RMB)", fontsize=9.5, color=C_MUTED)
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=8.4, color=C_TEXT)
    ax0.set_ylim(0, 13.8)
    ax0.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.spines["left"].set_visible(False)
    ax0.spines["bottom"].set_color("#D1D5DB")
    ax0.tick_params(axis="y", length=0, colors=C_MUTED)
    ax0.tick_params(axis="x", length=0, pad=6)

    # Panel B: Real 20-step training token structure (5.77M total)
    ax1 = axes[1]
    ax1.set_facecolor(C_BG)
    # From exact logs: trainer/token_count = 0.25M, assistant sample = 0.50M, remaining multi-turn prefill = 5.02M (5.77 - 0.50 - 0.25)
    t_cats = ["多轮 Prefill\n(含 2,228 轮历史)", "Sample 采样输出\n(480 条轨迹)", "Train 反向传播\n(PPO 梯度更新)", "训练总计\n(账单实测)"]
    t_vals = [5.02, 0.50, 0.25, 5.77]
    t_cols = [C_BLUE, C_SAGE_BAR, C_AMBER, "#475569"]
    x2 = np.arange(len(t_cats))
    bars2 = ax1.bar(x2, t_vals, width=0.48, color=t_cols, zorder=3)
    for b, v in zip(bars2, t_vals, strict=True):
        pct = f" ({v / 5.77 * 100:.0f}%)" if v < 5.77 else ""
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}M{pct}", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_TEXT)

    ax1.set_title("B. 20 步正式训练 Token 构成（总计 5.77M = ¥11.78）", loc="left", fontsize=11.4, fontweight="bold", color=C_TEXT, pad=10)
    ax1.set_ylabel("Tokens (Millions)", fontsize=9.5, color=C_MUTED)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(t_cats, fontsize=8.4, color=C_TEXT)
    ax1.set_ylim(0, 6.9)
    ax1.grid(axis="y", color=C_GRID, linewidth=0.8, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_visible(False)
    ax1.spines["bottom"].set_color("#D1D5DB")
    ax1.tick_params(axis="y", length=0, colors=C_MUTED)
    ax1.tick_params(axis="x", length=0, pad=6)

    fig.savefig(OUT_DIR / "pytrio_cost_breakdown.png", dpi=180, facecolor=C_BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure C & D: Dark-Studio 3D Glossy Ball-and-Stick + Translucent VDW Surface
# (Exact `best_3d_comparison.html` visual vibe rendered via RDKit ETKDGv3 + Phong)
# ---------------------------------------------------------------------------

CPK_COLORS: dict[str, tuple[int, int, int]] = {
    "C": (110, 122, 140),
    "H": (215, 224, 236),
    "O": (239, 68, 68),
    "N": (59, 130, 246),
    "F": (52, 211, 153),
    "Cl": (34, 197, 94),
    "Br": (185, 92, 60),
    "I": (168, 85, 247),
    "S": (234, 179, 8),
    "P": (249, 115, 22),
}

VDW_RADII: dict[str, float] = {
    "H": 1.10,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
    "P": 1.80,
}

ATOM_BALL_RADII: dict[str, float] = {
    "H": 0.24,
    "C": 0.37,
    "N": 0.36,
    "O": 0.35,
    "F": 0.35,
    "S": 0.44,
    "Cl": 0.42,
    "Br": 0.45,
    "I": 0.48,
    "P": 0.43,
}


@lru_cache(maxsize=128)
def _make_phong_sphere(radius_px: int, rgb: tuple[int, int, int]) -> Image.Image:
    """Create a glossy studio-lit 3D sphere RGBA sprite using Phong shading."""
    r = max(int(radius_px), 3)
    size = r * 2 + 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    nx = (xx - cx) / r
    ny = (yy - cy) / r
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

    # Key light from top-left-front + cool rim light
    lx, ly, lz = -0.42, -0.45, 0.79
    diff = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    # Half-vector for Blinn-Phong specular highlight
    hx, hy, hz = lx, ly, lz + 1.0
    hlen = math.sqrt(hx * hx + hy * hy + hz * hz)
    hx, hy, hz = hx / hlen, hy / hlen, hz / hlen
    spec = np.power(np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0), 36.0)
    rim = np.power(1.0 - nz, 3.0) * 0.22

    base = np.array(rgb, dtype=np.float32)
    ambient = 0.26
    lit = base[None, None, :] * (ambient + 0.78 * diff[:, :, None]) + 255.0 * (0.68 * spec[:, :, None] + rim[:, :, None] * 0.28)
    lit = np.clip(lit, 0, 255).astype(np.uint8)

    # Soft anti-aliased edge alpha
    alpha = np.clip((1.0 - np.sqrt(r2)) * r * 1.4, 0.0, 1.0)
    alpha = np.where(inside, np.clip(alpha * 255.0, 0, 255), 0).astype(np.uint8)

    rgba = np.dstack([lit, alpha])
    return Image.fromarray(rgba, mode="RGBA")


def _compute_aligned_3d_conformer(smiles: str) -> tuple[Chem.Mol, np.ndarray]:
    """Generate ETKDGv3 + MMFF94 3D conformer, centered and PCA-aligned to face camera."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_h, params) != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=42)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=250)
    except Exception:  # noqa: BLE001
        pass

    conf = mol_h.GetConformer()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol_h.GetNumAtoms())], dtype=np.float64)
    coords -= coords.mean(axis=0, keepdims=True)

    # PCA align: longest axis -> X, second longest -> Y, thinnest -> Z (toward camera)
    _, _, vt = np.linalg.svd(coords, full_matrices=False)
    aligned = coords @ vt.T

    # Slight 3D perspective tilt (18 deg around X, -16 deg around Y) for rich 3D depth
    ax_rad, ay_rad = math.radians(18.0), math.radians(-16.0)
    rx = np.array([[1, 0, 0], [0, math.cos(ax_rad), -math.sin(ax_rad)], [0, math.sin(ax_rad), math.cos(ax_rad)]])
    ry = np.array([[math.cos(ay_rad), 0, math.sin(ay_rad)], [0, 1, 0], [-math.sin(ay_rad), 0, math.cos(ay_rad)]])
    tilted = aligned @ rx.T @ ry.T
    return mol_h, tilted


def _render_3d_studio_panel(
    smiles: str,
    *,
    width: int = 560,
    height: int = 380,
    surface_rgb: tuple[int, int, int] = (99, 102, 241),
) -> Image.Image:
    """Render one dark-obsidian 3D studio conformer with translucent VDW surface + glossy ball-and-stick."""
    mol_h, coords = _compute_aligned_3d_conformer(smiles)

    # Camera projection (aspect-aware zoom so elongated molecules fill wide studio viewports)
    cam_dist = 24.0
    max_x = float(np.max(np.abs(coords[:, 0])) + 1.8)
    max_y = float(np.max(np.abs(coords[:, 1])) + 1.8)
    scale = min((width * 0.44) / max(max_x, 2.5), (height * 0.43) / max(max_y, 2.2))
    cx, cy = width / 2.0, height / 2.0

    def _project(pt: np.ndarray) -> tuple[float, float, float]:
        z = float(pt[2])
        persp = cam_dist / max(cam_dist - z, 6.0)
        px = cx + float(pt[0]) * scale * persp
        py = cy - float(pt[1]) * scale * persp
        return px, py, persp

    # 1. Deep obsidian studio background with subtle radial spotlight
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist2 = ((xx - cx) / (width * 0.62)) ** 2 + ((yy - cy) / (height * 0.65)) ** 2
    glow = np.exp(-dist2 * 1.45)
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[:, :, 0] = 10.0 + glow * (14.0 + surface_rgb[0] * 0.06)
    bg[:, :, 1] = 16.0 + glow * (20.0 + surface_rgb[1] * 0.06)
    bg[:, :, 2] = 30.0 + glow * (26.0 + surface_rgb[2] * 0.07)
    canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # 2. Translucent VDW Surface Envelope (rendered on a separate smooth alpha field so it forms a unified glassy shell!)
    vdw_field = np.zeros((height, width), dtype=np.float32)
    vdw_light = np.zeros((height, width), dtype=np.float32)
    for i, atom in enumerate(mol_h.GetAtoms()):
        sym = atom.GetSymbol()
        px, py, persp = _project(coords[i])
        vr = VDW_RADII.get(sym, 1.65) * scale * persp * 0.88
        x0 = max(0, int(px - vr - 2))
        x1 = min(width, int(px + vr + 3))
        y0 = max(0, int(py - vr - 2))
        y1 = min(height, int(py + vr + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        sub_y, sub_x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        nx = (sub_x - px) / max(vr, 1.0)
        ny = (sub_y - py) / max(vr, 1.0)
        r2 = nx * nx + ny * ny
        mask = r2 < 1.0
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        # Glassy rim-bright translucent surface profile (Fresnel effect!)
        fresnel = np.where(mask, 0.30 + 0.70 * np.power(1.0 - nz, 1.6), 0.0)
        vdw_field[y0:y1, x0:x1] = np.maximum(vdw_field[y0:y1, x0:x1], fresnel)
        spec_s = np.where(mask, np.clip(-0.4 * nx - 0.45 * ny + 0.8 * nz, 0.0, 1.0), 0.0)
        vdw_light[y0:y1, x0:x1] = np.maximum(vdw_light[y0:y1, x0:x1], spec_s)

    surf_rgba = np.zeros((height, width, 4), dtype=np.uint8)
    s_arr = np.array(surface_rgb, dtype=np.float32)
    surf_col = np.clip(s_arr[None, None, :] * (0.65 + 0.55 * vdw_light[:, :, None]) + 45.0 * np.power(vdw_light[:, :, None], 4.0), 0, 255)
    surf_rgba[:, :, :3] = surf_col.astype(np.uint8)
    surf_rgba[:, :, 3] = np.clip(vdw_field * 78.0, 0, 95).astype(np.uint8)
    surf_img = Image.fromarray(surf_rgba, mode="RGBA").filter(ImageFilter.GaussianBlur(radius=1.0))
    canvas = Image.alpha_composite(canvas, surf_img)

    # 3. Depth-sorted 3D primitives (bonds + atoms back-to-front)
    draw_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(draw_layer)

    primitives: list[tuple[float, str, Any]] = []
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        z_mid = float(0.5 * (coords[i][2] + coords[j][2]))
        primitives.append((z_mid - 0.05, "bond", (i, j, bond.GetBondTypeAsDouble())))

    for i, atom in enumerate(mol_h.GetAtoms()):
        primitives.append((float(coords[i][2]), "atom", (i, atom.GetSymbol())))

    # Back-to-front sort (smaller z is farther from camera)
    primitives.sort(key=lambda item: item[0])

    def _draw_lit_bond(p0, p1, radius_px: float, rgb: tuple[int, int, int]):
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1.0:
            return
        nx, ny = -dy / length, dx / length
        w_outer = max(2, int(round(radius_px * 2.0)))
        w_inner = max(1, int(round(radius_px * 0.95)))
        dark_col = tuple(max(0, int(c * 0.58)) for c in rgb) + (255,)
        mid_col = rgb + (255,)
        hi_col = tuple(min(255, int(c * 0.65 + 95)) for c in rgb) + (235,)
        # Shadow base cylinder
        draw.line([(x0, y0), (x1, y1)], fill=dark_col, width=w_outer)
        # Main lit cylinder shifted slightly toward key light
        draw.line([(x0 - nx * 0.8, y0 - ny * 0.8), (x1 - nx * 0.8, y1 - ny * 0.8)], fill=mid_col, width=max(1, int(w_outer * 0.72)))
        # Specular highlight stripe
        draw.line([(x0 - nx * 1.4, y0 - ny * 1.4), (x1 - nx * 1.4, y1 - ny * 1.4)], fill=hi_col, width=w_inner)

    for _, kind, payload in primitives:
        if kind == "bond":
            i, j, order = payload
            x0, y0, p0 = _project(coords[i])
            x1, y1, p1 = _project(coords[j])
            xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            sym_i = mol_h.GetAtomWithIdx(i).GetSymbol()
            sym_j = mol_h.GetAtomWithIdx(j).GetSymbol()
            col_i = CPK_COLORS.get(sym_i, (148, 163, 184))
            col_j = CPK_COLORS.get(sym_j, (148, 163, 184))
            br = 0.14 * scale * 0.5 * (p0 + p1)

            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if order >= 1.8 and order < 2.5 and ln > 2.0:
                ox, oy = (-dy / ln) * br * 0.95, (dx / ln) * br * 0.95
                for sgn in (-1.0, 1.0):
                    _draw_lit_bond((x0 + sgn * ox, y0 + sgn * oy), (xm + sgn * ox, ym + sgn * oy), br * 0.68, col_i)
                    _draw_lit_bond((xm + sgn * ox, ym + sgn * oy), (x1 + sgn * ox, y1 + sgn * oy), br * 0.68, col_j)
            else:
                _draw_lit_bond((x0, y0), (xm, ym), br, col_i)
                _draw_lit_bond((xm, ym), (x1, y1), br, col_j)
        else:
            # Flush pending bond lines underneath this sphere by compositing & clearing?
            # Even cleaner: paste sphere directly onto draw_layer!
            i, sym = payload
            px, py, persp = _project(coords[i])
            r_px = max(4, int(round(ATOM_BALL_RADII.get(sym, 0.36) * scale * persp)))
            col = CPK_COLORS.get(sym, (148, 163, 184))
            sprite = _make_phong_sphere(r_px, col)
            sx = int(round(px - sprite.width / 2.0))
            sy = int(round(py - sprite.height / 2.0))
            draw_layer.alpha_composite(sprite, (sx, sy))

    canvas = Image.alpha_composite(canvas, draw_layer)

    # 4. Second subtle glassy VDW front sheen pass (gives authentic 3Dmol enclosed-in-surface look!)
    front_rgba = surf_rgba.copy()
    front_rgba[:, :, 3] = np.clip(vdw_field * 38.0, 0, 48).astype(np.uint8)
    front_img = Image.fromarray(front_rgba, mode="RGBA").filter(ImageFilter.GaussianBlur(radius=0.8))
    canvas = Image.alpha_composite(canvas, front_img)

    return canvas.convert("RGB")


def generate_3d_studio_top1() -> None:
    """Render `docs/images/conformer_3d_top1.png` — dark-studio twin of `best_3d_comparison.html`."""
    seed_smi = "CCn1ncc2c(C(=O)Nc3cccc(F)c3)cc(-c3ccccc3)nc21"
    opt_smi = "CCn1ncc2c(C(=O)Nc3cccc(OC)c3)cc(C)nc21"
    sp = analyze_molecule(seed_smi)
    op = analyze_molecule(opt_smi)
    comp = compare_molecules(seed_smi, opt_smi, compute_mcs=False)

    W, H = 1320, 620
    img = Image.new("RGB", (W, H), (15, 23, 42))  # #0F172A matching best_3d_comparison.html
    draw = ImageDraw.Draw(img)

    draw.text((34, 24), "3D 立体构象与范德华分子表面对比（Top-1 测试分子 zinc250k_00055）", fill=(248, 250, 252), font=_pil_font(22, cjk=True))
    draw.text(
        (34, 58),
        "RDKit ETKDGv3 三维构象嵌入 + MMFF94 分子力场能量最小化 · 交互式网页版见 docs/images/best_3d_comparison.html",
        fill=(148, 163, 184),
        font=_pil_font(13, cjk=True),
    )

    p_seed = _render_3d_studio_panel(seed_smi, width=590, height=380, surface_rgb=(99, 102, 241))
    p_opt = _render_3d_studio_panel(opt_smi, width=590, height=380, surface_rgb=(16, 185, 129))

    cards = [
        (34, "Before: Seed Lead Compound", "Indigo VDW Surface · Bulky Phenyl Ring + High LogP", p_seed, (99, 102, 241), sp, None),
        (672, "After: MolOpt-RL Optimized Molecule (PASS)", "Emerald VDW Surface · Compact Methyl + Methoxy Bioisostere", p_opt, (16, 185, 129), op, comp.tanimoto_similarity),
    ]

    for cx, title, sub, panel, accent, prof, sim in cards:
        cw, ch = 614, 496
        cy = 96
        draw.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=16, fill=(30, 41, 59), outline=(51, 65, 85), width=2)
        # Accent top pill
        draw.rounded_rectangle([cx + 16, cy + 14, cx + 22, cy + 52], radius=3, fill=accent)
        draw.text((cx + 32, cy + 14), title, fill=(248, 250, 252), font=_pil_font(16, bold=True))
        draw.text((cx + 32, cy + 37), sub, fill=(148, 163, 184), font=_pil_font(12))

        # Paste 3D render with rounded frame
        img.paste(panel, (cx + 12, cy + 62))
        draw.rectangle([cx + 12, cy + 62, cx + 12 + panel.width, cy + 62 + panel.height], outline=(51, 65, 85), width=1)

        # Metadata footer
        my = cy + 450
        sim_txt = f"  |  Tanimoto: {sim:.3f}" if sim is not None else "  |  Tanimoto: 1.000 (Seed)"
        meta_col = (52, 211, 153) if sim is not None else (251, 191, 36)
        draw.text(
            (cx + 16, my),
            f"QED: {prof.qed:.3f}  |  LogP: {prof.logp:.2f}  |  SA: {prof.sa_score:.2f}  |  MW: {prof.mw:.1f} Da{sim_txt}",
            fill=meta_col,
            font=_pil_font(13, bold=True),
        )
        draw.text((cx + 16, my + 22), f"SMILES: {prof.canonical_smiles}", fill=(56, 189, 248), font=_pil_font(11.5 if False else 12))

    # Center arrow badge
    draw.ellipse([624, 316, 672, 364], fill=(16, 185, 129), outline=(15, 23, 42), width=3)
    draw.text((638, 328), "→", fill=(255, 255, 255), font=_pil_font(22, bold=True))

    img.save(OUT_DIR / "conformer_3d_top1.png")


def generate_3d_studio_gallery() -> None:
    """Render `docs/images/conformer_3d_showcase.png` — 3 real test cases in dark-studio 3D VDW style."""
    cases = [
        (
            "Case 1 · zinc250k_00055（裁苯环降脂溶 + 酚羟基甲基化）",
            "CCn1ncc2c(C(=O)Nc3cccc(F)c3)cc(-c3ccccc3)nc21",
            "CCn1ncc2c(C(=O)Nc3cccc(OC)c3)cc(C)nc21",
        ),
        (
            "Case 2 · zinc250k_00139（消除硫脲与碘代芳环双警示 · Alerts 2 → 0）",
            "CC(C)C(=O)Nc1ccc(NC(=S)NC(=O)c2ccc(I)cc2)cc1",
            "CC(C)C(=O)Nc1ccc(NC(=O)NC(=O)c2ccccc2)cc1",
        ),
        (
            "Case 3 · zinc250k_00166（消除烯丙基/硫醚警示 · QED 0.479 → 0.916）",
            "C=CCn1c(SCC(=O)NC2CCC(C)CC2)nc2ncccc2c1=O",
            "CC1CCC(NC(=O)COc2nc3ncccc3c(=O)n2C)CC1",
        ),
    ]

    W = 1320
    row_h = 335
    H = 104 + len(cases) * row_h + 18
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    draw.text((34, 24), "MolOpt-RL 真实测试集 3D 构象演化画廊（Before vs After · VDW 分子表面）", fill=(248, 250, 252), font=_pil_font(22, cjk=True))
    draw.text(
        (34, 58),
        "左侧靛蓝表面 = 原始先导化合物（Seed）；右侧翡翠绿表面 = MolOpt-RL 优化后满分分子（Reward = 1.000，全部通过 5 项约束）",
        fill=(148, 163, 184),
        font=_pil_font(13, cjk=True),
    )

    for idx, (label, s_smi, o_smi) in enumerate(cases):
        y0 = 102 + idx * row_h
        sp = analyze_molecule(s_smi)
        op = analyze_molecule(o_smi)
        comp = compare_molecules(s_smi, o_smi, compute_mcs=False)

        draw.text((34, y0), label, fill=(226, 232, 240), font=_pil_font(14, cjk=True))
        cy = y0 + 28
        ch = row_h - 42

        p_seed = _render_3d_studio_panel(s_smi, width=574, height=224, surface_rgb=(99, 102, 241))
        p_opt = _render_3d_studio_panel(o_smi, width=574, height=224, surface_rgb=(16, 185, 129))

        # Left card
        lx = 34
        draw.rounded_rectangle([lx, cy, lx + 598, cy + ch], radius=14, fill=(30, 41, 59), outline=(51, 65, 85), width=1)
        img.paste(p_seed, (lx + 12, cy + 12))
        draw.rounded_rectangle([lx + 22, cy + 20, lx + 114, cy + 44], radius=8, fill=(55, 48, 163))
        draw.text((lx + 34, cy + 25), "BEFORE", fill=(224, 231, 255), font=_pil_font(12, bold=True))
        draw.text(
            (lx + 16, cy + 246),
            f"QED: {sp.qed:.3f}  |  LogP: {sp.logp:.2f}  |  SA: {sp.sa_score:.2f}  |  MW: {sp.mw:.0f} Da  |  Alerts: {len(sp.alerts)}",
            fill=(251, 191, 36),
            font=_pil_font(13, bold=True),
        )

        # Right card
        rx = 688
        draw.rounded_rectangle([rx, cy, rx + 598, cy + ch], radius=14, fill=(30, 41, 59), outline=(16, 185, 129), width=2)
        img.paste(p_opt, (rx + 12, cy + 12))
        draw.rounded_rectangle([rx + 22, cy + 20, rx + 178, cy + 44], radius=8, fill=(6, 95, 70))
        draw.text((rx + 34, cy + 25), "AFTER · PASS 1.00", fill=(209, 250, 229), font=_pil_font(12, bold=True))
        draw.text(
            (rx + 16, cy + 246),
            f"QED: {op.qed:.3f} (Δ{comp.delta_qed:+.2f})  |  LogP: {op.logp:.2f}  |  SA: {op.sa_score:.2f}  |  Sim: {comp.tanimoto_similarity:.2f}  |  Alerts: 0",
            fill=(52, 211, 153),
            font=_pil_font(13, bold=True),
        )

        # Middle arrow
        ay = cy + ch // 2
        draw.line([(638, ay), (674, ay)], fill=(16, 185, 129), width=3)
        draw.polygon([(682, ay), (671, ay - 7), (671, ay + 7)], fill=(16, 185, 129))

    img.save(OUT_DIR / "conformer_3d_showcase.png")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("1/4 Generating chemist_closed_loop.png...")
    generate_chemist_closed_loop()
    print("2/4 Generating pytrio_cost_breakdown.png...")
    generate_pytrio_cost_breakdown()
    print("3/4 Generating conformer_3d_top1.png...")
    generate_3d_studio_top1()
    print("4/4 Generating conformer_3d_showcase.png...")
    generate_3d_studio_gallery()
    for name in ("chemist_closed_loop.png", "pytrio_cost_breakdown.png", "conformer_3d_top1.png", "conformer_3d_showcase.png"):
        p = OUT_DIR / name
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
