"""High-impact scientific visualizations for MolOpt-Agent & SwanLab.

Generates:
1. 2D Molecular Evolution Strip (`Seed -> Round 1 -> Round 2 -> Final`) with MCS-aligned
   orientation and color-highlighted modified functional groups.
2. QED vs SA Score Pareto Migration Plot showing Seed -> Optimized arrows moving into
   the target medicinal-chemistry sweet spot.
3. Base vs RL Evaluation Comparison Bar Chart.
4. Interactive 3D Side-by-Side Conformer Comparison HTML (RDKit ETKDGv3 + 3Dmol.js).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

from molopt.chemistry import analyze_molecule, find_modified_atom_and_bond_indices


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp sans-serif system font if available, else default bitmap font."""
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _render_single_mol_png(
    mol: Chem.Mol,
    *,
    width: int = 340,
    height: int = 250,
    highlight_atoms: list[int] | None = None,
    highlight_bonds: list[int] | None = None,
    highlight_rgb: tuple[float, float, float] = (0.16, 0.72, 0.48),
) -> Image.Image:
    """Render one 2D molecule via RDKit Cairo with optional functional-group highlighting."""
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 2.0
    opts.padding = 0.08
    opts.addStereoAnnotation = True

    atom_colors = {idx: highlight_rgb for idx in (highlight_atoms or [])}
    bond_colors = {idx: highlight_rgb for idx in (highlight_bonds or [])}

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


def _align_to_seed_mcs(seed_mol: Chem.Mol, cand_mol: Chem.Mol) -> Chem.Mol:
    """Align candidate 2D coordinates to the seed scaffold MCS for visual continuity."""
    mol_copy = Chem.Mol(cand_mol)
    try:
        mcs = rdFMCS.FindMCS(
            [seed_mol, mol_copy],
            timeout=1,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
        )
        if mcs.smartsString and mcs.numAtoms >= 4:
            mcs_mol = Chem.MolFromSmarts(mcs.smartsString)
            if mcs_mol is not None:
                seed_match = seed_mol.GetSubstructMatch(mcs_mol)
                if seed_match:
                    # Project seed 2D coordinates onto MCS template
                    template = Chem.Mol(mcs_mol)
                    conf = Chem.Conformer(template.GetNumAtoms())
                    seed_conf = seed_mol.GetConformer()
                    for t_idx, s_idx in enumerate(seed_match):
                        conf.SetAtomPosition(t_idx, seed_conf.GetAtomPosition(s_idx))
                    template.AddConformer(conf, assignId=True)
                    rdDepictor.GenerateDepictionMatching2DStructure(mol_copy, template)
                    return mol_copy
    except Exception:  # noqa: BLE001
        pass
    rdDepictor.Compute2DCoords(mol_copy)
    return mol_copy


def render_evolution_strip(
    snapshots: list[dict[str, Any]],
    output_path: str | Path | None = None,
    *,
    title: str = "MolOpt-Agent Multi-Turn Molecular Optimization Trajectory",
    target_qed: float = 0.80,
    min_tanimoto: float = 0.40,
    logp_range: tuple[float, float] = (1.0, 3.5),
    max_sa: float = 3.5,
) -> Image.Image:
    """Render a publication-ready horizontal evolution strip (Seed -> Rounds -> Final).

    Newly edited atoms/bonds relative to Seed are highlighted in emerald green (or
    coral if constraints are not yet met) with MCS-aligned 2D coordinates.
    """
    if not snapshots:
        raise ValueError("snapshots must contain at least the seed molecule.")

    card_w, card_h = 350, 395
    mol_w, mol_h = 326, 225
    arrow_w = 46
    pad_x, pad_top, pad_bottom = 28, 72, 24

    n = len(snapshots)
    canvas_w = pad_x * 2 + n * card_w + max(0, n - 1) * arrow_w
    canvas_h = pad_top + card_h + pad_bottom

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)

    font_title = _load_font(22, bold=True)
    font_sub = _load_font(13, bold=False)
    font_stage = _load_font(16, bold=True)
    font_metric = _load_font(13, bold=False)
    font_metric_bold = _load_font(13, bold=True)

    # Header
    draw.text((pad_x, 18), title, fill=(15, 23, 42), font=font_title)
    draw.text(
        (pad_x, 46),
        f"Targets: QED >= {target_qed:.2f}  |  Tanimoto >= {min_tanimoto:.2f}  |  "
        f"LogP in [{logp_range[0]:.1f}, {logp_range[1]:.1f}]  |  SA <= {max_sa:.1f}  |  "
        "Highlighted atoms/bonds = edits vs Seed",
        fill=(71, 85, 105),
        font=font_sub,
    )

    seed_mol = Chem.MolFromSmiles(snapshots[0]["smiles"])
    if seed_mol is not None:
        rdDepictor.Compute2DCoords(seed_mol)

    for idx, snap in enumerate(snapshots):
        x0 = pad_x + idx * (card_w + arrow_w)
        y0 = pad_top
        x1 = x0 + card_w
        y1 = y0 + card_h

        smiles = str(snap["smiles"])
        stage = str(snap.get("stage", f"Step {idx}"))
        qed = snap.get("qed")
        logp = snap.get("logp")
        sa = snap.get("sa_score")
        sim = snap.get("tanimoto")
        alerts = snap.get("alerts") or []

        # Backfill missing metrics if caller passed minimal snapshot dicts
        if qed is None or logp is None or sa is None:
            prof = analyze_molecule(smiles)
            if prof.valid:
                qed = prof.qed
                logp = prof.logp
                sa = prof.sa_score
                alerts = list(prof.alerts)

        is_seed = idx == 0
        all_ok = (
            (not is_seed)
            and (qed is not None and qed >= target_qed)
            and (sim is not None and sim >= min_tanimoto)
            and (logp is not None and logp_range[0] <= logp <= logp_range[1])
            and (sa is not None and sa <= max_sa)
            and len(alerts) == 0
        )

        border_color = (16, 185, 129) if all_ok else ((99, 102, 241) if is_seed else (203, 213, 225))
        header_bg = (236, 253, 245) if all_ok else ((238, 242, 255) if is_seed else (241, 245, 249))

        # Card body
        draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(255, 255, 255), outline=border_color, width=2)
        draw.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y0 + 40], radius=12, fill=header_bg)
        draw.text((x0 + 14, y0 + 11), stage, fill=(15, 23, 42), font=font_stage)

        if all_ok:
            badge_text = "PASS"
            draw.rounded_rectangle([x1 - 64, y0 + 9, x1 - 12, y0 + 31], radius=8, fill=(16, 185, 129))
            draw.text((x1 - 54, y0 + 13), badge_text, fill=(255, 255, 255), font=font_metric_bold)
        elif is_seed:
            draw.rounded_rectangle([x1 - 64, y0 + 9, x1 - 12, y0 + 31], radius=8, fill=(99, 102, 241))
            draw.text((x1 - 55, y0 + 13), "SEED", fill=(255, 255, 255), font=font_metric_bold)

        # Render 2D molecule image
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            if is_seed or seed_mol is None:
                rdDepictor.Compute2DCoords(mol)
                h_atoms, h_bonds = [], []
                rgb = (0.2, 0.5, 0.9)
            else:
                mol = _align_to_seed_mcs(seed_mol, mol)
                h_atoms, h_bonds = find_modified_atom_and_bond_indices(seed_mol, mol)
                rgb = (0.12, 0.72, 0.48) if all_ok else (0.94, 0.42, 0.25)
            mol_img = _render_single_mol_png(
                mol,
                width=mol_w,
                height=mol_h,
                highlight_atoms=h_atoms,
                highlight_bonds=h_bonds,
                highlight_rgb=rgb,
            )
            canvas.paste(mol_img, (x0 + 12, y0 + 46), mol_img)

        # Divider
        div_y = y0 + 276
        draw.line([(x0 + 12, div_y), (x1 - 12, div_y)], fill=(226, 232, 240), width=1)

        # Metrics block
        def _metric_color(ok: bool) -> tuple[int, int, int]:
            return (5, 150, 105) if ok else (180, 83, 9)

        y_m1 = div_y + 10
        y_m2 = div_y + 34
        y_m3 = div_y + 58
        y_smi = div_y + 84

        qed_str = f"QED: {qed:.3f}" if qed is not None else "QED: -"
        logp_str = f"LogP: {logp:.2f}" if logp is not None else "LogP: -"
        sa_str = f"SA: {sa:.2f}" if sa is not None else "SA: -"
        sim_str = f"Tanimoto: {sim:.3f}" if sim is not None else "Tanimoto: -"
        alert_str = f"Alerts: {len(alerts)} ({alerts[0][:18]})" if alerts else "Alerts: 0 (Clean)"

        draw.text(
            (x0 + 16, y_m1),
            qed_str,
            fill=_metric_color(qed is not None and qed >= target_qed),
            font=font_metric_bold,
        )
        draw.text(
            (x0 + 175, y_m1),
            logp_str,
            fill=_metric_color(logp is not None and logp_range[0] <= logp <= logp_range[1]),
            font=font_metric_bold,
        )
        draw.text(
            (x0 + 16, y_m2),
            sa_str,
            fill=_metric_color(sa is not None and sa <= max_sa),
            font=font_metric_bold,
        )
        draw.text(
            (x0 + 175, y_m2),
            sim_str,
            fill=_metric_color(sim is not None and sim >= min_tanimoto),
            font=font_metric_bold,
        )
        draw.text(
            (x0 + 16, y_m3),
            alert_str,
            fill=_metric_color(len(alerts) == 0),
            font=font_metric,
        )

        # Truncated SMILES footer
        smi_preview = smiles if len(smiles) <= 42 else smiles[:39] + "..."
        draw.text((x0 + 16, y_smi), smi_preview, fill=(100, 116, 139), font=_load_font(11))

        # Arrow to next card
        if idx < n - 1:
            ax0 = x1 + 8
            ax1 = x1 + arrow_w - 8
            ay = y0 + card_h // 2
            draw.line([(ax0, ay), (ax1 - 6, ay)], fill=(100, 116, 139), width=3)
            draw.polygon([(ax1, ay), (ax1 - 10, ay - 7), (ax1 - 10, ay + 7)], fill=(100, 116, 139))

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(target)

    return canvas


def render_qed_sa_pareto(
    pairs: list[dict[str, float]],
    output_path: str | Path | None = None,
    *,
    title: str = "Lead Optimization Migration: Seed -> Optimized (QED vs SA Score)",
    target_qed: float = 0.80,
    max_sa: float = 3.5,
) -> Image.Image:
    """Plot Seed -> Optimized migration vectors in (SA Score, QED) space.

    Each item in `pairs` should have keys: `seed_qed`, `seed_sa`, `opt_qed`, `opt_sa`,
    and optional `strict_success` (bool).
    """
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    # Sweet spot shaded region: SA <= max_sa and QED >= target_qed
    sweet = patches.Rectangle(
        (1.0, target_qed),
        max_sa - 1.0,
        1.02 - target_qed,
        linewidth=1.5,
        edgecolor="#10B981",
        facecolor="#D1FAE5",
        alpha=0.45,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(sweet)
    ax.text(
        max_sa - 0.08,
        0.99,
        f"Drug-Like Sweet Spot\n(QED >= {target_qed:.2f}, SA <= {max_sa:.1f})",
        color="#047857",
        fontsize=9.5,
        fontweight="bold",
        ha="right",
        va="top",
        zorder=2,
    )

    seed_sa = [p["seed_sa"] for p in pairs]
    seed_qed = [p["seed_qed"] for p in pairs]
    opt_sa = [p["opt_sa"] for p in pairs]
    opt_qed = [p["opt_qed"] for p in pairs]
    success_flags = [bool(p.get("strict_success", False)) for p in pairs]

    # Arrows
    for s_x, s_y, o_x, o_y, ok in zip(seed_sa, seed_qed, opt_sa, opt_qed, success_flags, strict=True):
        ax.annotate(
            "",
            xy=(o_x, o_y),
            xytext=(s_x, s_y),
            arrowprops={
                "arrowstyle": "->",
                "color": "#10B981" if ok else "#94A3B8",
                "lw": 1.3,
                "alpha": 0.7,
            },
            zorder=3,
        )

    ax.scatter(seed_sa, seed_qed, s=55, c="#6366F1", alpha=0.85, edgecolors="white", linewidth=0.8, label="Seed Lead", zorder=4)
    opt_colors = ["#059669" if ok else "#F59E0B" for ok in success_flags]
    ax.scatter(opt_sa, opt_qed, s=70, c=opt_colors, marker="D", alpha=0.92, edgecolors="white", linewidth=0.8, label="Optimized (Green=Pass, Amber=Partial)", zorder=5)

    ax.axhline(target_qed, color="#10B981", linestyle=":", linewidth=1.2)
    ax.axvline(max_sa, color="#10B981", linestyle=":", linewidth=1.2)

    all_sa = seed_sa + opt_sa + [max_sa + 0.5]
    ax.set_xlim(1.0, max(5.5, max(all_sa) + 0.4))
    ax.set_ylim(0.15, 1.02)
    ax.set_xlabel("Synthetic Accessibility Score (SA, lower is easier)", fontsize=11, color="#1E293B")
    ax.set_ylabel("Quantitative Estimate of Drug-likeness (QED, higher is better)", fontsize=11, color="#1E293B")
    ax.set_title(title, fontsize=12.5, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        img.save(target)
    return img


def render_eval_comparison_chart(
    summaries: dict[str, dict[str, float]],
    output_path: str | Path,
    *,
    title: str = "MolOpt-Agent Evaluation: Base vs RL Policy",
) -> Image.Image:
    """Plot side-by-side grouped bars comparing evaluation runs."""
    metrics = [
        ("smiles_valid_rate", "Valid SMILES"),
        ("mean_qed", "Mean QED"),
        ("mean_tanimoto", "Mean Tanimoto"),
        ("strict_success_rate", "Strict Pass Rate"),
        ("mean_reward", "Mean Reward"),
    ]
    labels = list(summaries.keys())
    x_positions = list(range(len(metrics)))
    bar_w = 0.72 / max(len(labels), 1)
    palette = ["#94A3B8", "#6366F1", "#10B981", "#F59E0B"]

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    for i, run_name in enumerate(labels):
        vals = [float(summaries[run_name].get(k, 0.0)) for k, _ in metrics]
        offsets = [x + (i - (len(labels) - 1) / 2.0) * bar_w for x in x_positions]
        bars = ax.bar(offsets, vals, width=bar_w * 0.92, label=run_name, color=palette[i % len(palette)], zorder=3)
        for bar, val in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(val, 0.0) + 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#1E293B",
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=10.5, color="#1E293B")
    ax.set_ylim(min(-0.2, min(float(v) for s in summaries.values() for v in s.values()) - 0.1), 1.12)
    ax.axhline(0.0, color="#64748B", linewidth=0.8)
    ax.set_title(title, fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#CBD5E1", zorder=0)
    ax.legend(frameon=True, facecolor="white", fontsize=9.5)

    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="png", dpi=160)
    plt.close(fig)
    return Image.open(target).convert("RGB")


def _smiles_to_3d_sdf(smiles: str) -> str:
    """Generate an ETKDGv3 + MMFF94-minimized 3D SDF block for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for 3D generation: {smiles}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        AllChem.EmbedMolecule(mol_h, randomSeed=42)
    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    except Exception:  # noqa: BLE001
        pass
    return Chem.MolToMolBlock(mol_h)


def export_3d_comparison_html(
    seed_smiles: str,
    opt_smiles: str,
    output_path: str | Path,
    *,
    title: str = "MolOpt-Agent 3D Molecular Conformer Comparison",
) -> Path:
    """Export a standalone interactive 3Dmol.js HTML page comparing Seed vs Optimized 3D conformers."""
    seed_prof = analyze_molecule(seed_smiles)
    opt_prof = analyze_molecule(opt_smiles)
    seed_sdf = _smiles_to_3d_sdf(seed_smiles)
    opt_sdf = _smiles_to_3d_sdf(opt_smiles)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
    h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
    p.sub {{ color: #94a3b8; margin: 0 0 20px 0; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; max-width: 1200px; }}
    .card {{ background: #1e293b; border-radius: 14px; padding: 16px; border: 1px solid #334155; }}
    .viewer {{ width: 100%; height: 420px; position: relative; border-radius: 10px; overflow: hidden; background: #0b1120; }}
    .meta {{ margin-top: 12px; font-size: 13px; color: #cbd5e1; line-height: 1.6; }}
    code {{ color: #38bdf8; word-break: break-all; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class="sub">Drag to rotate, scroll to zoom. Generated with RDKit ETKDGv3 + MMFF94 force field.</p>
  <div class="grid">
    <div class="card">
      <h3>Before: Seed Lead Compound</h3>
      <div id="viewer-seed" class="viewer"></div>
      <div class="meta">
        <b>QED:</b> {seed_prof.qed} | <b>LogP:</b> {seed_prof.logp} | <b>SA:</b> {seed_prof.sa_score} | <b>Alerts:</b> {len(seed_prof.alerts)}<br/>
        <code>{seed_prof.canonical_smiles}</code>
      </div>
    </div>
    <div class="card">
      <h3>After: MolOpt-Agent Optimized Molecule</h3>
      <div id="viewer-opt" class="viewer"></div>
      <div class="meta">
        <b>QED:</b> {opt_prof.qed} | <b>LogP:</b> {opt_prof.logp} | <b>SA:</b> {opt_prof.sa_score} | <b>Alerts:</b> {len(opt_prof.alerts)}<br/>
        <code>{opt_prof.canonical_smiles}</code>
      </div>
    </div>
  </div>
  <script>
    const seedSdf = {json.dumps(seed_sdf)};
    const optSdf = {json.dumps(opt_sdf)};
    function initViewer(id, sdf, surfaceColor) {{
      const v = $3Dmol.createViewer(id, {{ backgroundColor: '#0b1120' }});
      v.addModel(sdf, 'sdf');
      v.setStyle({{}}, {{ stick: {{ radius: 0.16 }}, sphere: {{ scale: 0.28 }} }});
      v.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.22, color: surfaceColor }});
      v.zoomTo();
      v.render();
    }}
    initViewer('viewer-seed', seedSdf, '#6366f1');
    initViewer('viewer-opt', optSdf, '#10b981');
  </script>
</body>
</html>
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target


def export_3d_docking_complex_html(
    receptor_pdb_path: str | Path,
    seed_smiles: str,
    seed_pose_pdbqt: str,
    seed_affinity: float | None,
    opt_smiles: str,
    opt_pose_pdbqt: str,
    opt_affinity: float | None,
    output_path: str | Path,
    *,
    target_name: str = "EGFR Kinase (PDB: 1M17)",
    title: str = "MolOpt-Agent 3D Protein-Ligand Docking Comparison",
) -> Path:
    """Export an interactive 3Dmol.js HTML showing real protein pocket + docked Seed vs Optimized poses."""
    receptor_pdb = Path(receptor_pdb_path).read_text(encoding="utf-8")
    seed_prof = analyze_molecule(seed_smiles)
    opt_prof = analyze_molecule(opt_smiles)
    seed_aff_str = f"{seed_affinity:.2f} kcal/mol" if seed_affinity is not None else "N/A"
    opt_aff_str = f"{opt_affinity:.2f} kcal/mol" if opt_affinity is not None else "N/A"
    delta_str = (
        f"{opt_affinity - seed_affinity:+.2f} kcal/mol"
        if (seed_affinity is not None and opt_affinity is not None)
        else "N/A"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
    h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
    p.sub {{ color: #94a3b8; margin: 0 0 20px 0; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; max-width: 1280px; }}
    .card {{ background: #1e293b; border-radius: 14px; padding: 16px; border: 1px solid #334155; }}
    .viewer {{ width: 100%; height: 460px; position: relative; border-radius: 10px; overflow: hidden; background: #0b1120; }}
    .meta {{ margin-top: 12px; font-size: 13px; color: #cbd5e1; line-height: 1.65; }}
    .good {{ color: #34d399; font-weight: 700; }}
    code {{ color: #38bdf8; word-break: break-all; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class="sub">Target: <b>{target_name}</b> | Binding Delta: <span class="good">{delta_str}</span> | Drag to rotate, scroll to zoom into the ATP binding pocket.</p>
  <div class="grid">
    <div class="card">
      <h3>Before: Seed Docked Pose ({seed_aff_str})</h3>
      <div id="viewer-seed" class="viewer"></div>
      <div class="meta">
        <b>Vina Affinity:</b> {seed_aff_str} | <b>QED:</b> {seed_prof.qed} | <b>MW:</b> {seed_prof.mw} Da | <b>SA:</b> {seed_prof.sa_score}<br/>
        <code>{seed_prof.canonical_smiles}</code>
      </div>
    </div>
    <div class="card">
      <h3>After: RL-Optimized Docked Pose (<span class="good">{opt_aff_str}</span>)</h3>
      <div id="viewer-opt" class="viewer"></div>
      <div class="meta">
        <b>Vina Affinity:</b> <span class="good">{opt_aff_str}</span> | <b>QED:</b> {opt_prof.qed} | <b>MW:</b> {opt_prof.mw} Da | <b>SA:</b> {opt_prof.sa_score}<br/>
        <code>{opt_prof.canonical_smiles}</code>
      </div>
    </div>
  </div>
  <script>
    const receptorPdb = {json.dumps(receptor_pdb)};
    const seedPose = {json.dumps(seed_pose_pdbqt)};
    const optPose = {json.dumps(opt_pose_pdbqt)};
    function initComplex(id, ligandPdbqt, ligColor) {{
      const v = $3Dmol.createViewer(id, {{ backgroundColor: '#0b1120' }});
      const rec = v.addModel(receptorPdb, 'pdb');
      rec.setStyle({{}}, {{ cartoon: {{ color: '#64748b', opacity: 0.78 }} }});
      const lig = v.addModel(ligandPdbqt, 'pdbqt');
      lig.setStyle({{}}, {{ stick: {{ radius: 0.22, colorscheme: ligColor }}, sphere: {{ scale: 0.26, colorscheme: ligColor }} }});
      v.addSurface($3Dmol.SurfaceType.VDW, {{ opacity: 0.18, color: '#94a3b8' }}, {{ model: rec, within: {{ distance: 6.0, sel: {{ model: lig }} }} }});
      v.zoomTo({{ model: lig }}, 800);
      v.zoom(0.72);
      v.render();
    }}
    initComplex('viewer-seed', seedPose, 'default');
    initComplex('viewer-opt', optPose, 'greenCarbon');
  </script>
</body>
</html>
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html, encoding="utf-8")
    return target
