"""Offline visualization showcase for MolOpt-Agent (zero remote API required).

Demonstrates a realistic 3-step medicinal chemistry lead optimization trajectory
using our RDKit chemistry engine and generates:
1. `outputs/demo/evolution_strip.png` — MCS-aligned 2D molecule evolution with edited functional groups highlighted
2. `outputs/demo/qed_sa_pareto.png` — Multi-molecule QED vs SA Score migration plot
3. `outputs/demo/comparison_3d.html` — Interactive 3D conformer comparison (ETKDGv3 + 3Dmol.js)

Run:
    uv run python demo_visualize.py
"""

from __future__ import annotations

from pathlib import Path

from molopt.chemistry import analyze_molecule, compare_molecules
from molopt.data import MolOptTask
from molopt.reward import compute_reward
from molopt.visualize import (
    export_3d_comparison_html,
    render_evolution_strip,
    render_qed_sa_pareto,
)


def main() -> None:
    out_dir = Path("outputs/demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Realistic 3-round lead optimization of a lipophilic nitro-benzanilide lead:
    # Seed:     hexoxy + nitro alert -> high LogP, low QED, Brenk nitro alert
    # Round 1:  replace toxic nitro with fluoro -> alert removed, QED rises, LogP still high
    # Round 2:  shorten hexoxy chain to ethoxy -> LogP drops into sweet spot, QED rises further
    # Round 3:  methoxy + fluoro bioisosteric tuning -> QED > 0.85, SA < 2.0, Tanimoto > 0.45, 0 alerts!
    stages = [
        ("Seed (Lead)", "CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1"),
        ("Round 1 (Remove Nitro Alert)", "CCCCCCOc1ccc(C(=O)Nc2ccc(F)cc2)cc1"),
        ("Round 2 (Trim Lipophilic Tail)", "CCOc1ccc(C(=O)Nc2ccc(F)cc2)cc1"),
        ("Round 3 (Final Tuned)", "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"),
    ]

    seed_smiles = stages[0][1]
    seed_prof = analyze_molecule(seed_smiles)
    assert seed_prof.valid and seed_prof.qed is not None and seed_prof.logp is not None
    assert seed_prof.sa_score is not None and seed_prof.mw is not None

    task = MolOptTask(
        task_id="demo_nitro_benzanilide",
        seed_smiles=seed_prof.canonical_smiles or seed_smiles,
        seed_qed=seed_prof.qed,
        seed_logp=seed_prof.logp,
        seed_sa=seed_prof.sa_score,
        seed_mw=seed_prof.mw,
        seed_alerts=seed_prof.alerts,
    )

    snapshots = []
    for label, smi in stages:
        prof = analyze_molecule(smi)
        comp = compare_molecules(seed_smiles, smi, compute_mcs=False)
        rb = compute_reward(task, f"<answer>{smi}</answer>")
        snapshots.append(
            {
                "stage": label,
                "smiles": prof.canonical_smiles,
                "qed": prof.qed,
                "logp": prof.logp,
                "sa_score": prof.sa_score,
                "tanimoto": comp.tanimoto_similarity,
                "alerts": list(prof.alerts),
            }
        )
        print(
            f"{label:32s} | QED={prof.qed:.3f} | LogP={prof.logp:.2f} | "
            f"SA={prof.sa_score:.2f} | Sim={comp.tanimoto_similarity:.3f} | "
            f"Alerts={len(prof.alerts)} | Reward={rb.reward:+.3f} ({rb.reason})"
        )

    evo_path = out_dir / "evolution_strip.png"
    render_evolution_strip(
        snapshots,
        output_path=evo_path,
        title="MolOpt-Agent Showcase: Iterative Medicinal Chemistry Optimization",
    )

    # Sample Pareto migration across 5 classic medicinal chemistry lead edits
    demo_pairs_smiles = [
        ("CCCCCCOc1ccc(C(=O)Nc2ccc([N+](=O)[O-])cc2)cc1", "COc1ccc(C(=O)Nc2ccc(F)cc2)cc1"),
        ("O=C(Nc1ccc(Cl)c(Cl)c1)c1ccc(OCCCCCC)cc1", "O=C(Nc1ccc(Cl)cc1)c1ccc(OC)cc1"),
        ("O=[N+]([O-])c1ccc(Oc2ccc(C(=O)NCCCC)cc2)cc1", "Fc1ccc(Oc2ccc(C(=O)NCC)cc2)cc1"),
        ("Brc1ccc(C(=O)Nc2ccc(Br)cc2)cc1", "Fc1ccc(C(=O)Nc2ccc(C)cc2)cc1"),
        ("CCCCOc1ccc(C(=O)Nc2ccc(C(=O)OCCC)cc2)cc1", "COc1ccc(C(=O)Nc2ccc(C(=O)OC)cc2)cc1"),
    ]
    pareto_pairs = []
    for s_smi, o_smi in demo_pairs_smiles:
        sp = analyze_molecule(s_smi)
        op = analyze_molecule(o_smi)
        if sp.valid and op.valid:
            assert sp.qed and sp.sa_score and op.qed and op.sa_score and op.logp is not None
            comp = compare_molecules(s_smi, o_smi, compute_mcs=False)
            ok = (
                op.qed >= 0.80
                and op.sa_score <= 3.5
                and (1.0 <= op.logp <= 3.5)
                and len(op.alerts) == 0
                and (comp.tanimoto_similarity or 0.0) >= 0.40
            )
            pareto_pairs.append(
                {
                    "seed_qed": sp.qed,
                    "seed_sa": sp.sa_score,
                    "opt_qed": op.qed,
                    "opt_sa": op.sa_score,
                    "strict_success": ok,
                }
            )

    pareto_path = out_dir / "qed_sa_pareto.png"
    render_qed_sa_pareto(pareto_pairs, output_path=pareto_path)

    html_path = out_dir / "comparison_3d.html"
    export_3d_comparison_html(seed_smiles, stages[-1][1], output_path=html_path)

    print("\nGenerated showcase artifacts:")
    print(f"  - 2D Evolution Strip : {evo_path}")
    print(f"  - QED-SA Pareto Plot : {pareto_path}")
    print(f"  - 3D Interactive HTML: {html_path}")


if __name__ == "__main__":
    main()
