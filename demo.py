# demo.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from pipeline import DeceptionAnalysisPipeline
from utils.report_generator import generate_readable_report
from utils.pdf_report import generate_pdf_report

def run_demo():
    print("\n" + "=" * 70)
    print("  MULTIMODAL BEHAVIORAL DECEPTION ANALYSIS SYSTEM")
    print("  Analyzing: transcripts/sample_interview.txt")
    print("=" * 70 + "\n")

    # initialize and run
    pipeline = DeceptionAnalysisPipeline()
    report   = pipeline.analyze("transcripts/sample_interview.txt")

    # print to console
    pipeline.print_report(report)

    # save JSON
    pipeline.save_report(report, "outputs/deception_report.json")
    #generate_readable_report(report, "outputs/analysis_report.txt")
    generate_pdf_report(report, "outputs/analysis_report.pdf")

    # generate visualization
    generate_timeline_plot(report)

def generate_timeline_plot(report: dict):
    """Generate and save a timeline visualization."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skipping plot.")
        return

    turns      = [t["turn"] for t in report["timeline"]]
    risk       = [t["deception_risk"] for t in report["timeline"]]
    qtypes     = [t["question_type"] for t in report["timeline"]]

    # extract individual signals from top_signals
    def get_signal(turn_data, signal_name):
        for s in turn_data["top_signals"]:
            if signal_name in s["signal"]:
                return s["value"]
        return 0.0

    evasion    = [get_signal(t, "evasion")     for t in report["timeline"]]
    manip      = [get_signal(t, "manipulation") for t in report["timeline"]]
    drift      = [get_signal(t, "topic drift")  for t in report["timeline"]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8),
                                    gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(
        f"Deception Analysis — Overall Risk: "
        f"{report['overall_risk']:.3f} [{report['risk_level']}]",
        fontsize=13, fontweight="bold"
    )

    # ── Top plot: signal lines ────────────────────────────────
    ax1.plot(turns, risk,    "o-", color="#E24B4A", linewidth=2.5,
             markersize=7, label="Deception Risk", zorder=5)
    ax1.plot(turns, evasion, "s--", color="#378ADD", linewidth=1.5,
             markersize=5, label="Evasion", alpha=0.8)
    ax1.plot(turns, manip,   "^--", color="#EF9F27", linewidth=1.5,
             markersize=5, label="Manipulation", alpha=0.8)
    ax1.plot(turns, drift,   "D--", color="#9B59B6", linewidth=1.5,
             markersize=5, label="Topic Drift", alpha=0.8)

    # threshold line
    ax1.axhline(y=0.35, color="#E24B4A", linewidth=0.8,
                linestyle=":", alpha=0.6, label="Moderate threshold")

    # shade MODERATE+ risk turns
    for t in report["timeline"]:
        if t["deception_risk"] >= 0.35:
            ax1.axvspan(t["turn"] - 0.4, t["turn"] + 0.4,
                        alpha=0.08, color="#E24B4A")

    ax1.set_ylim(0, 1.0)
    ax1.set_xlim(0.5, len(turns) + 0.5)
    ax1.set_ylabel("Signal Score", fontsize=11)
    ax1.set_xticks(turns)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Signal Evolution Across Turns", fontsize=11)

    # ── Bottom plot: question types ───────────────────────────
    type_colors = {
        "financial"  : "#E24B4A",
        "accusatory" : "#C0392B",
        "relational" : "#EF9F27",
        "identity"   : "#378ADD",
        "temporal"   : "#27AE60",
        "closing"    : "#9B59B6",
        "general"    : "#95A5A6"
    }

    for i, (turn, qtype) in enumerate(zip(turns, qtypes)):
        color = type_colors.get(qtype, "#95A5A6")
        ax2.bar(turn, 1, color=color, alpha=0.85, width=0.7)
        ax2.text(turn, 0.5, qtype[:3].upper(),
                ha="center", va="center",
                fontsize=7, color="white", fontweight="bold")

    ax2.set_xlim(0.5, len(turns) + 0.5)
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("Turn Number", fontsize=11)
    ax2.set_yticks([])
    ax2.set_xticks(turns)
    ax2.set_title("Question Types", fontsize=10)

    # legend for question types
    patches = [
        mpatches.Patch(color=c, label=t)
        for t, c in type_colors.items()
        if t in qtypes
    ]
    ax2.legend(handles=patches, loc="upper right",
               fontsize=7, ncol=3)

    plt.tight_layout()

    os.makedirs("outputs", exist_ok=True)
    save_path = "outputs/signal_timeline.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Timeline plot saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    run_demo()