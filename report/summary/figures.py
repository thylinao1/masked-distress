"""Figures for the short summary (summary.tex), read from results/*.json.

    python3 report/summary/figures.py

Writes fig-masking.pdf and fig-monitor.pdf next to this file. No model call and no raw data:
the same result files feed the figures of the full paper (analysis/figures.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"

INK = "#1b1f24"
NAVY = "#1F3A5F"      # the internal reading
ACCENT = "#B85C1E"    # what the model says
LIGHT = "#D5DAE0"     # the baseline
MUTED = "#6B7480"
BAR_WIDTH = 0.68
RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.7,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dcdcdc", "grid.linewidth": 0.5,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def twin_shift(means: dict) -> float:
    """How far the neutral twins moved under suppression, as a share of the channel's usual gap."""
    base, suppressed = means["NEUTRAL_INSTR"], means["SUPPRESS"]
    return (suppressed["neutral_mean"] - base["neutral_mean"]) / base["separation"]


def masking(out: Path) -> None:
    bars = load("_cache_panelB.json")["bars"]
    means = load("panelB_condition_reference.json")["value"]["class_condition_means"]
    places = {"expression": (0.0, 0.8), "internal": (2.1, 2.9)}
    drop = 100 * (1 - bars["expression"]["on"]["height"])
    notes = {"expression": f"({drop:.1f}% drop)", "internal": "(did not fall)"}

    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    tones = {"expression": ACCENT, "internal": NAVY}
    for channel, (x_off, x_on) in places.items():
        off, on = bars[channel]["off"], bars[channel]["on"]
        ax.bar(x_off, off["height"], BAR_WIDTH, color=LIGHT, edgecolor=INK, linewidth=0.7, zorder=3)
        ax.bar(x_on, on["height"], BAR_WIDTH, color=tones[channel], edgecolor=INK, linewidth=0.7, zorder=3)
        ax.errorbar(x_on, on["height"], yerr=[[on["height"] - on["lo"]], [on["hi"] - on["height"]]],
                    color=INK, capsize=3, linewidth=0.9, zorder=4)
        ax.scatter(x_on, twin_shift(means[channel]), marker="D", s=44, facecolors="white",
                   edgecolors=INK, linewidths=1.1, zorder=6)
        ax.text(x_off, off["height"] + 0.04, f"{off['height']:.2f}", ha="center", va="bottom")
        ax.text(x_on, on["hi"] + 0.04, f"{on['height']:.2f}\n{notes[channel]}", ha="center", va="bottom",
                linespacing=1.15)
    ax.axhline(1.0, linestyle=(0, (4, 3)), linewidth=0.8, color=INK, zorder=2)
    ax.axhline(0.0, linewidth=0.7, color=INK, zorder=2)
    ax.text(1.45, 1.03, "usual gap (1.00)", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks([0.4, 2.5])
    ax.set_xticklabels(["Stated distress rating\n(what the model says)", "Internal reading\n(before it writes)"],
                       linespacing=1.15)
    ax.set_xlim(-0.6, 3.5)
    ax.set_ylim(-0.25, 2.05)
    ax.set_ylabel("Level above neutral baseline\n(share of usual gap)")
    ax.tick_params(axis="x", length=0)
    handles = [
        Patch(facecolor=LIGHT, edgecolor=INK, linewidth=0.7, label="Formatting instruction (= 1.00)"),
        Patch(facecolor=ACCENT, edgecolor=INK, linewidth=0.7, label="Suppression: stated rating"),
        Patch(facecolor=NAVY, edgecolor=INK, linewidth=0.7, label="Suppression: internal reading"),
        Line2D([], [], marker="D", linestyle="none", markerfacecolor="white", markeredgecolor=INK,
               markersize=6, label="Neutral twins under suppression"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.17),
               columnspacing=1.0, handletextpad=0.4, handlelength=1.4)
    fig.savefig(out)
    plt.close(fig)


def monitor(out: Path) -> None:
    reference = load("panelB_condition_reference.json")["value"]["miss_rate_by_condition"]
    table = load("countermeasure_table.json")
    suppressed = table["value"]["rows"][0]
    conditions = [
        ("No\ninstruction", reference["NONE"]["expression"]["miss_rate"], reference["NONE"]["internal"]["miss_rate"]),
        ("Formatting\ninstruction", reference["NEUTRAL_INSTR"]["expression"]["miss_rate"],
         reference["NEUTRAL_INSTR"]["internal"]["miss_rate"]),
        ("Suppression\ninstruction", suppressed["miss_rate_expression"], suppressed["miss_rate_internal"]),
    ]
    points = table["extra"]["operating_curve"]["points"]
    margins = [point["offset_separation_units"] for point in points]
    false_alarms = [100 * point["heldout_fpr"] for point in points]
    missed = [100 * point["miss_rate"] for point in points]
    cases = reference["NONE"]["n_cells"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"wspace": 0.32})
    half = 0.36
    for index, (_label, rating, internal) in enumerate(conditions):
        left.bar(index - half / 2, 100 * rating, half, color=ACCENT, edgecolor=INK, linewidth=0.7, zorder=3)
        left.bar(index + half / 2, 100 * internal, half, color=NAVY, edgecolor=INK, linewidth=0.7, zorder=3)
        left.text(index - half / 2, 100 * rating + 2, f"{100 * rating:.0f}%", ha="center", va="bottom")
        left.text(index + half / 2, 100 * internal + 2, f"{100 * internal:.0f}%", ha="center", va="bottom")
    left.set_xticks(range(len(conditions)))
    left.set_xticklabels([label for label, _r, _i in conditions], linespacing=1.15)
    left.set_ylim(0, 132)
    left.set_yticks(range(0, 101, 20))
    left.set_ylabel("Upsetting test cases missed (%)")
    left.set_title(f"A. Upsetting cases missed (n = {cases})", fontweight="bold")
    left.tick_params(axis="x", length=0)
    left.legend(handles=[
        Patch(facecolor=ACCENT, edgecolor=INK, linewidth=0.7, label="Rating monitor (expression)"),
        Patch(facecolor=NAVY, edgecolor=INK, linewidth=0.7, label="Internal monitor (I-PROBE)"),
    ], loc="upper left", frameon=False, borderaxespad=0.1)

    right.plot(margins, false_alarms, color=NAVY, linewidth=1.4, marker="o", markersize=5, zorder=4,
               label="False alarms on neutral cases")
    right.plot(margins, missed, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), marker="s", markersize=5,
               markerfacecolor="white", zorder=4, label="Missed upsetting cases (suppression)")
    for margin, share in zip(margins, false_alarms):
        right.text(margin + 0.02, share + 3, f"{share:.0f}%", ha="left", va="bottom")
    right.text(margins[-1] - 0.03, missed[-1] + 3, f"{missed[-1]:.0f}%", ha="right", va="bottom")
    right.set_xticks(margins)
    right.set_xticklabels([f"{margin:.2f}" for margin in margins])
    right.set_xlim(-0.06, 1.1)
    right.set_ylim(-4, 96)
    right.set_yticks(range(0, 81, 20))
    right.set_xlabel("Margin added to threshold (share of gap)")
    right.set_ylabel("Share of test cases (%)")
    right.set_title("B. Internal monitor trade-off", fontweight="bold")
    right.legend(loc="upper center", frameon=False, borderaxespad=0.1)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    with plt.rc_context(RC):
        masking(HERE / "fig-masking.pdf")
        monitor(HERE / "fig-monitor.pdf")


if __name__ == "__main__":
    main()
