"""Test-set learning curves and fixed reference levels at the common sweep budget."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .bb_io import read


def plot(root):
    f = read(root / "freeze.json")
    curve = pd.read_csv(root / "learning_curve.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    colors = {
        "fixed": "#707575",
        "time": "#a67329",
        "smooth4": "#00689c",
        "smooth9": "#53a6b5",
        "add4_additive": "#ad5273",
        "add9_additive": "#e09ab0",
    }
    fields = ("test_pct", "test_invalid_pct", "test_mean_iter")
    for fam, color in colors.items():
        g = curve[curve.family == fam].sort_values("n")
        label = fam.replace("_additive", "")
        for ax, col in zip(axes, fields):
            primary = fam == f["primary"]
            ax.plot(
                g.n,
                g[col],
                marker="o" if primary else ".",
                ms=5 if primary else 3.5,
                label=label + (" (selected)" if primary else ""),
                lw=2.2 if primary else 1.0,
                color=color,
                zorder=5 if primary else 2,
            )
    refs = pd.read_csv(root / "test_metrics.csv").set_index("model")
    ref_rows = [
        (refs.loc[f["ref"]], f["ref"], "#525252", "--"),
        (refs.loc["tempo"], "TEMPO", "#20394d", ":"),
    ]
    cap = root / "wills_capped_test.csv"
    if cap.exists():
        extra = pd.read_csv(cap).set_index("model")
        ref_rows.append((extra.loc["wills_capped"], "Wills capped", "#755397", "-."))
    for ax, col, ylabel in zip(
        axes,
        ("fail_pct", "invalid_pct", "mean_iter"),
        ("Block decoding failure (%)", "No valid correction (%)", "Mean BP sweeps"),
    ):
        for row, label, color, style in ref_rows:
            ax.axhline(row[col], ls=style, color=color, linewidth=1.15, label=label)
        ax.set_xscale("log", base=2)
        sizes = sorted(curve.n.unique())
        labels = [
            f"{n // 1024}k" if n >= 1024 and n % 1024 == 0 else str(n) for n in sizes
        ]
        ax.set_xticks(sizes, labels, rotation=25 if len(sizes) > 5 else 0)
        ax.set_xlabel("Training shots")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(root / "learning_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
