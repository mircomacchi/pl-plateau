"""Figures for the README: python -m pl_plateau.figure"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
NAVY = "#1F4E79"
plt.rcParams.update(
    {
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.xmargin": 0.05,
    }
)


def number(ax, x, y, offset=(0, 8), **style):
    ax.annotate(f"{y:.0f}%", (x, y), xytext=offset, textcoords="offset points", ha="center", va="center", **style)


def stalls(results, images):
    df = pd.read_csv(results / "stalls.csv")
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.17)
    fig.text(0.012, 0.935, "After three meets without a PR, about half set one within the next three", size=13, weight="bold")
    # Filled dots for three meets, open dots for one: readable without colour too.
    for meets, face, side in [(3, NAVY, 1), (1, "white", -1)]:
        d = df[(df.within_meets == meets) & (df.stall != "First total")]
        x = np.arange(len(d))
        ax.fill_between(x, d.low, d.high, color=NAVY, alpha=0.18, lw=0)
        ax.plot(x, d.pr, color=NAVY, lw=1.8)
        ax.plot(x, d.pr, "o", color=NAVY, mfc=face, mew=1.6, ms=6)
        for i, y in enumerate(d.pr):
            number(ax, i, y, (7, 12) if side > 0 else (-7, -13), weight="bold" if (meets, i) == (3, 3) else "normal")
    ax.text(1.55, 78, "PR within the next three meets", color=NAVY)
    ax.text(0.95, 40, "PR at the next meet", color=NAVY, ha="right")
    ax.set(ylim=(0, 100), xlabel="Meets in a row without beating the best total", ylabel="Chance of a new PR (%)")
    ax.set_xticks(range(6), ["0\n(just after a PR)", "1", "2", "3", "4", "5"])
    fig.savefig(images / "stalls.png", dpi=200, facecolor="white")
    plt.close(fig)


def distance(results, images):
    df = pd.read_csv(results / "by_distance.csv", dtype={"length": str})
    groups = [
        ("0 to 2%", "#1F4E79", "Last total within\n2% of the best"),
        ("2 to 5%", "#446E96", "2 to 5% below"),
        ("5 to 10%", "#6689AA", "5 to 10% below"),
        ("more than 10%", "#7A97B3", "more than\n10% below"),
    ]
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.87, bottom=0.125)
    fig.text(0.012, 0.94, "The closer the last total was to the best, the better the chance", size=13, weight="bold")
    for name, color, label in groups:
        d = df[df.below_best == name]
        lowest = name == "more than 10%"
        y = d.pr_next_pct.to_numpy()
        x = np.arange(1, len(d) + 1)
        ax.plot(x[:-1], y[:-1], color=color, lw=1.8)
        ax.plot(x[-2:], y[-2:], color=color, lw=1.8, ls=(0, (3, 2)))
        ax.plot(x, y, "o", color=color, ms=6, clip_on=False, zorder=3)
        for i, v in zip(x, y):
            offset = (0, -10) if lowest and i in (3, 4) else (6, 11)
            if i == len(d):
                offset = (18, {"5 to 10%": 5, "more than 10%": 1}.get(name, 1))
            number(ax, i, v, offset, weight="bold" if i == 3 and (lowest or name == "0 to 2%") else "normal")
        ax.text(0.93, y[0], label, ha="right", va="center")
    ax.set(
        xlim=(0.1, 5.3), ylim=(0, 70), xlabel="Meets in a row without beating the best total", ylabel="Chance of a PR at the next meet (%)"
    )
    ax.set_xticks(range(1, 6), ["1", "2", "3", "4", "5 or more"])
    fig.savefig(images / "distance.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    stalls(Path("results"), Path("images"))
    distance(Path("results"), Path("images"))
