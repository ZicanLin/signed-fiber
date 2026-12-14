"""Plot the difference masks saved by demo.py."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INK = "#18232f"
CYAN = "#63f7ff"


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image)


def draw_changes(ax, folder, name, title):
    pixels = read_png(folder / f"{name}.png")
    changed = read_png(folder / f"{name}_diff.png") != 0

    # Mark each location once, but count all changed channels.
    y, x = np.nonzero(changed.any(axis=2))
    count = changed.sum()
    ax.imshow(pixels, alpha=0.28)
    ax.scatter(x, y, s=6, color=CYAN, edgecolors="none")
    ax.spines[:].set_visible(False)
    ax.set_xlabel(
        f"{count:,}", size=21.5, weight="bold", labelpad=4.9, color=INK if count else "#00735f"
    )

    if title:
        height, width = pixels.shape[:2]
        ax.set_title(title, size=19, color=INK, pad=27)
        ax.text(
            0.5,
            1.067,
            f"{width} × {height}",
            transform=ax.transAxes,
            size=15,
            color="#A04723",
            ha="center",
        )


@plt.rc_context({"font.family": "STIXGeneral"})
def plot_changes(run):
    fig = plt.figure(figsize=(9, 5.4), facecolor="white")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.085, hspace=0.32, wspace=0)
    grid = fig.add_gridspec(2, 5, width_ratios=(1.5, 0.9, 1, 0.28, 1))

    original = fig.add_subplot(grid[:, 0])
    original.imshow(read_png(run / "input.png"))
    original.set_axis_off()
    original.set_title("Original", size=21, style="italic", color=INK, pad=11)
    original.scatter(
        [], [], s=58, color=CYAN, edgecolors=INK, linewidths=0.8, label="RGB differences"
    )
    original.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        frameon=False,
        fontsize=16,
        labelcolor=INK,
        handlelength=1,
        handletextpad=0.38,
    )

    for row, (name, label) in enumerate([("signed", "Signed"), ("matched", "Control")]):
        group = fig.add_subplot(grid[row, 1])
        group.set_axis_off()
        group.text(0.5, 0.5, label, size=21, style="italic", color=INK, ha="center", va="center")

        arrow = fig.add_subplot(grid[row, 3])
        arrow.set_axis_off()
        arrow.annotate(
            "",
            xy=(0.86, 0.51),
            xytext=(0.14, 0.49),
            arrowprops={
                "arrowstyle": "->",
                "connectionstyle": "arc3,rad=-0.2",
                "color": INK,
                "lw": 1.2,
                "mutation_scale": 14,
            },
        )

        before = fig.add_subplot(grid[row, 2], facecolor="#141924", xticks=[], yticks=[])
        after = fig.add_subplot(grid[row, 4], facecolor="#141924", xticks=[], yticks=[])
        draw_changes(before, run, name, "Before resize" if row == 0 else None)
        draw_changes(after, run / "editor", name, "After Lanczos" if row == 0 else None)

    fig.savefig(run / "changes.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", default=Path("runs/demo"))
    plot_changes(parser.parse_args().run)
