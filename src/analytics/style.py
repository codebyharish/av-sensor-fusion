"""One shared look for all result charts."""
import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt

# Colours chosen to stay distinguishable for colour-blind readers.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, SOFT_TEXT, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 11,
    "text.color": TEXT,
    "axes.labelcolor": SOFT_TEXT,
    "xtick.color": SOFT_TEXT,
    "ytick.color": SOFT_TEXT,
    "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
})


def add_title(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=30)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=SOFT_TEXT)


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)
