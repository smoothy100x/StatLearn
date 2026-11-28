"""Rebuild vector slide graphics from the saved report evidence."""
from pathlib import Path
import json
import os

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "build" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np

DATA = json.loads((HERE / "data/figure_data.json").read_text())
FACTS = json.loads((HERE / "data/facts.json").read_text())
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

INK, MUTED, TEAL, BLUE, PURPLE, RUST, GREEN = (
    "#142437", "#4F6476", "#00786E", "#2452A5", "#6840A0", "#A64323", "#1B6848"
)
PALETTE = ("#2452A5", "#BF5C24", "#00786E", "#784BAD", "#AB365C")
CLASSES = FACTS["class_order"]
plt.rcParams.update({
    "font.family": ["Lato", "DejaVu Sans"],
    "font.size": 14, "axes.labelsize": 15, "axes.labelcolor": INK,
    "axes.edgecolor": "#AAB9C5", "axes.titlecolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": "#D9E3EB",
    "grid.linewidth": .8, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.transparent": True,
})


def panel(size=(7.5, 4.4), grid="y"):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    if grid:
        ax.grid(axis=grid)
    ax.tick_params(length=0, pad=7)
    return fig, ax


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def classes():
    fig, ax = panel(grid="x")
    counts = FACTS["class_counts"]
    y = np.arange(len(CLASSES))
    ax.barh(y, [counts[c] for c in CLASSES], color=PALETTE, height=.64)
    ax.set(yticks=y, yticklabels=CLASSES, xlim=(0, 345), xlabel="Tumor samples")
    ax.set_xticks([0, 100, 200, 300])
    ax.invert_yaxis()
    for i, c in enumerate(CLASSES):
        ax.text(counts[c]+7, i, str(counts[c]), va="center", weight="bold")
    save(fig, "class_counts")


def pca():
    data = DATA["pca_projection"]
    scores = np.array(data["scores"])
    y = np.array(data["labels"])
    fig, ax = panel(grid="both")
    for c, color in zip(CLASSES, PALETTE):
        ax.scatter(*scores[y == c, :2].T, c=color, s=23, alpha=.83,
                   edgecolors="white", linewidths=.25, label=c)
    ax.set(xlabel="PC 1 (10.6% of variance)", ylabel="PC 2 (8.8% of variance)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=5,
              handletextpad=.16, columnspacing=.8, fontsize=12)
    save(fig, "pca_scores")

    fig, ax = panel()
    variance = DATA["pca_variance"]["cumulative_percent"]
    dims = np.arange(1, len(variance)+1)
    ax.plot(dims, variance, color=BLUE, lw=3)
    for d in (10, 20, 100):
        v = variance[d-1]
        ax.scatter(d, v, c=BLUE, s=55, zorder=4)
        ax.annotate(f"{v:.1f}%", (d, v), xytext=(5 if d < 100 else -11, -19),
                    textcoords="offset points", ha="left" if d < 100 else "right",
                    weight="bold", fontsize=13)
    ax.set(xlim=(0, 105), ylim=(0, 83), xticks=[0, 10, 20, 50, 75, 100],
           xlabel="Principal components", ylabel="Cumulative variance")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "pca_variance")


def heatmap():
    fig, ax = panel((10.9, 3.45), grid=None)
    d = DATA["class_expression_heatmap"]
    values = np.array(d["class_means_z"])
    cmap = LinearSegmentedColormap.from_list("expression", [BLUE, "#FAFCFD", RUST])
    bound = np.abs(values).max()
    im = ax.imshow(values, vmin=-bound, vmax=bound, cmap=cmap, aspect="auto")
    ax.set(xticks=[], yticks=range(5), yticklabels=CLASSES,
           xlabel="40 anonymous gene features selected on training class means")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, pad=.018, fraction=.035, label="Mean standardized expression")
    save(fig, "class_expression")


def toy_boundaries():
    # Analytic example. The contours are level sets of two Gaussian densities.
    from matplotlib.patches import Ellipse
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), layout="constrained")
    x, y = np.meshgrid(np.linspace(-3, 3, 250), np.linspace(-2.4, 2.4, 240))
    coords = np.stack([x, y], axis=-1)
    for index, ax in enumerate(axes):
        ax.set(xlim=(-3, 3), ylim=(-2.4, 2.4), xticks=[], yticks=[],
               xlabel="Illustrative feature 1", ylabel="Illustrative feature 2")
        ax.set_title(["LDA: shared covariance", "QDA: separate covariances"][index],
                     weight="bold", fontsize=17)
        scores = []
        for i, ((cx, cy), color) in enumerate(zip([(-1.05, -.35), (1.02, .38)], [BLUE, RUST])):
            angle, r1, r2 = [(27, .95, .52), (27, .95, .52)][i] if index == 0 else [(48, 1.13, .40), (-32, .92, .62)][i]
            theta = np.deg2rad(angle)
            rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            cov = rot @ np.diag([r1*r1, r2*r2]) @ rot.T
            delta = coords - [cx, cy]
            scores.append(-.5 * (np.einsum("...i,ij,...j->...", delta, np.linalg.inv(cov), delta)
                                  + np.linalg.slogdet(cov)[1]))
            for scale, alpha in [(1.8, .26), (1.2, .48), (.65, .9)]:
                ax.add_patch(Ellipse((cx, cy), 2*scale*r1, 2*scale*r2, angle=angle,
                                     fill=False, lw=2, alpha=alpha, edgecolor=color))
            ax.scatter(cx, cy, c=color, s=52, zorder=5)
        ax.contour(x, y, scores[0] - scores[1], [0], colors=[INK], linestyles="dashed", linewidths=1.8)
        for s in ax.spines.values():
            s.set_visible(False)
    save(fig, "toy_boundaries")


def neighbors():
    fig, ax = panel(grid=None)
    centers = np.array([[-2.1,.5], [-1.6,1.2], [-1.4,-.8], [-.65,.15], [-.55,-.45],
                        [.5,.45], [1.1,1.1], [1.25,-.65], [2.1,.5], [1.73,-1.15]])
    query = np.array([0., 0.])
    nearest = np.argsort(np.linalg.norm(centers - query, axis=1))[:3]
    ax.scatter(*centers[:5].T, color=BLUE, s=105, label="Class A")
    ax.scatter(*centers[5:].T, color=RUST, s=105, marker="^", label="Class B")
    for i in nearest:
        ax.plot([0, centers[i, 0]], [0, centers[i, 1]], ls="--", color=MUTED, lw=1.5)
    ax.scatter(*query, color=INK, marker="*", s=230, zorder=5, label="Query")
    ax.set(xlim=(-2.7, 2.7), ylim=(-1.5, 1.6), xticks=[], yticks=[],
           xlabel="Schematic feature space")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3)
    save(fig, "toy_neighbors")


def learning():
    fig, ax = panel()
    for key, color, marker in (("Regularized LDA", PURPLE, "o"), ("Random forest", GREEN, "s"), ("kNN (k=3)", BLUE, "^")):
        rows = DATA["learning_curves"][key]
        x = [r["n"] for r in rows]
        y = [100*r["validation_mean"] for r in rows]
        ax.plot(x, y, label=key, lw=2.4, marker=marker, ms=6,
                markerfacecolor="white", markeredgewidth=1.7, color=color)
    ax.set(xlabel="Training samples per fold", ylabel="Mean CV accuracy",
           ylim=(97, 100.1), yticks=[97, 98, 99, 100], xticks=x)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(loc="lower right", fontsize=12)
    save(fig, "learning")

    fig, ax = panel()
    data = DATA["forest_growth"]
    trees = [r["trees"] for r in data]
    ax.plot(trees, [100*r["mean"] for r in data], lw=3, color=RUST, marker="o", ms=7)
    ax.set_xscale("log")
    ax.set(xlabel="Trees included (log scale)", ylabel="Mean CV accuracy",
           ylim=(90, 100.6), xticks=trees, xticklabels=trees, yticks=[90, 95, 100])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "forest_growth")


def comparisons():
    rows = FACTS["results"]
    names = ["PCA + LDA", "Regularized LDA", "PCA + QDA", "PCA + reg. QDA", "kNN",
             "PCA + KDE", "Single tree", "Bagged trees", "Random forest", "Majority baseline"]
    order = sorted(range(9), key=lambda i: -rows[i]["cv_accuracy"])
    fig, ax = panel((9.2, 4.38), grid="x")
    y = np.arange(len(order))
    vals = np.array([100*rows[i]["cv_accuracy"] for i in order])
    ax.hlines(y, 97, vals, color="#ABD2BE", lw=2.1)
    ax.scatter(vals, y, color=GREEN, s=57, zorder=4)
    ax.set(yticks=y, yticklabels=[names[i] for i in order], xlim=(97, 100.67),
           xticks=[97, 98, 99, 100], xlabel="Mean five-fold validation accuracy")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    for k, val in enumerate(vals):
        ax.text(val+.10, k, f"{val:.2f}%", va="center", fontsize=12)
    save(fig, "cv_scores")

    fig, ax = panel((8.6, 3.77), grid="x")
    order = sorted(range(10), key=lambda i: -rows[i]["test_accuracy"])
    y = np.arange(len(order))
    vals = np.array([100*rows[i]["test_accuracy"] for i in order])
    colors = [GREEN if i == 1 else "#6984A1" if i < 9 else "#B66A45" for i in order]
    ax.barh(y, vals, color=colors, height=.62)
    ax.set(yticks=y, yticklabels=[names[i] for i in order], xlim=(0, 112),
           xticks=[0, 25, 50, 75, 100], xlabel="Test accuracy")
    ax.tick_params(axis="y", labelsize=11.8)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    for k, val in enumerate(vals):
        ax.text(val+1.6, k, f"{val:.2f}%", va="center", fontsize=11.3)
    save(fig, "test_scores")


def controls():
    keys = ["regularized_lda_all_lambda0.1", "random_forest_leaf1"]
    labels = ["Regularized LDA", "Random forest"]
    fig, ax = panel(grid="x")
    for i, (key, color) in enumerate(zip(keys, [PURPLE, GREEN])):
        vals = DATA["label_shuffle_controls"][key]
        sh = vals["shuffled_percent"]
        ax.scatter(sh, i + np.linspace(-.09, .09, len(sh)), color=color, s=43, alpha=.64)
        avg = np.mean(sh)
        ax.scatter(avg, i, color=color, s=100, marker="D", edgecolor="white", zorder=5)
        ax.scatter(vals["true_percent"], i, color=color, s=125, marker="*", zorder=5)
        ax.text(avg, i+.24, f"{avg:.2f}% mean", ha="center", fontsize=13, weight="bold")
        ax.text(vals["true_percent"]-1, i+.24, f"{vals['true_percent']:.2f}% true",
                ha="right", fontsize=13, weight="bold")
    ax.set(yticks=[0, 1], yticklabels=labels, ylim=(-.49, 1.55), xlim=(0, 105),
           xticks=[0, 25, 50, 75, 100], xlabel="Validation accuracy")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "shuffle")

    fig, ax = panel(grid="x")
    for i, (key, color) in enumerate(zip(keys, [PURPLE, GREEN])):
        vals = DATA["repeated_validation"][key]
        ax.hlines(i, min(vals), max(vals), color=color, lw=2, alpha=.6)
        positions = np.zeros(len(vals))
        for val in set(vals):
            mask = np.array(vals) == val
            n = int(mask.sum())
            positions[mask] = np.linspace(-.16, .16, n) if n > 1 else 0
        ax.scatter(vals, i+positions, color=color, s=48, alpha=.75, edgecolor="white", linewidth=.5)
        ax.scatter(np.mean(vals), i, color=INK, s=100, marker="D", edgecolor="white", zorder=5)
    ax.set(yticks=[0, 1], yticklabels=labels, ylim=(-.5, 1.5), xlim=(98.1, 100.3),
           xticks=[98.5, 99, 99.5, 100], xlabel="Validation accuracy (zoomed)")
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    save(fig, "repeated")


if __name__ == "__main__":
    for make in (classes, pca, heatmap, toy_boundaries, neighbors, learning, comparisons, controls):
        make()
