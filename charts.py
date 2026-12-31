"""Draw the three charts in the README.

    python charts.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

SHOWN = 4e-3  # fixed before the feature results existed; the README lists all four
GREEN, GREY, YELLOW, INK = "#0c6a45", "#8a978f", "#f5b921", "#13211b"
plt.rcParams.update({
    "font.size": 12, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#c9d2ca", "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
read = lambda name: json.loads(Path(f"results/{name}.json").read_text())


def save(figure, name: str) -> None:
    figure.savefig(f"figures/{name}.png")
    plt.close(figure)


def bars(axis, labels, values, colours) -> None:
    drawn = axis.barh(labels, values, color=colours, height=0.6)
    axis.bar_label(drawn, [f"{v:.0%}" if v >= 0.1 else f"{v:.1%}" for v in values], padding=6, fontweight="bold")
    axis.invert_yaxis()
    axis.xaxis.set_visible(False)
    axis.spines["bottom"].set_visible(False)
    axis.tick_params(axis="y", length=0)


def misleading() -> None:
    check = read("original_check")["high"]
    figure, axis = plt.subplots(figsize=(8, 1.9))
    bars(axis, ["All tokens (reported)", "Without first tokens"],
         [check["explained_all_tokens"], check["explained_without_first"]], [GREY, YELLOW])
    axis.set_title("How much my first network really explained", loc="left", fontweight="bold")
    save(figure, "misleading_score")


def rebuild() -> None:
    rows = read("compare")
    figure, axis = plt.subplots(figsize=(8, 4.4))
    active = [r["active"] for r in rows]
    lines = [
        ("PCA, best directions for each token", [r["pca_best_per_token"] for r in rows], GREY, "-"),
        ("Sparse autoencoder", [sum(r["sae"]) / len(r["sae"]) for r in rows], GREEN, "-"),
        ("PCA, same directions for all", [r["pca_same_directions"] for r in rows], GREY, "--"),
    ]
    for name, values, colour, style in lines:
        axis.plot(active, values, style, color=colour, marker="o", linewidth=2)
        axis.annotate(name, (active[0], values[0]), xytext=(10, 0), textcoords="offset points",
                      va="center", color=INK, fontsize=11)
    axis.set_xlim(right=max(active) * 1.75)
    axis.set_xticks(active)
    axis.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axis.grid(axis="y", color="#e4e9e4")
    axis.set_axisbelow(True)
    axis.set_xlabel("Features or directions switched on per token")
    axis.set_title("Signals explained, on new text", loc="left", fontweight="bold")
    save(figure, "explained")


def readable(penalty: float) -> None:
    report = read("features")
    mine = [r["readable"] for r in report["sae"] if r["penalty"] == penalty]
    others = report["others"]
    names = ["PCA", "single neurons", "random directions"]
    figure, axis = plt.subplots(figsize=(8, 2.8))
    bars(axis, ["Sparse autoencoder", "PCA", "Single GPT-2 neurons", "Random directions"],
         [sum(mine) / len(mine), *(others[n] for n in names)], [GREEN, GREY, GREY, GREY])
    axis.set_title("Features that react mostly to one word, on new text", loc="left", fontweight="bold")
    save(figure, "readable")


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    misleading()
    rebuild()
    readable(SHOWN)
