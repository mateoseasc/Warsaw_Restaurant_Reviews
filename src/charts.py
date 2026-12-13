"""Chart helpers for the notebook, so every figure shares one style.

Colours: negative = red, neutral = grey, positive = blue (not green: red/green is the pair
colour-blind readers confuse most). Heatmaps use one red scale with a fixed maximum, so the
same colour means the same % in every heatmap and they can be compared side by side.

Every function takes an optional `save` name: the figure is then also written to
docs/figures/<save>.png, for the README and the report.
"""
from pathlib import Path

import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parents[1] / "docs" / "figures"

ASPECT_ORDER = ["Waiting", "Price", "Food", "Place", "Service"]
SENTIMENT_COLORS = {"negative": "#c8414b", "neutral": "#c9c9c9", "positive": "#3f73b0"}
TEXT = "#333333"
MUTED = "#777777"
HEATMAP_MAX = 0.6   # colour scale 0-60% negative, the same for every heatmap


def _show(fig, save):
    """Show the figure in the notebook and, if a name is given, save it as a PNG."""
    plt.tight_layout()
    if save:
        FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURES / f"{save}.png", dpi=200, bbox_inches="tight")
    plt.show()


def _clean_axes(ax):
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=TEXT)


def sentiment_bars(rates, title, save=None):
    """100% stacked bars: one bar per aspect, segments = share of each sentiment."""
    rates = rates[["negative", "neutral", "positive"]].sort_values("negative")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = 0
    for sentiment in rates.columns:
        values = rates[sentiment]
        ax.barh(rates.index, values, left=left, color=SENTIMENT_COLORS[sentiment],
                edgecolor="white", linewidth=2, height=0.7, label=sentiment)
        for y, (v, l) in enumerate(zip(values, left + values * 0)):
            if v >= 0.08:   # label only segments wide enough to hold text
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if sentiment != "neutral" else TEXT)
        left = left + values
    _clean_axes(ax)
    ax.set_xticks([])
    ax.set_xlim(0, 1)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=28)
    _show(fig, save)


def neg_heatmap(sentences, group_col, order, title, save=None):
    """% of negative sentences per group x aspect; each cell also shows its number of sentences."""
    rate = sentences.pivot_table(index=group_col, columns="aspect", values="negative", aggfunc="mean")
    size = sentences.pivot_table(index=group_col, columns="aspect", values="negative", aggfunc="size")
    rate = rate.reindex(index=order, columns=ASPECT_ORDER)
    size = size.reindex(index=order, columns=ASPECT_ORDER)

    fig, ax = plt.subplots(figsize=(8, 0.75 * len(order) + 1.2))
    ax.imshow(rate, cmap="Reds", vmin=0, vmax=HEATMAP_MAX, aspect="auto")
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            v = rate.iloc[i, j]
            color = "white" if v > HEATMAP_MAX * 0.55 else TEXT
            ax.text(j, i - 0.08, f"{v:.0%}", ha="center", va="center", fontsize=11,
                    fontweight="bold", color=color)
            ax.text(j, i + 0.25, f"n={size.iloc[i, j]}", ha="center", va="center", fontsize=7,
                    color=color)
    # white lines between cells
    ax.set_xticks([x - 0.5 for x in range(1, rate.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, rate.shape[0])], minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", length=0)

    ax.set_xticks(range(rate.shape[1]), rate.columns)
    ax.set_yticks(range(rate.shape[0]), rate.index)
    ax.xaxis.tick_top()
    _clean_axes(ax)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=30)
    _show(fig, save)


def owner_profile(profile, title, min_n=10, save=None):
    """One restaurant vs. its competitors: % negative sentences per aspect.

    profile: columns = (group, "mean"/"size"), rows = aspects; the first group is the restaurant.
    Bars with fewer than min_n sentences are drawn hatched and pale: too few to trust."""
    groups = profile.columns.get_level_values(0).unique()
    colors = [SENTIMENT_COLORS["negative"], "#8c8c8c", SENTIMENT_COLORS["neutral"]]
    profile = profile.reindex(ASPECT_ORDER)
    height = 0.26

    fig, ax = plt.subplots(figsize=(8, 5))
    for k, (group, color) in enumerate(zip(groups, colors)):
        rate = profile[(group, "mean")].fillna(0)
        size = profile[(group, "size")].fillna(0).astype(int)
        for i, (v, n) in enumerate(zip(rate, size)):
            y = i + (k - 1) * height
            few = n < min_n
            ax.barh(y, v, height=height * 0.9, color=color, alpha=0.35 if few else 1,
                    hatch="///" if few else None, edgecolor="white")
            note = f"{v:.0%}  (n={n}, too few)" if few else f"{v:.0%}  (n={n})"
            ax.text(v + 0.005, y, note, va="center", fontsize=8, color=MUTED if few else TEXT)
    ax.set_yticks(range(len(ASPECT_ORDER)), ASPECT_ORDER)
    ax.invert_yaxis()
    _clean_axes(ax)
    ax.set_xticks([])
    ax.set_xlim(0, profile.xs("mean", axis=1, level=1).max().max() * 1.35)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, groups, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9, ncol=3)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=28)
    _show(fig, save)


def complaints_by_stars(per_review, title, save=None):
    """% of reviews with at least one negative sentence, per star rating.
    1-3 stars (expected to complain) in grey, 4-5 stars (hidden complaints) in red."""
    rate = per_review.groupby("stars")["has_negative"].mean()
    size = per_review.groupby("stars").size()
    colors = [SENTIMENT_COLORS["negative"] if s >= 4 else SENTIMENT_COLORS["neutral"] for s in rate.index]

    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels = [f"{s}★\nn={n:,}" for s, n in zip(rate.index, size)]
    ax.bar(labels, rate, color=colors, width=0.65)
    for x, v in enumerate(rate):
        ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=11, fontweight="bold", color=TEXT)
    _clean_axes(ax)
    ax.set_yticks([])
    ax.set_ylim(0, 1.1)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    _show(fig, save)
