"""Clustering helpers: gap statistic, cluster plots on principal components and tanglegrams.

These functions reproduce in Python the R tools used in the course: ``factoextra::fviz_nbclust``
(gap statistic), ``factoextra::fviz_cluster`` and ``dendextend::tanglegram``.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from scipy.cluster.hierarchy import dendrogram, fcluster
from scipy.spatial import ConvexHull, QhullError
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


@dataclass
class GapStatistic:
    """Result of :func:`gap_statistic`.

    Attributes:
        k_values: Numbers of clusters evaluated.
        gap: Gap statistic ``E*[log W_k] - log W_k`` for each ``k``.
        std_error: Simulation standard error ``s_k = sd_k * sqrt(1 + 1/B)`` for each ``k``.
        best_k: Smallest ``k`` such that ``gap(k) >= gap(k + 1) - s_(k + 1)`` (Tibshirani et al., 2001).
    """

    k_values: np.ndarray
    gap: np.ndarray
    std_error: np.ndarray
    best_k: int


def gap_statistic(
    data: np.ndarray,
    k_values: range | list[int],
    n_references: int = 10,
    n_init: int = 10,
    rng: np.random.Generator | None = None,
) -> GapStatistic:
    """Compute the gap statistic of k-means clusterings (Tibshirani, Walther and Hastie, 2001).

    The within-cluster dispersion ``W_k`` of the data is compared with its expectation under a null
    reference distribution, uniform over the bounding box of the data.

    Args:
        data: Observations, shape ``(n, p)``.
        k_values: Consecutive numbers of clusters to evaluate.
        n_references: Number ``B`` of reference data sets. Defaults to 10.
        n_init: Number of k-means initialisations per fit. Defaults to 10.
        rng: Random generator for the reference data sets and k-means seeds.

    Returns:
        A :class:`GapStatistic` with the gap curve, its standard errors and the selected ``k``.
    """
    rng = np.random.default_rng() if rng is None else rng
    data = np.asarray(data, dtype=float)
    k_values = np.asarray(list(k_values))
    low, high = data.min(axis=0), data.max(axis=0)

    def log_dispersion(points: np.ndarray, k: int) -> float:
        """Log of the k-means within-cluster sum of squares."""
        seed = int(rng.integers(2**31 - 1))
        return float(np.log(KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(points).inertia_))

    gap, std_error = [], []
    for k in k_values:
        observed = log_dispersion(data, k)
        reference = np.array(
            [log_dispersion(rng.uniform(low, high, size=data.shape), k) for _ in range(n_references)]
        )
        gap.append(reference.mean() - observed)
        std_error.append(reference.std() * np.sqrt(1.0 + 1.0 / n_references))
    gap, std_error = np.array(gap), np.array(std_error)

    best_k = int(k_values[-1])
    for i in range(len(k_values) - 1):
        if gap[i] >= gap[i + 1] - std_error[i + 1]:
            best_k = int(k_values[i])
            break
    return GapStatistic(k_values, gap, std_error, best_k)


def plot_cluster_projection(
    data: np.ndarray,
    labels: np.ndarray,
    ax: Axes | None = None,
    point_labels: list[str] | None = None,
    title: str | None = None,
) -> Axes:
    """Plot clusters on the first two principal components, with convex hulls (like ``fviz_cluster``).

    Args:
        data: Observations used for clustering (already scaled), shape ``(n, p)``.
        labels: Cluster label of each observation, shape ``(n,)``.
        ax: Axes to draw on; a new figure is created if ``None``.
        point_labels: Optional text label of each observation (e.g. state names).
        title: Optional plot title.

    Returns:
        The axes containing the plot.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    pca = PCA(n_components=2).fit(data)
    coords = pca.transform(data)
    labels = np.asarray(labels)
    for i, cluster in enumerate(np.unique(labels)):
        color = plt.cm.tab10(i % 10)
        points = coords[labels == cluster]
        ax.scatter(points[:, 0], points[:, 1], s=14, color=color, alpha=0.7, label=f"cluster {cluster}")
        if len(points) >= 3:
            try:
                hull = ConvexHull(points)
                vertices = np.append(hull.vertices, hull.vertices[0])
                ax.fill(points[vertices, 0], points[vertices, 1], color=color, alpha=0.12)
            except QhullError:  # collinear points: no hull to draw
                pass
        centre = points.mean(axis=0)
        ax.scatter(*centre, marker="X", s=120, color=color, edgecolor="black", zorder=3)
    if point_labels is not None:
        for (px, py), text in zip(coords, point_labels):
            ax.annotate(text, (px, py), fontsize=7, alpha=0.8, xytext=(2, 2), textcoords="offset points")
    ratio = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"Dim 1 ({ratio[0]:.1f}%)")
    ax.set_ylabel(f"Dim 2 ({ratio[1]:.1f}%)")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def entanglement(order_left: list[str], order_right: list[str], power: float = 1.5) -> float:
    """Entanglement of two leaf orders, as defined in ``dendextend::entanglement``.

    It is ``sum_i |r_left(i) - r_right(i)|^power`` normalised by its value for two reversed orders,
    so that 0 means identical leaf orders and 1 means completely reversed orders.

    Args:
        order_left: Leaf labels from top to bottom in the left dendrogram.
        order_right: The same labels from top to bottom in the right dendrogram.
        power: Exponent ``L`` of the distance. Defaults to 1.5 (dendextend default).

    Returns:
        The entanglement, between 0 and 1.
    """
    rank_right = {label: i for i, label in enumerate(order_right)}
    left = np.arange(len(order_left))
    right = np.array([rank_right[label] for label in order_left])
    worst = np.sum(np.abs(left - left[::-1]) ** power)
    return float(np.sum(np.abs(left - right) ** power) / worst)


def tanglegram(
    linkage_left: np.ndarray,
    linkage_right: np.ndarray,
    labels: list[str],
    titles: tuple[str, str] = ("left", "right"),
    n_clusters: int | None = None,
    figsize: tuple[float, float] = (12, 10),
) -> tuple[plt.Figure, float]:
    """Draw two dendrograms face to face and connect identical leaves (like ``dendextend::tanglegram``).

    Args:
        linkage_left: SciPy linkage matrix of the left tree.
        linkage_right: SciPy linkage matrix of the right tree.
        labels: Leaf labels, in the order of the original observations.
        titles: Titles of the left and right dendrograms.
        n_clusters: If given, connecting lines are coloured by the cluster of the left tree cut in
            ``n_clusters`` groups.
        figsize: Figure size.

    Returns:
        Tuple ``(figure, entanglement)`` where the entanglement is computed by :func:`entanglement`.
    """
    # leaf labels face the centre: the wide gaps between the three axes leave room for them
    fig, (ax_left, ax_mid, ax_right) = plt.subplots(
        1, 3, figsize=figsize, gridspec_kw={"width_ratios": [1, 0.35, 1], "wspace": 0.5}
    )
    tree_left = dendrogram(linkage_left, labels=labels, orientation="left", ax=ax_left, color_threshold=0,
                           above_threshold_color="black", leaf_font_size=7)
    tree_right = dendrogram(linkage_right, labels=labels, orientation="right", ax=ax_right, color_threshold=0,
                            above_threshold_color="black", leaf_font_size=7)
    ax_left.set_title(titles[0])
    ax_right.set_title(titles[1])
    ax_left.yaxis.tick_right()
    ax_right.yaxis.tick_left()

    # SciPy places leaf i of the dendrogram at y = 5 + 10 * i (from bottom to top)
    pos_left = {label: 5 + 10 * i for i, label in enumerate(tree_left["ivl"])}
    pos_right = {label: 5 + 10 * i for i, label in enumerate(tree_right["ivl"])}
    if n_clusters is not None:
        groups = dict(zip(labels, fcluster(linkage_left, n_clusters, criterion="maxclust")))
    for label in labels:
        color = plt.cm.tab10((groups[label] - 1) % 10) if n_clusters is not None else "grey"
        ax_mid.plot([0, 1], [pos_left[label], pos_right[label]], color=color, linewidth=1)
    ax_mid.set_ylim(ax_left.get_ylim())
    ax_mid.set_xlim(0, 1)
    ax_mid.axis("off")
    value = entanglement(tree_left["ivl"][::-1], tree_right["ivl"][::-1])
    fig.suptitle(f"Tanglegram — entanglement = {value:.2f}")
    return fig, value
