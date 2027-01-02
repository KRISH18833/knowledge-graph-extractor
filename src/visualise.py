"""Render the knowledge graph to images with NetworkX and matplotlib.

Run both visualisations with::

    python -m src.visualise
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import Patch

from . import config
from .build_graph import load_graph
from .queries import resolve_node
from .schema import ENTITY_TYPES

RESULTS_DIR = config.RESULTS_DIR
LAYOUT_SEED = 42

TYPE_COLORS = {
    "Person": "#1f77b4",
    "Organisation": "#ff7f0e",
    "Place": "#2ca02c",
    "Product": "#d62728",
    "Technology": "#9467bd",
    "Event": "#8c564b",
}
DEFAULT_COLOR = "#7f7f7f"

NODE_SIZE_BASE = 180.0
NODE_SIZE_SCALE = 75.0


def _display_graph(graph: nx.Graph, nodes: list[Any]) -> nx.Graph:
    """Return a simple undirected display graph induced by ``nodes``.

    Parallel/directed relations between the same two entities are merged into
    one undirected edge whose ``relations`` attribute lists every relation
    type between them.
    """
    display = nx.Graph()
    for node in nodes:
        display.add_node(node, **dict(graph.nodes[node]))

    for u, v, key, data in graph.subgraph(nodes).edges(keys=True, data=True):
        relation = data.get("relation", key)
        if not isinstance(relation, str) or not relation.strip():
            continue
        relation = relation.strip()
        a, b = (u, v) if str(u) <= str(v) else (v, u)
        if not display.has_edge(a, b):
            display.add_edge(a, b, relations=[])
        relations = display[a][b]["relations"]
        if relation not in relations:
            relations.append(relation)

    for _u, _v, data in display.edges(data=True):
        data["relations"].sort()
        data["label"] = "\n".join(data["relations"])
    return display


def _node_colors(display: nx.Graph) -> list[str]:
    return [
        TYPE_COLORS.get(data.get("type"), DEFAULT_COLOR)
        for _node, data in display.nodes(data=True)
    ]


def _node_sizes(display: nx.Graph) -> list[float]:
    return [
        NODE_SIZE_BASE + NODE_SIZE_SCALE * math.sqrt(display.degree(node))
        for node in display.nodes()
    ]


def _legend_handles(display: nx.Graph) -> list[Patch]:
    present = {data.get("type") for _node, data in display.nodes(data=True)}
    ordered_types = [entity_type for entity_type in ENTITY_TYPES if entity_type in present]
    for entity_type in sorted(present - set(ENTITY_TYPES), key=str):
        ordered_types.append(entity_type)
    return [
        Patch(
            facecolor=TYPE_COLORS.get(entity_type, DEFAULT_COLOR),
            edgecolor="#333333",
            label=str(entity_type or "Unknown"),
        )
        for entity_type in ordered_types
    ]


def _draw_graph(
    display: nx.Graph,
    out_path: Path,
    *,
    title: str,
    figsize: tuple[float, float],
    k: float,
    font_size: float,
    with_edge_labels: bool,
    iterations: int = 200,
) -> Path:
    if display.number_of_nodes() == 0:
        raise ValueError("Cannot draw an empty graph")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    positions = nx.spring_layout(
        display,
        seed=LAYOUT_SEED,
        k=k,
        iterations=iterations,
    )
    colors = _node_colors(display)
    sizes = _node_sizes(display)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    nx.draw_networkx_edges(
        display,
        positions,
        ax=ax,
        edge_color="#7a7a7a",
        width=1.1,
        alpha=0.75,
    )
    nx.draw_networkx_nodes(
        display,
        positions,
        ax=ax,
        node_color=colors,
        node_size=sizes,
        edgecolors="#333333",
        linewidths=0.6,
        alpha=0.92,
    )
    nx.draw_networkx_labels(
        display,
        positions,
        ax=ax,
        font_size=font_size,
        font_color="#111111",
        labels={node: str(node) for node in display.nodes()},
    )
    if with_edge_labels:
        edge_labels = {
            (u, v): data.get("label", "")
            for u, v, data in display.edges(data=True)
            if data.get("label")
        }
        nx.draw_networkx_edge_labels(
            display,
            positions,
            edge_labels=edge_labels,
            ax=ax,
            font_size=max(6.0, font_size - 1.5),
            font_color="#333333",
            rotate=True,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.4},
        )

    ax.set_title(title, fontsize=14, pad=12)
    ax.set_axis_off()
    ax.margins(0.12)
    if _legend_handles(display):
        ax.legend(
            handles=_legend_handles(display),
            title="Entity type",
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            frameon=True,
            fontsize=9,
            title_fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return out_path


def draw_subgraph(
    graph: nx.Graph,
    center_name: str,
    hops: int = 1,
    out_path: Path | str = RESULTS_DIR / "graph_subgraph.png",
) -> Path:
    """Draw the ego subgraph around ``center_name`` up to ``hops`` steps.

    The centre is resolved through :func:`src.schema.entity_key` (via
    :func:`src.queries.resolve_node`) and traversal ignores edge direction.
    Node colour encodes entity type, node size grows with degree, and edges
    carry their relation labels. Raises ``ValueError`` when ``center_name``
    cannot be resolved or ``hops`` is negative.
    """
    if hops < 0:
        raise ValueError(f"hops must be non-negative, got {hops}")
    center = resolve_node(graph, center_name)
    if center is None:
        raise ValueError(f"Unknown entity name: {center_name!r} is not in the graph")

    undirected = graph.to_undirected(as_view=True)
    ego = nx.ego_graph(undirected, center, radius=hops)
    nodes = list(ego.nodes())
    display = _display_graph(graph, nodes)

    title = f"{center} — {hops}-hop ego subgraph"
    if hops == 1:
        title = f"{center} — 1-hop ego subgraph"
    return _draw_graph(
        display,
        out_path,
        title=title,
        figsize=(14, 10),
        k=1.5 / math.sqrt(max(1, display.number_of_nodes())),
        font_size=10,
        with_edge_labels=True,
    )


def draw_overview(
    graph: nx.Graph,
    top_n: int = 60,
    out_path: Path | str = RESULTS_DIR / "graph_overview.png",
) -> Path:
    """Draw the induced subgraph of the ``top_n`` highest-degree nodes.

    Ties are broken by node name. The colour and node-size rules match
    :func:`draw_subgraph`; edges are unlabelled to keep the overview readable.
    Raises ``ValueError`` when ``top_n`` is not positive.
    """
    if top_n <= 0:
        raise ValueError(f"top_n must be positive, got {top_n}")

    ranked = sorted(
        graph.degree(),
        key=lambda item: (-item[1], str(item[0])),
    )
    nodes = [node for node, _degree in ranked[:top_n]]
    if not nodes:
        raise ValueError("Cannot draw an overview of an empty graph")

    display = _display_graph(graph, nodes)
    return _draw_graph(
        display,
        out_path,
        title=f"Top {len(nodes)} entities by degree",
        figsize=(30, 22),
        k=3.6,
        font_size=9,
        with_edge_labels=False,
        iterations=300,
    )


def main() -> None:
    """Write the ego-subgraph and overview images and print their paths."""
    graph = load_graph()
    subgraph_path = draw_subgraph(graph, "Robert Noyce", hops=1)
    overview_path = draw_overview(graph)
    print(f"Wrote subgraph to: {subgraph_path}")
    print(f"Wrote overview to: {overview_path}")


if __name__ == "__main__":
    main()
