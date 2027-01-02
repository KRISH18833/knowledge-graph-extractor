"""Tests for src.visualise using a small hand-built MultiDiGraph."""

import networkx as nx
import pytest

from src.visualise import draw_overview, draw_subgraph


def _add_node(graph, name, entity_type):
    graph.add_node(name, name=name, type=entity_type, aliases=[], sources=[])


def _add_edge(graph, subject, relation, obj):
    graph.add_edge(
        subject,
        obj,
        key=relation,
        relation=relation,
        evidence=[f"{subject} {relation} {obj}"],
        source_file="test.txt",
        chunk_index=0,
        count=1,
    )


def build_test_graph():
    graph = nx.MultiDiGraph()
    _add_node(graph, "Hub", "Organisation")
    _add_node(graph, "Alice", "Person")
    _add_node(graph, "Product X", "Product")
    _add_node(graph, "City", "Place")
    _add_node(graph, "Isolated", "Event")

    _add_edge(graph, "Alice", "founded", "Hub")
    _add_edge(graph, "Hub", "manufactures", "Product X")
    _add_edge(graph, "Hub", "located_in", "City")
    _add_edge(graph, "City", "located_in", "Hub")
    return graph


def test_draw_subgraph_writes_png_and_resolves_entity_key(tmp_path):
    graph = build_test_graph()
    out_path = tmp_path / "subgraph.png"

    result = draw_subgraph(graph, "hub", hops=1, out_path=out_path)

    assert result == out_path
    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert out_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_draw_overview_writes_png(tmp_path):
    graph = build_test_graph()
    out_path = tmp_path / "overview.png"

    result = draw_overview(graph, top_n=3, out_path=out_path)

    assert result == out_path
    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert out_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_draw_subgraph_raises_clear_error_for_unknown_entity(tmp_path):
    graph = build_test_graph()

    with pytest.raises(ValueError, match="Unknown entity name.*Missing Entity"):
        draw_subgraph(graph, "Missing Entity", out_path=tmp_path / "missing.png")
