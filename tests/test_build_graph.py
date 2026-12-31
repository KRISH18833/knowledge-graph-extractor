"""Tests for src.build_graph and src.quality (no network, no real outputs)."""

import json

import pytest

from src.build_graph import (
    build_graph,
    graph_stats,
    load_extractions,
    load_graph,
    merge_entities,
    save_graph,
    write_graph_csv,
)
from src.quality import sample_edges, write_edge_sample


def _entity(name, entity_type="Organisation", source_file="a.txt"):
    return {"name": name, "type": entity_type, "source_file": source_file}


def _relation(
    subject,
    relation,
    obj,
    evidence="evidence text",
    source_file="a.txt",
    chunk_index=0,
):
    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "evidence": evidence,
        "source_file": source_file,
        "chunk_index": chunk_index,
    }


def test_merge_entities_groups_surface_forms_and_keeps_most_frequent_name():
    entities = [
        _entity("Intel Corp.", source_file="a.txt"),
        _entity("intel corp", source_file="b.txt"),
        _entity("intel corp", source_file="b.txt"),
    ]

    merged = merge_entities(entities)

    assert list(merged) == ["intel corp"]
    info = merged["intel corp"]
    assert info["name"] == "intel corp"
    assert info["type"] == "Organisation"
    assert info["aliases"] == ["Intel Corp."]
    assert info["sources"] == ["a.txt", "b.txt"]
    assert info["type_conflict"] is False


def test_merge_entities_records_type_conflict():
    entities = [
        _entity("Transistor", "Product", "a.txt"),
        _entity("transistor", "Product", "a.txt"),
        _entity("transistor", "Technology", "b.txt"),
    ]

    merged = merge_entities(entities)

    info = merged["transistor"]
    assert info["name"] == "transistor"
    assert info["type"] == "Product"
    assert info["type_conflict"] is True
    assert info["aliases"] == ["Transistor"]
    assert info["sources"] == ["a.txt", "b.txt"]


def test_build_graph_merges_identical_relations_into_one_edge_with_count_2():
    entities = [
        _entity("Intel"),
        _entity("AMD"),
    ]
    relations = [
        _relation("Intel", "competes_with", "AMD", "Intel and AMD compete.", "a.txt", 0),
        _relation("Intel", "competes_with", "AMD", "AMD competes with Intel.", "b.txt", 1),
    ]

    graph = build_graph(entities, relations)

    assert graph.number_of_nodes() == 2
    assert graph.number_of_edges() == 1
    edge_data = list(graph.edges(data=True))[0][2]
    assert edge_data["relation"] == "competes_with"
    assert edge_data["count"] == 2
    assert edge_data["evidence"] == [
        "Intel and AMD compete.",
        "AMD competes with Intel.",
    ]
    assert edge_data["source_file"] == "a.txt"
    assert edge_data["chunk_index"] == 0
    assert edge_data["source_files"] == ["a.txt", "b.txt"]


def test_build_graph_skips_relation_whose_object_is_not_an_entity():
    entities = [
        _entity("Intel"),
        _entity("AMD"),
    ]
    relations = [
        _relation("Intel", "competes_with", "AMD"),
        _relation("Intel", "competes_with", "Ghost Corp"),
    ]

    graph = build_graph(entities, relations)

    assert graph.has_edge("Intel", "AMD")
    assert graph.number_of_edges() == 1
    assert graph.graph["skipped_relations"] == 1


def test_save_graph_then_load_graph_round_trip(tmp_path):
    graph = build_graph(
        [_entity("Intel"), _entity("AMD"), _entity("Robert Noyce", "Person")],
        [
            _relation("Intel", "competes_with", "AMD", "Intel vs AMD", "intel.txt", 2),
            _relation("Robert Noyce", "founded", "Intel", "Noyce co-founded Intel", "intel.txt", 0),
        ],
    )
    path = tmp_path / "graph.gpickle"

    save_graph(graph, path)
    loaded = load_graph(path)

    assert loaded.number_of_nodes() == graph.number_of_nodes()
    assert loaded.number_of_edges() == graph.number_of_edges()
    assert set(loaded.nodes) == set(graph.nodes)
    assert loaded.nodes["Robert Noyce"]["aliases"] == []
    assert loaded.nodes["Robert Noyce"]["sources"] == ["a.txt"]
    assert loaded.graph == graph.graph
    for subject, obj, data in graph.edges(data=True):
        assert loaded[subject][obj][data["relation"]] == data


def test_build_graph_resolves_relation_endpoints_through_entity_key():
    entities = [
        _entity("Intel Corp.", source_file="a.txt"),
        _entity("Intel Corp.", source_file="b.txt"),
        _entity("intel corp", source_file="c.txt"),
        _entity("AMD"),
    ]
    relations = [_relation("intel corp", "competes_with", "amd")]

    graph = build_graph(entities, relations)

    assert "Intel Corp." in graph.nodes
    assert "intel corp" not in graph.nodes
    assert graph.nodes["Intel Corp."]["aliases"] == ["intel corp"]
    assert graph.nodes["Intel Corp."]["sources"] == ["a.txt", "b.txt", "c.txt"]
    assert "AMD" in graph.nodes
    assert "amd" not in graph.nodes
    assert graph.has_edge("Intel Corp.", "AMD")
    assert graph.graph["skipped_relations"] == 0


def test_load_extractions_combines_files_and_keeps_source_file(tmp_path):
    first = {
        "source_file": "first.txt",
        "entities": [
            {"name": "Intel", "type": "Organisation", "source_file": "first.txt"},
            {"name": "AMD", "type": "Organisation", "source_file": "first.txt"},
        ],
        "relations": [
            {
                "subject": "Intel",
                "relation": "competes_with",
                "object": "AMD",
                "evidence": "e",
                "source_file": "first.txt",
                "chunk_index": 0,
            }
        ],
    }
    second = {
        "source_file": "second.txt",
        "entities": [{"name": "Nvidia", "type": "Organisation"}],
        "relations": [],
    }
    (tmp_path / "first.json").write_text(json.dumps(first), encoding="utf-8")
    (tmp_path / "second.json").write_text(json.dumps(second), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    entities, relations = load_extractions(tmp_path)

    assert [entity["name"] for entity in entities] == ["Intel", "AMD", "Nvidia"]
    assert entities[0]["source_file"] == "first.txt"
    assert entities[2]["source_file"] == "second.txt"
    assert len(relations) == 1
    assert relations[0]["source_file"] == "first.txt"


def test_graph_stats_counts_types_relations_and_components():
    graph = build_graph(
        [
            _entity("Intel"),
            _entity("AMD"),
            _entity("Nvidia"),
            _entity("Jensen Huang", "Person"),
            _entity("TSMC"),
        ],
        [
            _relation("Intel", "competes_with", "AMD"),
            _relation("Nvidia", "competes_with", "AMD"),
            _relation("Jensen Huang", "led", "Nvidia"),
        ],
    )

    stats = graph_stats(graph)

    assert stats["node_count"] == 5
    assert stats["edge_count"] == 3
    assert stats["entity_type_counts"] == {"Organisation": 4, "Person": 1}
    assert stats["relation_type_counts"] == {"competes_with": 2, "led": 1}
    assert stats["weakly_connected_components"] == 2
    assert stats["largest_component_size"] == 4


def test_graph_stats_handles_empty_graph():
    import networkx as nx

    stats = graph_stats(nx.MultiDiGraph())

    assert stats["node_count"] == 0
    assert stats["edge_count"] == 0
    assert stats["weakly_connected_components"] == 0
    assert stats["largest_component_size"] == 0


def test_write_graph_csv_writes_nodes_and_edges(tmp_path):
    graph = build_graph(
        [_entity("Intel Corp."), _entity("intel corp", source_file="b.txt"), _entity("AMD")],
        [_relation("intel corp", "competes_with", "AMD", "Intel vs AMD", "b.txt", 3)],
    )
    nodes_path = tmp_path / "nodes.csv"
    edges_path = tmp_path / "edges.csv"

    write_graph_csv(graph, nodes_path, edges_path)

    nodes_text = nodes_path.read_text(encoding="utf-8")
    edges_text = edges_path.read_text(encoding="utf-8")
    assert "name,type,aliases,sources,type_conflict" in nodes_text
    assert "Intel Corp." in nodes_text
    assert "intel corp" in nodes_text
    assert "subject,relation,object,count,evidence,source_file,chunk_index,source_files" in edges_text
    assert "Intel Corp.,competes_with,AMD,1,Intel vs AMD,b.txt,3,b.txt" in edges_text


def test_sample_edges_is_deterministic_and_returns_edge_fields():
    graph = build_graph(
        [_entity("Intel"), _entity("AMD"), _entity("Nvidia")],
        [
            _relation("Intel", "competes_with", "AMD", "Intel vs AMD", "intel.txt", 0),
            _relation("Nvidia", "competes_with", "AMD", "Nvidia vs AMD", "nvidia.txt", 1),
        ],
    )

    first = sample_edges(graph, n=2, seed=42)
    second = sample_edges(graph, n=2, seed=42)

    assert first == second
    assert len(first) == 2
    assert {edge["source_file"] for edge in first} == {"intel.txt", "nvidia.txt"}
    for edge in first:
        assert set(edge) >= {
            "subject",
            "relation",
            "object",
            "evidence",
            "source_file",
            "source_files",
            "count",
        }


def test_sample_edges_joins_evidence_for_merged_edges():
    graph = build_graph(
        [_entity("Intel"), _entity("AMD")],
        [
            _relation("Intel", "competes_with", "AMD", "e1", "a.txt", 0),
            _relation("Intel", "competes_with", "AMD", "e2", "b.txt", 1),
        ],
    )

    sampled = sample_edges(graph, n=1, seed=42)

    assert len(sampled) == 1
    assert sampled[0]["evidence"] == "e1 | e2"
    assert sampled[0]["source_file"] == "a.txt"
    assert sampled[0]["source_files"] == ["a.txt", "b.txt"]
    assert sampled[0]["count"] == 2


def test_write_edge_sample_creates_markdown_table(tmp_path):
    edges = [
        {
            "subject": "Intel",
            "relation": "competes_with",
            "object": "AMD",
            "evidence": "Intel vs AMD | more",
            "source_file": "intel.txt",
            "source_files": ["intel.txt"],
            "count": 1,
        }
    ]
    path = tmp_path / "edge_sample.md"

    write_edge_sample(edges, path, seed=42)

    text = path.read_text(encoding="utf-8")
    assert "| subject | relation | object | evidence | source | Correct? |" in text
    assert "| Intel | competes_with | AMD | Intel vs AMD \\| more | intel.txt |  |" in text
