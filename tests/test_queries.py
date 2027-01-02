"""Tests for src.queries using a small hand-built MultiDiGraph."""

import logging

import networkx as nx

from src.queries import (
    most_connected,
    organisations_within_hops,
    relations_of,
    shortest_relationship_path,
)


def _add_node(graph, name, entity_type, aliases=None, sources=None):
    graph.add_node(
        name,
        name=name,
        type=entity_type,
        aliases=list(aliases or []),
        sources=list(sources or ["test.txt"]),
        type_conflict=False,
    )


def _add_edge(graph, subject, relation, obj, evidence, source="test.txt", chunk=0):
    graph.add_edge(
        subject,
        obj,
        key=relation,
        relation=relation,
        evidence=list(evidence),
        source_file=source,
        chunk_index=chunk,
        count=1,
        source_files=[source],
        chunk_indices=[chunk],
        evidence_records=[
            {"evidence": item, "source_file": source, "chunk_index": chunk}
            for item in evidence
        ],
    )


def build_test_graph():
    """Return a small MultiDiGraph with known distances and degrees."""
    graph = nx.MultiDiGraph()

    _add_node(graph, "Robert Noyce", "Person")
    _add_node(graph, "Gordon Moore", "Person")
    _add_node(graph, "Fairchild Semiconductor", "Organisation")
    _add_node(graph, "Intel", "Organisation")
    _add_node(graph, "AMD", "Organisation")
    _add_node(graph, "Altera", "Organisation")
    _add_node(graph, "ASML", "Organisation")
    _add_node(graph, "TSMC", "Organisation")
    _add_node(graph, "Santa Clara", "Place")
    _add_node(graph, "Orphan Org", "Organisation")

    # Robert Noyce -> Fairchild (1), Robert Noyce -> Intel (1),
    # Intel -> AMD (2 from Robert Noyce), Fairchild -> Santa Clara (2),
    # TSMC -> Santa Clara (so TSMC is 3 undirected steps from Robert Noyce).
    _add_edge(
        graph,
        "Robert Noyce",
        "works_at",
        "Fairchild Semiconductor",
        ["Robert Noyce of Fairchild Semiconductor"],
    )
    _add_edge(
        graph,
        "Robert Noyce",
        "founded",
        "Intel",
        ["Robert Noyce co-founded Intel"],
    )
    _add_edge(
        graph,
        "Intel",
        "competes_with",
        "AMD",
        ["Intel and AMD compete in the CPU market"],
    )
    _add_edge(
        graph,
        "Fairchild Semiconductor",
        "located_in",
        "Santa Clara",
        ["Fairchild Semiconductor was based in Santa Clara"],
    )
    _add_edge(
        graph,
        "TSMC",
        "located_in",
        "Santa Clara",
        ["TSMC has a Santa Clara office"],
    )
    _add_edge(
        graph,
        "Gordon Moore",
        "founded",
        "Intel",
        ["Gordon Moore co-founded Intel"],
    )
    _add_edge(
        graph,
        "Intel",
        "acquired",
        "Altera",
        ["Intel acquired Altera in 2015"],
    )
    _add_edge(
        graph,
        "Intel",
        "invested_in",
        "ASML",
        ["Intel invested in ASML"],
    )

    return graph


def test_organisations_within_hops_returns_only_organisations_within_limit():
    graph = build_test_graph()

    result = organisations_within_hops(graph, "Robert Noyce", hops=2)

    assert [item["name"] for item in result] == [
        "Fairchild Semiconductor",
        "Intel",
        "AMD",
        "ASML",
        "Altera",
    ]
    assert all(item["type"] == "Organisation" for item in result)
    assert [item["distance"] for item in result] == [1, 1, 2, 2, 2]
    assert [item["path"] for item in result] == [
        ["works_at"],
        ["founded"],
        ["founded", "competes_with"],
        ["founded", "invested_in"],
        ["founded", "acquired"],
    ]
    assert "TSMC" not in {item["name"] for item in result}
    assert "Santa Clara" not in {item["name"] for item in result}

    one_hop = organisations_within_hops(graph, "Robert Noyce", hops=1)
    assert [item["name"] for item in one_hop] == [
        "Fairchild Semiconductor",
        "Intel",
    ]
    assert all(item["distance"] == 1 for item in one_hop)


def test_organisations_within_hops_resolves_name_through_entity_key():
    graph = build_test_graph()

    result = organisations_within_hops(graph, "  robert   noyce ", hops=1)

    assert [item["name"] for item in result] == [
        "Fairchild Semiconductor",
        "Intel",
    ]


def test_organisations_within_hops_warns_and_returns_empty_for_unknown_person(caplog):
    graph = build_test_graph()

    with caplog.at_level(logging.WARNING):
        result = organisations_within_hops(graph, "Nobody Here", hops=2)

    assert result == []
    assert any("Nobody Here" in record.getMessage() for record in caplog.records)


def test_most_connected_ranks_highest_degree_first_and_respects_type_filter():
    graph = build_test_graph()

    organisations = most_connected(graph, n=10, entity_type="Organisation")

    assert organisations[0] == {
        "name": "Intel",
        "type": "Organisation",
        "in_degree": 2,
        "out_degree": 3,
        "degree": 5,
    }
    assert organisations[1]["name"] == "Fairchild Semiconductor"
    assert organisations[1]["degree"] == 2
    assert all(item["type"] == "Organisation" for item in organisations)
    assert "Santa Clara" not in {item["name"] for item in organisations}
    assert "Robert Noyce" not in {item["name"] for item in organisations}
    # Only the top n are returned.
    assert len(most_connected(graph, n=2, entity_type="Organisation")) == 2

    people = most_connected(graph, n=10, entity_type="Person")

    assert [item["name"] for item in people] == ["Robert Noyce", "Gordon Moore"]
    assert people[0]["in_degree"] == 0
    assert people[0]["out_degree"] == 2
    assert people[0]["degree"] == 2
    assert all(item["type"] == "Person" for item in people)


def test_most_connected_without_filter_includes_every_type():
    graph = build_test_graph()

    top = most_connected(graph, n=3)

    assert [item["name"] for item in top] == [
        "Intel",
        "Fairchild Semiconductor",
        "Robert Noyce",
    ]
    assert {item["type"] for item in top} == {"Organisation", "Person"}


def test_shortest_relationship_path_returns_steps_with_forward_direction():
    graph = build_test_graph()

    steps = shortest_relationship_path(graph, "Gordon Moore", "AMD")

    assert steps == [
        {
            "from": "Gordon Moore",
            "relation": "founded",
            "to": "Intel",
            "direction": "forward",
            "evidence": ["Gordon Moore co-founded Intel"],
        },
        {
            "from": "Intel",
            "relation": "competes_with",
            "to": "AMD",
            "direction": "forward",
            "evidence": ["Intel and AMD compete in the CPU market"],
        },
    ]


def test_shortest_relationship_path_marks_reversed_edges():
    graph = build_test_graph()

    steps = shortest_relationship_path(graph, "AMD", "Intel")

    assert steps == [
        {
            "from": "AMD",
            "relation": "competes_with",
            "to": "Intel",
            "direction": "reversed",
            "evidence": ["Intel and AMD compete in the CPU market"],
        }
    ]

    # Traversing TSMC -> Santa Clara (forward) -> Fairchild (reversed) -> Robert Noyce (reversed).
    steps = shortest_relationship_path(graph, "TSMC", "Fairchild Semiconductor")
    assert steps == [
        {
            "from": "TSMC",
            "relation": "located_in",
            "to": "Santa Clara",
            "direction": "forward",
            "evidence": ["TSMC has a Santa Clara office"],
        },
        {
            "from": "Santa Clara",
            "relation": "located_in",
            "to": "Fairchild Semiconductor",
            "direction": "reversed",
            "evidence": ["Fairchild Semiconductor was based in Santa Clara"],
        },
    ]


def test_shortest_relationship_path_returns_none_for_disconnected_nodes_and_warns():
    graph = build_test_graph()

    assert shortest_relationship_path(graph, "Intel", "Orphan Org") is None
    assert shortest_relationship_path(graph, "Intel", "Not A Node") is None
    assert shortest_relationship_path(graph, "Intel", "intel") == []


def test_relations_of_with_relation_filter_returns_only_that_relation():
    graph = build_test_graph()

    acquired = relations_of(graph, "Intel", relation="acquired")

    assert len(acquired) == 1
    assert acquired[0]["subject"] == "Intel"
    assert acquired[0]["relation"] == "acquired"
    assert acquired[0]["object"] == "Altera"
    assert acquired[0]["direction"] == "outgoing"
    assert acquired[0]["evidence"] == ["Intel acquired Altera in 2015"]
    assert acquired[0]["source_file"] == "test.txt"
    assert all(item["relation"] == "acquired" for item in acquired)

    incoming_founded = relations_of(graph, "intel", relation="founded")
    assert len(incoming_founded) == 2
    assert {item["subject"] for item in incoming_founded} == {
        "Robert Noyce",
        "Gordon Moore",
    }
    assert all(item["object"] == "Intel" for item in incoming_founded)
    assert all(item["direction"] == "incoming" for item in incoming_founded)

    no_match = relations_of(graph, "AMD", relation="acquired")
    assert no_match == []


def test_relations_of_without_filter_returns_both_directions():
    graph = build_test_graph()

    edges = relations_of(graph, "Intel")

    assert len(edges) == 5
    outgoing = [item for item in edges if item["direction"] == "outgoing"]
    incoming = [item for item in edges if item["direction"] == "incoming"]
    assert len(outgoing) == 3
    assert len(incoming) == 2
    assert {item["object"] for item in outgoing} == {"AMD", "Altera", "ASML"}
    assert {item["subject"] for item in incoming} == {"Robert Noyce", "Gordon Moore"}
    assert all(item["relation"] in {"competes_with", "acquired", "invested_in", "founded"} for item in edges)

    assert relations_of(graph, "Nobody Here") == []
