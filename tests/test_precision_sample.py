"""Tests for src.precision_sample (no pickle or network)."""

import csv

import networkx as nx
import pytest

from src.precision_sample import (
    REVIEW_COLUMNS,
    sample_edges_for_review,
    score_precision,
    write_review_sheet,
)


def _edge(graph, subject, relation, obj, evidence, source_file="source.txt", count=1):
    graph.add_node(subject)
    graph.add_node(obj)
    graph.add_edge(
        subject,
        obj,
        key=relation,
        relation=relation,
        evidence=[evidence],
        source_file=source_file,
        source_files=[source_file],
        count=count,
    )


def _small_graph():
    graph = nx.MultiDiGraph()
    # acquired: 5 edges, competes_with: 4, founded: 3, works_at: 2
    for index in range(5):
        _edge(graph, "A", "acquired", f"B{index}", f"A acquired B{index}")
    for index in range(4):
        _edge(graph, "C", "competes_with", f"D{index}", f"C competes with D{index}")
    for index in range(3):
        _edge(graph, "E", "founded", f"F{index}", f"E founded F{index}")
    for index in range(2):
        _edge(graph, "G", "works_at", f"H{index}", f"G works at H{index}")
    return graph


def test_sample_is_reproducible_with_same_seed():
    graph = _small_graph()

    first = sample_edges_for_review(graph, n=10, seed=7)
    second = sample_edges_for_review(graph, n=10, seed=7)

    assert first == second
    assert len(first) == 10
    triples = [(e["subject"], e["relation"], e["object"]) for e in first]
    assert len(set(triples)) == 10
    for edge in first:
        assert set(edge) >= {
            "subject",
            "relation",
            "object",
            "evidence",
            "source_file",
            "count",
        }


def test_sample_represents_each_relation_type_at_least_three_when_available():
    graph = _small_graph()

    sample = sample_edges_for_review(graph, n=12, seed=7)

    counts = {}
    for edge in sample:
        counts[edge["relation"]] = counts.get(edge["relation"], 0) + 1
    assert counts["acquired"] >= 3
    assert counts["competes_with"] >= 3
    assert counts["founded"] >= 3
    assert counts["works_at"] == 2  # only 2 exist in the graph
    assert len(sample) == 12


def test_write_review_sheet_writes_empty_label_and_note_columns(tmp_path):
    graph = _small_graph()
    sample = sample_edges_for_review(graph, n=5, seed=7)
    path = tmp_path / "review.csv"

    write_review_sheet(sample, path)

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == REVIEW_COLUMNS
        rows = list(reader)
    assert len(rows) == 5
    assert [row["id"] for row in rows] == ["1", "2", "3", "4", "5"]
    assert all(row["label"] == "" for row in rows)
    assert all(row["note"] == "" for row in rows)


def test_score_precision_computes_strict_and_lenient_precision(tmp_path):
    path = tmp_path / "review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        rows = [
            ("1", "acquired", "YES", ""),
            ("2", "acquired", "Yes", ""),
            ("3", "acquired", "Partial", "agreement only"),
            ("4", "acquired", "NO", "reversed"),
            ("5", "founded", "yes", ""),
            ("6", "founded", "partial", "spun off"),
            ("7", "founded", " partial ", "imprecise"),
            ("8", "founded", "No", "unsupported"),
        ]
        for row_id, relation, label, note in rows:
            writer.writerow(
                {
                    "id": row_id,
                    "subject": "S",
                    "relation": relation,
                    "object": "O",
                    "evidence": "evidence",
                    "source_file": "source.txt",
                    "label": label,
                    "note": note,
                }
            )

    result = score_precision(path)

    assert result["counts"] == {"yes": 3, "partial": 3, "no": 2}
    assert result["total"] == 8
    assert result["strict_precision"] == pytest.approx(3 / 8)
    assert result["lenient_precision"] == pytest.approx(6 / 8)
    assert result["per_relation"]["acquired"]["strict_precision"] == pytest.approx(2 / 4)
    assert result["per_relation"]["acquired"]["lenient_precision"] == pytest.approx(3 / 4)
    assert result["per_relation"]["founded"]["strict_precision"] == pytest.approx(1 / 4)
    assert result["per_relation"]["founded"]["lenient_precision"] == pytest.approx(3 / 4)


def test_score_precision_raises_on_unrecognised_label(tmp_path):
    path = tmp_path / "review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "id": "1",
                "subject": "S",
                "relation": "acquired",
                "object": "O",
                "evidence": "evidence",
                "source_file": "source.txt",
                "label": "maybe",
                "note": "",
            }
        )

    with pytest.raises(ValueError, match="unrecognised label"):
        score_precision(path)


def test_score_precision_raises_on_empty_label(tmp_path):
    path = tmp_path / "review.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "id": "1",
                "subject": "S",
                "relation": "acquired",
                "object": "O",
                "evidence": "evidence",
                "source_file": "source.txt",
                "label": "",
                "note": "",
            }
        )

    with pytest.raises(ValueError, match="empty or unrecognised label"):
        score_precision(path)
