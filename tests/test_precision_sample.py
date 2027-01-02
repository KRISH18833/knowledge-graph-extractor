"""Tests for src.precision_sample (no pickle or network)."""

import csv

import networkx as nx
import pytest

from src.precision_sample import (
    PAIRED_COLUMNS,
    REVIEW_COLUMNS,
    sample_edges_for_review,
    score_paired_edges,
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


def _paired_row(
    subject,
    relation,
    obj,
    in_old,
    in_new,
    label,
    old_label="",
    new_label="",
    status="",
    relabel_note="",
):
    source_file = "source.txt"
    return {
        "key": f"{subject}|{relation}|{obj}|{source_file}",
        "subject": subject,
        "relation": relation,
        "object": obj,
        "source_file": source_file,
        "in_old": str(in_old).lower(),
        "in_new": str(in_new).lower(),
        "evidence_old": "old evidence" if in_old else "",
        "evidence_new": "new evidence" if in_new else "",
        "label": label,
        "note": "",
        "old_label": old_label,
        "old_note": "",
        "new_label": new_label,
        "new_note": "",
        "relabel_note": relabel_note,
        "status": status,
        "in_current_graph": "" if status == "removed" else "true",
        "in_current_extraction": "" if status == "removed" else "true",
        "presence_note": "",
    }


def test_score_paired_edges_computes_groups_and_shared_changes(tmp_path):
    path = tmp_path / "paired_edges.csv"
    rows = [
        _paired_row("A", "acquired", "B", True, True, "yes", "yes", "yes", "shared"),
        _paired_row(
            "C",
            "acquired",
            "D",
            True,
            True,
            "partial",
            "yes",
            "partial",
            "shared",
        ),
        _paired_row(
            "E", "founded", "F", True, True, "partial", "partial", "partial", "shared"
        ),
        _paired_row("G", "founded", "H", True, False, "yes", "yes", "", "old_only"),
        _paired_row(
            "I", "founded", "J", True, False, "partial", "partial", "", "old_only"
        ),
        _paired_row("K", "works_at", "L", False, True, "no", "", "no", "new_only"),
        _paired_row("M", "works_at", "N", False, True, "yes", "", "yes", "new_only"),
        _paired_row("O", "acquired", "P", True, False, "removed", "yes", "", "removed"),
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    result = score_paired_edges(path)

    assert result["total_edges"] == 8
    assert result["groups"] == {
        "shared": 3,
        "old_only": 2,
        "new_only": 2,
        "removed": 1,
    }
    assert result["old_only_total"] == 3

    assert result["old"]["total"] == 5
    assert result["old"]["counts"] == {"yes": 3, "partial": 2, "no": 0}
    assert result["old"]["strict_precision"] == pytest.approx(3 / 5)
    assert result["old"]["lenient_precision"] == pytest.approx(1.0)

    assert result["new"]["total"] == 5
    assert result["new"]["counts"] == {"yes": 2, "partial": 2, "no": 1}
    assert result["new"]["strict_precision"] == pytest.approx(2 / 5)
    assert result["new"]["lenient_precision"] == pytest.approx(4 / 5)

    shared = result["shared"]
    assert shared["total"] == 3
    assert shared["old"]["counts"] == {"yes": 2, "partial": 1, "no": 0}
    assert shared["old"]["strict_precision"] == pytest.approx(2 / 3)
    assert shared["old"]["lenient_precision"] == pytest.approx(1.0)
    assert shared["new"]["counts"] == {"yes": 1, "partial": 2, "no": 0}
    assert shared["new"]["strict_precision"] == pytest.approx(1 / 3)
    assert shared["new"]["lenient_precision"] == pytest.approx(1.0)
    assert shared["changed"] == 1
    assert shared["unchanged"] == 2
    assert shared["transitions"] == {"yes->partial": 1}
    assert shared["improved"] == 0
    assert shared["worsened"] == 1
    assert shared["label_changes"][0]["subject"] == "C"
