"""Measure graph precision on a reproducible stratified edge sample.

Run with::

    python -m src.precision_sample              # create results/precision_review.csv
    python -m src.precision_sample --score      # score the labelled sheet
    python -m src.precision_sample --score-paired  # score results/paired_edges.csv

The sample is stratified so that every relation type present in the graph
contributes at least three edges when it has that many; the remaining slots are
filled randomly from the unselected edges.  ``--score`` accepts only the labels
``yes``, ``partial`` and ``no`` (case-insensitive).  ``--score-paired`` compares
the old and new labelled samples on the union of their edges, excluding edges
marked ``removed`` from the precision calculation.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from . import config
from .build_graph import load_graph

REVIEW_SHEET_PATH = config.RESULTS_DIR / "precision_review.csv"
PAIRED_EDGES_PATH = config.RESULTS_DIR / "paired_edges.csv"
SAMPLE_N = 100
SAMPLE_SEED = 7
MIN_PER_RELATION = 3
VALID_LABELS = ("yes", "partial", "no")
REVIEW_COLUMNS = [
    "id",
    "subject",
    "relation",
    "object",
    "evidence",
    "source_file",
    "label",
    "note",
]
PAIRED_COLUMNS = [
    "key",
    "subject",
    "relation",
    "object",
    "source_file",
    "in_old",
    "in_new",
    "evidence_old",
    "evidence_new",
    "label",
    "note",
    "old_label",
    "old_note",
    "new_label",
    "new_note",
    "relabel_note",
    "status",
    "in_current_graph",
    "in_current_extraction",
    "presence_note",
]


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _evidence_text(data: dict) -> str:
    evidence = data.get("evidence", "")
    if isinstance(evidence, (list, tuple)):
        parts = [_clean_text(item) for item in evidence]
        return " | ".join(part for part in parts if part)
    return _clean_text(evidence)


def _source_list(data: dict) -> list[str]:
    sources = data.get("source_files")
    if isinstance(sources, (list, tuple)):
        unique: list[str] = []
        for source in sources:
            if isinstance(source, str) and source and source not in unique:
                unique.append(source)
        if unique:
            return unique
    source_file = data.get("source_file")
    if isinstance(source_file, str) and source_file:
        return [source_file]
    return []


def sample_edges_for_review(
    graph, n: int = SAMPLE_N, seed: int = SAMPLE_SEED
) -> list[dict]:
    """Return a reproducible stratified sample of ``n`` unique graph edges.

    Edges are sorted by ``(subject, relation, object)`` before sampling so the
    result is independent of graph insertion order.  Each relation type gets
    at least ``min(3, number of edges of that type)`` sampled edges (subject to
    the overall budget ``n``); any remaining slots are filled by random
    sampling from the unselected edges.

    Each returned dict contains ``subject``, ``relation``, ``object``,
    ``evidence``, ``source_file`` and ``count``.  For merged edges ``evidence``
    joins all evidence strings with ``" | "`` and ``source_file`` is the first
    contributing source file.
    """
    edges: list[dict] = []
    for subject, obj, data in graph.edges(data=True):
        sources = _source_list(data)
        edges.append(
            {
                "subject": subject,
                "relation": data.get("relation", ""),
                "object": obj,
                "evidence": _evidence_text(data),
                "source_file": sources[0] if sources else "",
                "count": data.get("count", 1),
            }
        )

    edges.sort(key=lambda edge: (edge["subject"], edge["relation"], edge["object"]))
    n = max(0, min(n, len(edges)))
    if n == 0:
        return []

    rng = random.Random(seed)
    by_relation: dict[str, list[dict]] = {}
    for edge in edges:
        by_relation.setdefault(edge["relation"], []).append(edge)
    relations = sorted(by_relation)

    quotas = {
        relation: min(MIN_PER_RELATION, len(by_relation[relation]))
        for relation in relations
    }
    if sum(quotas.values()) > n:
        # The requested sample is smaller than the total minimum quota; hand
        # out the limited slots round-robin so the result stays deterministic.
        quotas = {relation: 0 for relation in relations}
        remaining = n
        while remaining > 0:
            progressed = False
            for relation in relations:
                if remaining == 0:
                    break
                cap = min(MIN_PER_RELATION, len(by_relation[relation]))
                if quotas[relation] < cap:
                    quotas[relation] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break

    selected: list[dict] = []
    for relation in relations:
        quota = quotas[relation]
        if quota:
            selected.extend(rng.sample(by_relation[relation], quota))

    selected_keys = {
        (edge["subject"], edge["relation"], edge["object"]) for edge in selected
    }
    remaining_pool = [
        edge
        for edge in edges
        if (edge["subject"], edge["relation"], edge["object"]) not in selected_keys
    ]
    needed = n - len(selected)
    if needed > 0:
        selected.extend(rng.sample(remaining_pool, needed))

    selected.sort(key=lambda edge: (edge["relation"], edge["subject"], edge["object"]))
    return selected


def write_review_sheet(
    sample: list[dict], path: Path | str = REVIEW_SHEET_PATH
) -> Path:
    """Write the sample to CSV with empty ``label`` and ``note`` columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for index, edge in enumerate(sample, start=1):
            writer.writerow(
                {
                    "id": index,
                    "subject": edge.get("subject", ""),
                    "relation": edge.get("relation", ""),
                    "object": edge.get("object", ""),
                    "evidence": edge.get("evidence", ""),
                    "source_file": edge.get("source_file", ""),
                    "label": "",
                    "note": "",
                }
            )
    return path


def _precision(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def score_precision(path: Path | str = REVIEW_SHEET_PATH) -> dict:
    """Score a labelled review CSV and return counts and precision metrics.

    Labels must be ``yes``, ``partial`` or ``no`` (case-insensitive, surrounding
    whitespace ignored).  Strict precision is ``yes / total`` and lenient
    precision is ``(yes + partial) / total``.  Raises ``ValueError`` if any row
    has an empty or unrecognised label.
    """
    path = Path(path)
    counts = {"yes": 0, "partial": 0, "no": 0}
    per_relation_counts: dict[str, dict[str, int]] = {}

    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "label" not in fieldnames:
            raise ValueError(f"Review sheet {path} has no 'label' column")
        for row_number, row in enumerate(reader, start=2):
            raw_label = row.get("label")
            label = (raw_label or "").strip().lower()
            row_id = (row.get("id") or str(row_number - 1)).strip()
            if label not in VALID_LABELS:
                raise ValueError(
                    f"Row {row_id} has empty or unrecognised label {raw_label!r}; "
                    "expected one of: yes, partial, no"
                )
            relation = (row.get("relation") or "").strip()
            counts[label] += 1
            bucket = per_relation_counts.setdefault(
                relation, {"yes": 0, "partial": 0, "no": 0}
            )
            bucket[label] += 1

    total = sum(counts.values())
    yes = counts["yes"]
    partial = counts["partial"]
    no = counts["no"]

    per_relation: dict[str, dict] = {}
    for relation in sorted(per_relation_counts):
        bucket = per_relation_counts[relation]
        relation_total = sum(bucket.values())
        relation_yes = bucket["yes"]
        relation_partial = bucket["partial"]
        per_relation[relation] = {
            "total": relation_total,
            "counts": dict(bucket),
            "yes": relation_yes,
            "partial": relation_partial,
            "no": bucket["no"],
            "strict_precision": _precision(relation_yes, relation_total),
            "lenient_precision": _precision(
                relation_yes + relation_partial, relation_total
            ),
        }

    return {
        "total": total,
        "counts": counts,
        "yes": yes,
        "partial": partial,
        "no": no,
        "strict_precision": _precision(yes, total),
        "lenient_precision": _precision(yes + partial, total),
        "per_relation": per_relation,
    }


def _parse_inclusion(value: object) -> bool:
    return _clean_text(value).lower() in {"true", "1", "yes", "y"}


def _paired_precision_block(rows: list[dict], label_key: str) -> dict:
    counts = {"yes": 0, "partial": 0, "no": 0}
    for row in rows:
        label = row[label_key]
        if label not in VALID_LABELS:
            raise ValueError(
                f"Row {row['row_number']} ({row['key']}) has empty or "
                f"unrecognised {label_key} {label!r}; expected one of: "
                "yes, partial, no"
            )
        counts[label] += 1
    total = sum(counts.values())
    yes = counts["yes"]
    partial = counts["partial"]
    return {
        "total": total,
        "counts": counts,
        "yes": yes,
        "partial": partial,
        "no": counts["no"],
        "strict_precision": _precision(yes, total),
        "lenient_precision": _precision(yes + partial, total),
    }


def score_paired_edges(path: Path | str = PAIRED_EDGES_PATH) -> dict:
    """Compare old and new labelled samples over the union of their edges.

    The paired sheet has one row per unique ``(subject, relation, object,
    source_file)`` edge.  ``in_old`` and ``in_new`` record which sample(s)
    contain it.  Rows with ``label == "removed"`` (or ``status == "removed"``)
    are excluded from all precision calculations.  For the old and new
    extractions, precision is computed over the rows present in that extraction
    only: an edge found only in the other extraction is treated as not present,
    not as wrong.  Shared rows compare the old and new labels directly.
    """
    path = Path(path)
    parsed_rows: list[dict] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing = {"in_old", "in_new", "label"} - set(fieldnames)
        if missing:
            raise ValueError(
                f"Paired sheet {path} is missing columns: {', '.join(sorted(missing))}"
            )
        for row_number, row in enumerate(reader, start=2):
            in_old = _parse_inclusion(row.get("in_old"))
            in_new = _parse_inclusion(row.get("in_new"))
            raw_label = _clean_text(row.get("label")).lower()
            status = _clean_text(row.get("status")).lower()
            removed = status == "removed" or raw_label == "removed"
            if removed:
                group = "removed"
            elif in_old and in_new:
                group = "shared"
            elif in_old:
                group = "old_only"
            elif in_new:
                group = "new_only"
            else:
                raise ValueError(
                    f"Row {row_number} is in neither sheet and is not marked removed"
                )

            old_label = _clean_text(row.get("old_label")).lower()
            if not old_label and in_old and not removed:
                old_label = raw_label
            new_label = _clean_text(row.get("new_label")).lower()
            if not new_label and in_new and not removed:
                new_label = raw_label

            subject = _clean_text(row.get("subject"))
            relation = _clean_text(row.get("relation"))
            obj = _clean_text(row.get("object"))
            source_file = _clean_text(row.get("source_file"))
            key = _clean_text(row.get("key")) or "|".join(
                (subject, relation, obj, source_file)
            )
            parsed_rows.append(
                {
                    "row_number": row_number,
                    "key": key,
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "source_file": source_file,
                    "in_old": in_old,
                    "in_new": in_new,
                    "removed": removed,
                    "group": group,
                    "old_label": old_label,
                    "new_label": new_label,
                    "relabel_note": _clean_text(row.get("relabel_note")),
                }
            )

    groups = {"shared": 0, "old_only": 0, "new_only": 0, "removed": 0}
    for row in parsed_rows:
        groups[row["group"]] += 1

    old_rows = [
        row for row in parsed_rows if row["in_old"] and not row["removed"]
    ]
    new_rows = [
        row for row in parsed_rows if row["in_new"] and not row["removed"]
    ]
    shared_rows = [row for row in parsed_rows if row["group"] == "shared"]

    old_precision = _paired_precision_block(old_rows, "old_label")
    new_precision = _paired_precision_block(new_rows, "new_label")
    shared_old = _paired_precision_block(shared_rows, "old_label")
    shared_new = _paired_precision_block(shared_rows, "new_label")

    rank = {"no": 0, "partial": 1, "yes": 2}
    transitions: dict[str, int] = {}
    label_changes: list[dict] = []
    improved = 0
    worsened = 0
    for row in shared_rows:
        old_label = row["old_label"]
        new_label = row["new_label"]
        if old_label == new_label:
            continue
        transition = f"{old_label}->{new_label}"
        transitions[transition] = transitions.get(transition, 0) + 1
        if rank[new_label] > rank[old_label]:
            improved += 1
        elif rank[new_label] < rank[old_label]:
            worsened += 1
        label_changes.append(
            {
                "key": row["key"],
                "subject": row["subject"],
                "relation": row["relation"],
                "object": row["object"],
                "source_file": row["source_file"],
                "old_label": old_label,
                "new_label": new_label,
                "relabel_note": row["relabel_note"],
            }
        )
    label_changes.sort(key=lambda change: change["key"])

    return {
        "path": str(path),
        "total_edges": len(parsed_rows),
        "groups": groups,
        "old_only_total": groups["old_only"] + groups["removed"],
        "old": old_precision,
        "new": new_precision,
        "shared": {
            "total": len(shared_rows),
            "old": shared_old,
            "new": shared_new,
            "changed": len(label_changes),
            "unchanged": len(shared_rows) - len(label_changes),
            "transitions": dict(sorted(transitions.items())),
            "improved": improved,
            "worsened": worsened,
            "label_changes": label_changes,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Create or score the stratified graph precision review sheet."
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="score the existing labelled results/precision_review.csv",
    )
    parser.add_argument(
        "--score-paired",
        action="store_true",
        help="score results/paired_edges.csv as a paired old-vs-new comparison",
    )
    parser.add_argument("--n", type=int, default=SAMPLE_N)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--path", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.score_paired:
        path = args.path or PAIRED_EDGES_PATH
        result = score_paired_edges(path)
        print(f"Paired precision comparison: {path}")
        print(f"Total union edges: {result['total_edges']}")
        groups = result["groups"]
        print(
            f"Groups: shared={groups['shared']}, "
            f"old_only={groups['old_only']}, new_only={groups['new_only']}, "
            f"removed={groups['removed']} "
            f"(old_only total including removed={result['old_only_total']})"
        )
        for name in ("old", "new"):
            block = result[name]
            counts = block["counts"]
            print(
                f"{name.title()}: {block['total']} present edges; "
                f"yes={counts['yes']}, partial={counts['partial']}, "
                f"no={counts['no']}; "
                f"strict={block['strict_precision']:.4f} "
                f"({block['yes']}/{block['total']}); "
                f"lenient={block['lenient_precision']:.4f} "
                f"({block['yes'] + block['partial']}/{block['total']})"
            )
        shared = result["shared"]
        print(
            f"Shared subset: {shared['total']} edges; "
            f"changed={shared['changed']}, unchanged={shared['unchanged']}, "
            f"improved={shared['improved']}, worsened={shared['worsened']}"
        )
        if shared["transitions"]:
            print(
                "Transitions: "
                + ", ".join(
                    f"{transition}={count}"
                    for transition, count in shared["transitions"].items()
                )
            )
        for name in ("old", "new"):
            block = shared[name]
            counts = block["counts"]
            print(
                f"Shared {name.title()}: "
                f"yes={counts['yes']}, partial={counts['partial']}, "
                f"no={counts['no']}; "
                f"strict={block['strict_precision']:.4f} "
                f"({block['yes']}/{block['total']}); "
                f"lenient={block['lenient_precision']:.4f} "
                f"({block['yes'] + block['partial']}/{block['total']})"
            )
        return

    if args.score:
        path = args.path or REVIEW_SHEET_PATH
        result = score_precision(path)
        counts = result["counts"]
        print(f"Precision review: {path}")
        print(f"Total labelled edges: {result['total']}")
        print(
            f"Counts: yes={counts['yes']}, partial={counts['partial']}, "
            f"no={counts['no']}"
        )
        print(
            f"Strict precision: {result['strict_precision']:.4f} "
            f"({result['yes']}/{result['total']})"
        )
        print(
            f"Lenient precision: {result['lenient_precision']:.4f} "
            f"({result['yes'] + result['partial']}/{result['total']})"
        )
        print("\nPer-relation precision:")
        print(
            f"{'relation':<16} {'total':>5} {'yes':>4} {'partial':>7} "
            f"{'no':>3} {'strict':>7} {'lenient':>8}"
        )
        for relation, stats in result["per_relation"].items():
            print(
                f"{relation:<16} {stats['total']:>5} {stats['yes']:>4} "
                f"{stats['partial']:>7} {stats['no']:>3} "
                f"{stats['strict_precision']:>7.4f} "
                f"{stats['lenient_precision']:>8.4f}"
            )
        return

    graph = load_graph()
    sample = sample_edges_for_review(graph, n=args.n, seed=args.seed)
    path = write_review_sheet(sample, args.path or REVIEW_SHEET_PATH)
    print(
        f"Sampled {len(sample)} of {graph.number_of_edges()} edges "
        f"(seed {args.seed}) and wrote {path}"
    )


if __name__ == "__main__":
    main()
