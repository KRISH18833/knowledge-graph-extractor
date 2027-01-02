"""Measure graph precision on a reproducible stratified edge sample.

Run with::

    python -m src.precision_sample          # create results/precision_review.csv
    python -m src.precision_sample --score  # score the labelled sheet

The sample is stratified so that every relation type present in the graph
contributes at least three edges when it has that many; the remaining slots are
filled randomly from the unselected edges.  ``--score`` accepts only the labels
``yes``, ``partial`` and ``no`` (case-insensitive).
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from . import config
from .build_graph import load_graph

REVIEW_SHEET_PATH = config.RESULTS_DIR / "precision_review.csv"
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Create or score the stratified graph precision review sheet."
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="score the existing labelled results/precision_review.csv",
    )
    parser.add_argument("--n", type=int, default=SAMPLE_N)
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED)
    parser.add_argument("--path", type=Path, default=REVIEW_SHEET_PATH)
    args = parser.parse_args(argv)

    if args.score:
        result = score_precision(args.path)
        counts = result["counts"]
        print(f"Precision review: {args.path}")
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
    path = write_review_sheet(sample, args.path)
    print(
        f"Sampled {len(sample)} of {graph.number_of_edges()} edges "
        f"(seed {args.seed}) and wrote {path}"
    )


if __name__ == "__main__":
    main()
