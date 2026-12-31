"""Sample graph edges for manual quality checking.

Run with::

    python -m src.quality

Prints the sampled edges and writes a markdown table to
``results/edge_sample.md`` with an empty ``Correct?`` column for manual
labelling.
"""

from __future__ import annotations

import random
from pathlib import Path

from . import config
from .build_graph import load_graph

EDGE_SAMPLE_PATH = config.RESULTS_DIR / "edge_sample.md"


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


def sample_edges(graph, n: int = 20, seed: int = 42) -> list[dict]:
    """Pick ``n`` random edges from ``graph`` deterministically.

    Edges are sorted by ``(subject, relation, object)`` before sampling so the
    result does not depend on insertion order. Each returned dict has
    ``subject``, ``relation``, ``object``, ``evidence``, ``source_file``,
    ``source_files`` and ``count`` keys. For merged edges, ``evidence`` joins
    the evidence strings with ``" | "`` and ``source_files`` lists every source
    file that contributed one.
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
                "source_files": sources,
                "count": data.get("count", 1),
            }
        )

    edges.sort(key=lambda edge: (edge["subject"], edge["relation"], edge["object"]))
    rng = random.Random(seed)
    if n >= len(edges):
        return edges
    return rng.sample(edges, n)


def _escape_cell(value: object) -> str:
    text = _clean_text(value)
    return text.replace("|", "\\|")


def write_edge_sample(
    edges: list[dict],
    path: Path | str = EDGE_SAMPLE_PATH,
    *,
    seed: int = 42,
) -> Path:
    """Write the sampled edges to a markdown table with a blank ``Correct?`` column."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Edge quality sample",
        "",
        f"Random sample of {len(edges)} edges from `output/graph.gpickle` (seed {seed}).",
        "For merged edges, evidence strings are joined with ` | ` and all source files are listed.",
        "",
        "| subject | relation | object | evidence | source | Correct? |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for edge in edges:
        sources = edge.get("source_files") or (
            [edge["source_file"]] if edge.get("source_file") else []
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_cell(edge.get("subject", "")),
                    _escape_cell(edge.get("relation", "")),
                    _escape_cell(edge.get("object", "")),
                    _escape_cell(edge.get("evidence", "")),
                    _escape_cell(", ".join(sources)),
                    "",
                ]
            )
            + " |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    graph = load_graph()
    edges = sample_edges(graph, n=20, seed=42)

    print(f"Sampled {len(edges)} of {graph.number_of_edges()} edges (seed 42):")
    for index, edge in enumerate(edges, 1):
        print(f"\n{index}. {edge['subject']} -[{edge['relation']}]-> {edge['object']}")
        print(f"   evidence: {edge['evidence']}")
        print(f"   source: {', '.join(edge['source_files'])}")
        if edge.get("count", 1) > 1:
            print(f"   merged occurrences: {edge['count']}")

    path = write_edge_sample(edges)
    print(f"\nWrote {len(edges)} sampled edges to {path}")


if __name__ == "__main__":
    main()
