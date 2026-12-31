"""Build, persist and load the knowledge graph with NetworkX.

Run the build with::

    python -m src.build_graph
"""

from __future__ import annotations

import csv
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from . import config
from .schema import entity_key

OUTPUT_DIR = config.OUTPUT_DIR
EXTRACTIONS_DIR = OUTPUT_DIR / "extractions"
GRAPH_PATH = OUTPUT_DIR / "graph.gpickle"
NODES_CSV = OUTPUT_DIR / "graph_nodes.csv"
EDGES_CSV = OUTPUT_DIR / "graph_edges.csv"


def load_extractions(
    out_dir: Path | str = OUTPUT_DIR / "extractions",
) -> tuple[list[dict], list[dict]]:
    """Load every extraction JSON file and return combined entities and relations.

    Each item keeps its ``source_file``. If an item lacks one, it is filled in
    from the file-level ``source_file`` or the JSON filename.
    """
    out_dir = Path(out_dir)
    entities: list[dict] = []
    relations: list[dict] = []

    for path in sorted(out_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            continue
        default_source = data.get("source_file") or path.name

        for item in data.get("entities", []):
            if not isinstance(item, dict):
                continue
            entity = dict(item)
            if not entity.get("source_file"):
                entity["source_file"] = default_source
            entities.append(entity)

        for item in data.get("relations", []):
            if not isinstance(item, dict):
                continue
            relation = dict(item)
            if not relation.get("source_file"):
                relation["source_file"] = default_source
            relations.append(relation)

    return entities, relations


def _most_common(counter: Counter[str]) -> str:
    """Return the most common value; ties keep the first-seen value."""
    return counter.most_common(1)[0][0]


def merge_entities(entities: list[dict]) -> dict[str, dict]:
    """Group entity mentions by ``entity_key(name)``.

    For each group:
    - ``name`` is the most frequent surface form (ties keep the first seen).
    - ``type`` is the most frequent type (ties keep the first seen).
    - ``aliases`` holds every other surface form, sorted.
    - ``sources`` is the sorted list of unique source files.
    - ``type_conflict`` is true when more than one type was observed.

    Returns a dict keyed by the normalised entity key.
    """
    groups: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)

    for entity in entities:
        if not isinstance(entity, dict):
            continue
        name = entity.get("name")
        if not isinstance(name, str):
            continue
        name = name.strip()
        key = entity_key(name)
        if not name or not key:
            continue

        entity_type = entity.get("type")
        if not isinstance(entity_type, str) or not entity_type.strip():
            entity_type = "Unknown"
        else:
            entity_type = entity_type.strip()

        source = entity.get("source_file")
        if not isinstance(source, str) or not source.strip():
            source = None
        groups[key].append((name, entity_type, source))

    merged: dict[str, dict] = {}
    for key, rows in groups.items():
        surface_counts = Counter(name for name, _type, _source in rows)
        type_counts = Counter(entity_type for _name, entity_type, _source in rows)

        canonical_name = _most_common(surface_counts)
        canonical_type = _most_common(type_counts)
        aliases = sorted(name for name in surface_counts if name != canonical_name)
        sources = sorted({source for _name, _type, source in rows if source})

        merged[key] = {
            "name": canonical_name,
            "type": canonical_type,
            "aliases": aliases,
            "sources": sources,
            "type_conflict": len(type_counts) > 1,
        }

    return merged


def build_graph(entities: list[dict], relations: list[dict]) -> nx.MultiDiGraph:
    """Build a ``MultiDiGraph`` from raw entity mentions and relations.

    Nodes are keyed by canonical entity name and carry ``name``, ``type``,
    ``aliases``, ``sources`` and ``type_conflict`` attributes. Relation
    endpoints are resolved through ``entity_key`` to the canonical node name.

    Relations with an endpoint that is not in the graph are skipped and counted
    in ``graph.graph["skipped_relations"]``. Exact duplicate edges (same
    subject, relation and object) are merged into one edge whose edge key is
    the relation type; the merged edge has ``relation``, ``evidence`` (a list
    of evidence strings), ``source_file`` and ``chunk_index`` (from the first
    occurrence), ``count`` and the extra provenance lists ``source_files``,
    ``chunk_indices`` and ``evidence_records``.
    """
    merged = merge_entities(entities)
    graph = nx.MultiDiGraph()
    name_by_key: dict[str, str] = {}

    for key, info in merged.items():
        canonical_name = info["name"]
        graph.add_node(
            canonical_name,
            name=canonical_name,
            type=info["type"],
            aliases=list(info["aliases"]),
            sources=list(info["sources"]),
            type_conflict=bool(info["type_conflict"]),
        )
        name_by_key[key] = canonical_name

    skipped = 0
    for relation in relations:
        if not isinstance(relation, dict):
            skipped += 1
            continue

        subject = relation.get("subject")
        relation_type = relation.get("relation")
        obj = relation.get("object")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (subject, relation_type, obj)
        ):
            skipped += 1
            continue

        subject_node = name_by_key.get(entity_key(subject))
        object_node = name_by_key.get(entity_key(obj))
        if subject_node is None or object_node is None:
            skipped += 1
            continue

        relation_type = relation_type.strip()
        evidence = relation.get("evidence", "")
        if not isinstance(evidence, str):
            evidence = "" if evidence is None else str(evidence)
        evidence = evidence.strip()
        source_file = relation.get("source_file")
        chunk_index = relation.get("chunk_index")
        record = {
            "evidence": evidence,
            "source_file": source_file,
            "chunk_index": chunk_index,
        }

        if graph.has_edge(subject_node, object_node, key=relation_type):
            edge = graph[subject_node][object_node][relation_type]
            edge["count"] += 1
            edge["evidence"].append(evidence)
            edge["evidence_records"].append(record)
            if source_file not in edge["source_files"]:
                edge["source_files"].append(source_file)
            edge["chunk_indices"].append(chunk_index)
        else:
            graph.add_edge(
                subject_node,
                object_node,
                key=relation_type,
                relation=relation_type,
                evidence=[evidence],
                source_file=source_file,
                chunk_index=chunk_index,
                count=1,
                source_files=[source_file],
                chunk_indices=[chunk_index],
                evidence_records=[record],
            )

    graph.graph["skipped_relations"] = skipped
    return graph


def save_graph(
    graph: nx.MultiDiGraph,
    path: Path | str = OUTPUT_DIR / "graph.gpickle",
) -> None:
    """Persist ``graph`` with pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(
    path: Path | str = OUTPUT_DIR / "graph.gpickle",
) -> nx.MultiDiGraph:
    """Load a graph previously saved with :func:`save_graph`."""
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _joined(values) -> str:
    if not values:
        return ""
    return " | ".join(str(value) for value in values if value is not None)


def write_graph_csv(
    graph: nx.MultiDiGraph,
    nodes_path: Path | str = OUTPUT_DIR / "graph_nodes.csv",
    edges_path: Path | str = OUTPUT_DIR / "graph_edges.csv",
) -> None:
    """Write node and edge CSV files for inspection."""
    nodes_path = Path(nodes_path)
    edges_path = Path(edges_path)
    nodes_path.parent.mkdir(parents=True, exist_ok=True)
    edges_path.parent.mkdir(parents=True, exist_ok=True)

    with nodes_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "type", "aliases", "sources", "type_conflict"])
        for node, data in sorted(graph.nodes(data=True), key=lambda item: item[0]):
            writer.writerow(
                [
                    data.get("name", node),
                    data.get("type", ""),
                    _joined(data.get("aliases", [])),
                    _joined(data.get("sources", [])),
                    data.get("type_conflict", False),
                ]
            )

    rows = []
    for subject, obj, data in graph.edges(data=True):
        rows.append(
            (
                subject,
                data.get("relation", ""),
                obj,
                data.get("count", 1),
                _joined(data.get("evidence", [])),
                data.get("source_file", ""),
                data.get("chunk_index", ""),
                _joined(data.get("source_files", [])),
            )
        )
    rows.sort(key=lambda row: (row[0], row[1], row[2]))

    with edges_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "subject",
                "relation",
                "object",
                "count",
                "evidence",
                "source_file",
                "chunk_index",
                "source_files",
            ]
        )
        writer.writerows(rows)


def graph_stats(graph: nx.MultiDiGraph) -> dict:
    """Return summary statistics for ``graph``."""
    entity_type_counts = Counter(
        data.get("type", "Unknown") for _node, data in graph.nodes(data=True)
    )
    relation_type_counts = Counter(
        data.get("relation", "Unknown") for _u, _v, data in graph.edges(data=True)
    )

    if graph.number_of_nodes():
        components = list(nx.weakly_connected_components(graph))
        component_count = len(components)
        largest_component_size = max(len(component) for component in components)
    else:
        component_count = 0
        largest_component_size = 0

    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "entity_type_counts": dict(sorted(entity_type_counts.items())),
        "relation_type_counts": dict(sorted(relation_type_counts.items())),
        "weakly_connected_components": component_count,
        "largest_component_size": largest_component_size,
    }


def main() -> None:
    entities, relations = load_extractions()
    graph = build_graph(entities, relations)
    save_graph(graph)
    write_graph_csv(graph)

    stats = graph_stats(graph)
    type_conflicts = sum(
        1 for _node, data in graph.nodes(data=True) if data.get("type_conflict")
    )
    skipped = graph.graph.get("skipped_relations", 0)

    print(f"Loaded {len(entities)} entity mentions and {len(relations)} relations")
    print()
    print("Graph stats:")
    print(f"  node count: {stats['node_count']}")
    print(f"  edge count: {stats['edge_count']}")
    print(
        "  weakly connected components: "
        f"{stats['weakly_connected_components']}"
    )
    print(f"  largest component size: {stats['largest_component_size']}")
    print("  entity type counts:")
    for entity_type, count in stats["entity_type_counts"].items():
        print(f"    {entity_type}: {count}")
    print("  relation type counts:")
    for relation_type, count in stats["relation_type_counts"].items():
        print(f"    {relation_type}: {count}")
    print()
    print(f"Type conflicts: {type_conflicts}")
    print(f"Relations skipped for missing endpoints: {skipped}")
    print()
    print(f"Saved graph to: {GRAPH_PATH}")
    print(f"Wrote node CSV to: {NODES_CSV}")
    print(f"Wrote edge CSV to: {EDGES_CSV}")


if __name__ == "__main__":
    main()
