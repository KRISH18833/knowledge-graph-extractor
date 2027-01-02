"""Query the knowledge graph: entity lookup, neighbourhoods and paths.

Every query returns plain Python data (lists, dicts, strings) rather than
printed text. Graph edges are expected to follow the format produced by
``src.build_graph``: a ``MultiDiGraph`` whose edges carry ``relation``,
``evidence`` (a list of strings), ``source_file`` and ``chunk_index``.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

import networkx as nx

from .schema import entity_key

logger = logging.getLogger(__name__)


def resolve_node(graph: nx.Graph, name: str) -> Any | None:
    """Resolve ``name`` to a node of ``graph`` through ``entity_key``.

    Returns the node identifier, or ``None`` when no node matches.
    """
    if not isinstance(name, str):
        return None
    key = entity_key(name)
    if not key:
        return None
    for node in graph.nodes:
        if entity_key(str(node)) == key:
            return node
    return None


def _evidence_list(data: dict) -> list[str]:
    """Return an edge's evidence as a list of non-empty strings."""
    evidence = data.get("evidence", [])
    if evidence is None:
        return []
    if isinstance(evidence, str):
        text = evidence.strip()
        return [text] if text else []
    if isinstance(evidence, (list, tuple)):
        result: list[str] = []
        for item in evidence:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                result.append(text)
        return result
    text = str(evidence).strip()
    return [text] if text else []


def _relation_label(data: dict, key: Any) -> str:
    label = data.get("relation")
    if label is None:
        label = key
    return str(label)


def _neighbor_steps(
    graph: nx.Graph, node: Any
) -> list[tuple[Any, str, str, dict]]:
    """Return undirected traversal candidates from ``node``.

    Each candidate is ``(neighbor, relation, direction, data)`` where
    ``direction`` is ``"forward"`` when the stored edge points from ``node``
    to ``neighbor`` and ``"reversed"`` when it points the other way. The list
    is sorted by neighbor name, relation and direction so BFS is deterministic.
    """
    steps: list[tuple[Any, str, str, dict]] = []

    if graph.is_multigraph():
        if graph.is_directed():
            for _u, neighbor, key, data in graph.out_edges(
                node, keys=True, data=True
            ):
                steps.append(
                    (neighbor, _relation_label(data, key), "forward", data)
                )
            for neighbor, _v, key, data in graph.in_edges(
                node, keys=True, data=True
            ):
                steps.append(
                    (neighbor, _relation_label(data, key), "reversed", data)
                )
        else:
            for _u, neighbor, key, data in graph.edges(
                node, keys=True, data=True
            ):
                steps.append(
                    (neighbor, _relation_label(data, key), "forward", data)
                )
    else:
        if graph.is_directed():
            for _u, neighbor, data in graph.out_edges(node, data=True):
                steps.append((neighbor, _relation_label(data, None), "forward", data))
            for neighbor, _v, data in graph.in_edges(node, data=True):
                steps.append((neighbor, _relation_label(data, None), "reversed", data))
        else:
            for _u, neighbor, data in graph.edges(node, data=True):
                steps.append((neighbor, _relation_label(data, None), "forward", data))

    steps.sort(
        key=lambda item: (
            str(item[0]),
            item[1],
            0 if item[2] == "forward" else 1,
        )
    )
    return steps


def organisations_within_hops(
    graph: nx.Graph, person_name: str, hops: int = 2
) -> list[dict]:
    """Find ``Organisation`` nodes within ``hops`` undirected steps of a person.

    ``person_name`` is resolved through ``entity_key``. For every Organisation
    node reachable in at most ``hops`` steps, the result contains its ``name``,
    ``type``, shortest ``distance`` (hop count) and the ``path`` of relation
    labels along one shortest route. Results are sorted by distance, then name.

    If the person cannot be resolved, a warning is logged and ``[]`` is
    returned.
    """
    start = resolve_node(graph, person_name)
    if start is None:
        logger.warning(
            "organisations_within_hops: no node matching %r", person_name
        )
        return []
    if hops < 0:
        return []

    distance: dict[Any, int] = {start: 0}
    parent: dict[Any, tuple[Any, str]] = {}
    queue: deque[Any] = deque([start])

    while queue:
        node = queue.popleft()
        if distance[node] >= hops:
            continue
        for neighbor, relation, _direction, _data in _neighbor_steps(graph, node):
            if neighbor in distance:
                continue
            distance[neighbor] = distance[node] + 1
            parent[neighbor] = (node, relation)
            queue.append(neighbor)

    results: list[dict] = []
    for node, dist in distance.items():
        data = graph.nodes[node]
        if data.get("type") != "Organisation":
            continue

        path: list[str] = []
        current = node
        while current != start:
            previous, relation = parent[current]
            path.append(relation)
            current = previous
        path.reverse()

        results.append(
            {
                "name": data.get("name", node),
                "type": data.get("type"),
                "distance": dist,
                "path": path,
            }
        )

    results.sort(key=lambda item: (item["distance"], str(item["name"])))
    return results


def most_connected(
    graph: nx.Graph, n: int = 10, entity_type: str | None = None
) -> list[dict]:
    """Return the ``n`` nodes with the highest total degree.

    Optionally restricts the ranking to nodes whose ``type`` attribute equals
    ``entity_type``. Each result has ``name``, ``type``, ``in_degree``,
    ``out_degree`` and ``degree``. Ties are broken by name.
    """
    if n <= 0:
        return []

    rows: list[dict] = []
    for node, data in graph.nodes(data=True):
        if entity_type is not None and data.get("type") != entity_type:
            continue
        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)
        rows.append(
            {
                "name": data.get("name", node),
                "type": data.get("type"),
                "in_degree": in_degree,
                "out_degree": out_degree,
                "degree": graph.degree(node),
            }
        )

    rows.sort(key=lambda item: (-item["degree"], str(item["name"])))
    return rows[:n]


def shortest_relationship_path(
    graph: nx.Graph, source_name: str, target_name: str
) -> list[dict] | None:
    """Find the shortest undirected path between two entities.

    Returns a list of steps, each a dict with ``from``, ``relation``, ``to``,
    ``direction`` (``"forward"`` when the stored edge points from ``from`` to
    ``to``, ``"reversed"`` otherwise) and ``evidence`` (a list of evidence
    strings). Returns ``None`` when either endpoint cannot be resolved or no
    path exists. Returns ``[]`` when source and target resolve to the same
    node.
    """
    source = resolve_node(graph, source_name)
    if source is None:
        logger.warning(
            "shortest_relationship_path: no node matching %r", source_name
        )
        return None
    target = resolve_node(graph, target_name)
    if target is None:
        logger.warning(
            "shortest_relationship_path: no node matching %r", target_name
        )
        return None
    if source == target:
        return []

    parent: dict[Any, dict] = {}
    visited = {source}
    queue: deque[Any] = deque([source])

    while queue and target not in parent:
        node = queue.popleft()
        for neighbor, relation, direction, data in _neighbor_steps(graph, node):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            parent[neighbor] = {
                "from": node,
                "relation": relation,
                "to": neighbor,
                "direction": direction,
                "evidence": _evidence_list(data),
            }
            if neighbor == target:
                break
            queue.append(neighbor)

    if target not in parent:
        return None

    steps: list[dict] = []
    current = target
    while current != source:
        step = parent[current]
        steps.append(step)
        current = step["from"]
    steps.reverse()
    return steps


def relations_of(
    graph: nx.Graph, name: str, relation: str | None = None
) -> list[dict]:
    """Return all edges touching ``name``, optionally filtered by relation type.

    ``name`` is resolved through ``entity_key``. Each result describes the full
    edge: ``subject``, ``relation``, ``object``, ``direction`` (``"outgoing"``
    when ``name`` is the subject, ``"incoming"`` when it is the object),
    ``evidence`` (list of strings), ``source_file``, ``chunk_index`` and
    ``count``. If the entity cannot be resolved, a warning is logged and ``[]``
    is returned.
    """
    node = resolve_node(graph, name)
    if node is None:
        logger.warning("relations_of: no node matching %r", name)
        return []

    records: list[dict] = []

    def add_record(subject: Any, obj: Any, key: Any, data: dict, direction: str) -> None:
        relation_type = _relation_label(data, key)
        if relation is not None and relation_type != relation:
            return
        records.append(
            {
                "subject": subject,
                "relation": relation_type,
                "object": obj,
                "direction": direction,
                "evidence": _evidence_list(data),
                "source_file": data.get("source_file"),
                "chunk_index": data.get("chunk_index"),
                "count": data.get("count", 1),
            }
        )

    if graph.is_multigraph():
        if graph.is_directed():
            for subject, obj, key, data in graph.out_edges(
                node, keys=True, data=True
            ):
                add_record(subject, obj, key, data, "outgoing")
            for subject, obj, key, data in graph.in_edges(
                node, keys=True, data=True
            ):
                add_record(subject, obj, key, data, "incoming")
        else:
            for subject, obj, key, data in graph.edges(
                node, keys=True, data=True
            ):
                add_record(subject, obj, key, data, "outgoing")
    else:
        if graph.is_directed():
            for subject, obj, data in graph.out_edges(node, data=True):
                add_record(subject, obj, None, data, "outgoing")
            for subject, obj, data in graph.in_edges(node, data=True):
                add_record(subject, obj, None, data, "incoming")
        else:
            for subject, obj, data in graph.edges(node, data=True):
                add_record(subject, obj, None, data, "outgoing")

    records.sort(
        key=lambda item: (
            str(item["relation"]),
            str(item["subject"]),
            str(item["object"]),
            str(item["direction"]),
        )
    )
    return records
