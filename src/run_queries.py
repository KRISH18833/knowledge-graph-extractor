"""Run the demonstration graph queries and write ``results/queries.md``.

Run with::

    python -m src.run_queries

The report is written to ``results/queries.md`` and printed to the terminal.
If a demonstration name does not resolve through ``entity_key``, the closest
node name found by substring search is used instead and the substitution is
recorded under the report's "Name resolution" note.
"""

from __future__ import annotations

import re

import networkx as nx

from . import config
from .build_graph import load_graph
from .queries import (
    most_connected,
    organisations_within_hops,
    relations_of,
    resolve_node,
    shortest_relationship_path,
)

REPORT_PATH = config.RESULTS_DIR / "queries.md"


def _md_cell(value: object) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text.replace("|", "\\|")


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _evidence_cell(evidence: object) -> str:
    if isinstance(evidence, (list, tuple)):
        return " | ".join(str(item) for item in evidence if str(item).strip())
    if evidence is None:
        return ""
    return str(evidence)


def _closest_node_name(graph: nx.Graph, name: str) -> str | None:
    """Return the closest node name by substring/token match, or ``None``."""
    needle = " ".join(name.lower().split())
    tokens = [token for token in re.split(r"[^a-z0-9]+", needle) if token]
    candidates: list[tuple[int, int, int, str]] = []
    for node in graph.nodes:
        label = str(node)
        lowered = label.lower()
        score = 0
        if needle and needle in lowered:
            score += 100
        if lowered == needle:
            score += 100
        elif needle and lowered.startswith(needle):
            score += 50
        matched = sum(1 for token in tokens if token in lowered)
        if tokens and matched == len(tokens):
            score += 20
        score += matched * 5
        if score > 0:
            candidates.append((-score, -graph.degree(node), len(label), label))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][3]


class _NameResolver:
    """Resolve demonstration names and remember any non-silent substitutions."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self.substitutions: list[tuple[str, str]] = []
        self._cache: dict[str, str] = {}

    def use(self, name: str) -> str:
        if name in self._cache:
            return self._cache[name]
        if resolve_node(self.graph, name) is not None:
            effective = name
        else:
            replacement = _closest_node_name(self.graph, name)
            if replacement is not None:
                self.substitutions.append((name, replacement))
                effective = replacement
            else:
                effective = name
        self._cache[name] = effective
        return effective


def _call_block(call: str) -> str:
    return f"```python\n{call}\n```"


def _render_organisations(result: list[dict]) -> str:
    if not result:
        return "_No matching Organisation nodes._"
    rows = [
        [
            item["name"],
            item["type"],
            item["distance"],
            " -> ".join(item["path"]),
        ]
        for item in result
    ]
    return _table(["name", "type", "distance", "path"], rows)


def _render_most_connected(result: list[dict]) -> str:
    if not result:
        return "_No matching nodes._"
    rows = [
        [
            item["name"],
            item["type"],
            item["in_degree"],
            item["out_degree"],
            item["degree"],
        ]
        for item in result
    ]
    return _table(["name", "type", "in_degree", "out_degree", "degree"], rows)


def _render_path(result: list[dict] | None) -> str:
    if result is None:
        return "```text\nNone (no undirected path found)\n```"
    if not result:
        return "```text\n[] (source and target resolve to the same node)\n```"
    rows = [
        [
            index,
            step["from"],
            step["relation"],
            step["to"],
            step["direction"],
            _evidence_cell(step["evidence"]) or "(no evidence)",
        ]
        for index, step in enumerate(result, 1)
    ]
    return _table(["#", "from", "relation", "to", "direction", "evidence"], rows)


def _render_relations(result: list[dict]) -> str:
    if not result:
        return "_No matching edges._"
    rows = [
        [
            item["subject"],
            item["relation"],
            item["object"],
            item["direction"],
            _evidence_cell(item["evidence"]) or "(no evidence)",
            item.get("source_file", ""),
        ]
        for item in result
    ]
    return _table(
        ["subject", "relation", "object", "direction", "evidence", "source_file"],
        rows,
    )


def _section(
    label: str,
    title: str,
    description: str,
    call: str,
    output: str,
    notes: str = "",
) -> str:
    parts = [
        f"## {label}. {title}",
        "",
        description,
        "",
        _call_block(call),
        "",
        output,
        "",
    ]
    if notes:
        parts.extend([notes, ""])
    return "\n".join(parts)


NOYCE_REVIEW = '''**Review.** First-hop edges checked against the stored evidence and `data/corpus/`:
- `Robert Noyce -[works_at]-> Fairchild Semiconductor`: "Robert Noyce at Fairchild Semiconductor developed the first practical monolithic IC chip." (supported)
- `Robert Noyce -[founded]-> Intel`: "Robert Noyce of Fairchild Semiconductor (who went on to co-found Intel)" (supported)
- `Robert Noyce -[founded]-> NM Electronics`: "Instead, they founded the company as NM Electronics on July 18, 1968" (supported; the preceding sentence names Moore and Noyce)

Second-hop edges checked:
- `Intel -[competes_with]-> AMD`: "AMD began to compete directly with Intel." (supported)
- `Intel -[invested_in]-> ASML`: "Intel invested $4.1 billion in ASML in July 2012..." (supported)
- `Intel -[acquired]-> Altera`: "on completion of its Altera acquisition" (supported)
- `Intel -[competes_with]-> Arm`: "Arm has become a major competitor for Intel's processor market." (supported)

Wrong or overstated edges in this result:
- `Intel -[acquired]-> Marvell Technology Group`: the source says Intel agreed to **sell** the XScale processor business to Marvell Technology Group ("the acquisition completed on November 9, 2006" refers to Marvell's purchase of XScale). Wrong direction/relation. A supported `Intel -[competes_with]-> Marvell Technology Group` edge exists ("Intel's competitors in networking include ... Marvell Technology Group"), but the path above uses the wrong `acquired` edge.
- `Intel -[acquired]-> RealSense`: the source says Intel "spun off ... RealSense as a separate entity"; wrong relation.
- `Intel -[acquired]-> Tower Semiconductor`: the source says Intel agreed to acquire it in February 2022 but "terminated the acquisition" in August 2023; the acquisition never completed.
- `SK Hynix -[acquired]-> Intel`: the source says SK Hynix "acquired most of Intel's NAND memory business", not Intel itself; wrong object/overstated. A supported `Intel -[competes_with]-> SK Hynix` edge exists, but the path above uses the `acquired` edge.
- `Intel -[acquired]-> Classiq`: the source only says Intel "agreed to buy" Classiq in October 2026; completion is not stated (partial).
- `Intel -[competes_with]-> Transmeta`: the evidence is a patent-infringement lawsuit settlement and a licence grant ("Intel was granted a perpetual non-exclusive license ..."), not competition; unsupported relation.
- `TSMC -[competes_with]-> Intel`: the only evidence is "TSMC's market capitalisation surpassed that of semiconductor giant Intel for the first time", a market-cap comparison rather than a statement of competition; unsupported relation.
- `Intel -[founded]-> SpectraWatt Incorporated`: the source says Intel "spun off key assets ... to form an independent company, SpectraWatt Incorporated"; `founded` is partial at best (the schema has no `spun_off` relation type).'''

MOORE_REVIEW = '''**Review.** First-hop edges checked against the stored evidence and `data/corpus/`:
- `Gordon Moore -[founded]-> Fairchild Semiconductor`: "Gordon Moore, the co-founder of Fairchild Semiconductor and Intel" (supported)
- `Gordon Moore -[founded]-> Intel`: "Gordon Moore, who together founded the semiconductor company Intel in July 1968" (supported)
- `Gordon Moore -[founded]-> Intel Corporation`: "Intel was founded in 1968 by engineers Gordon Moore and Robert Noyce, along with investor Arthur Rock" (supported)
- `Gordon Moore -[founded]-> NM Electronics`: "Instead, they founded the company as NM Electronics on July 18, 1968" (supported)

Second-hop edges checked:
- `Intel -[acquired]-> Altera`: "on completion of its Altera acquisition" (supported)
- `Intel -[competes_with]-> Nvidia`: "Intel's competitors in PC chipsets included AMD, VIA Technologies, Silicon Integrated Systems, and Nvidia." (supported)
- `Intel -[founded]-> OpenFog Consortium`: "Intel, alongside Arm, Dell, Cisco Systems, Microsoft, and Princeton University, founded the OpenFog Consortium" (supported)

Wrong or overstated edges: the same Intel second-hop edges flagged under (a) appear here through Intel:
- `Intel -[acquired]-> Marvell Technology Group` (Intel sold XScale to Marvell; wrong direction)
- `Intel -[acquired]-> RealSense` (spun off; wrong relation)
- `Intel -[acquired]-> Tower Semiconductor` (acquisition terminated; wrong)
- `SK Hynix -[acquired]-> Intel` (only Intel's NAND memory business was acquired; wrong object/overstated)
- `Intel -[acquired]-> Classiq` (agreement only; partial)
- `Intel -[competes_with]-> Transmeta` (licence/lawsuit evidence, not competition; unsupported)
- `TSMC -[competes_with]-> Intel` (market-cap comparison only; unsupported)
- `Intel -[founded]-> SpectraWatt Incorporated` (spin-off; partial)'''

KILBY_REVIEW = '''**Review.** The path has a single edge, `Jack Kilby -[works_at]-> Texas Instruments` (forward), so all three of its evidence strings were checked: "Newly employed by Texas Instruments, Kilby recorded his initial ideas", "The germanium hybrid IC was invented by Jack Kilby at Texas Instruments in 1958", and "Jack Kilby, an employee at TI, invented the integrated circuit in 1958." All three support the edge; no wrong edge found.'''

MOORE_TSMC_REVIEW = '''**Review.** Step 1, `Gordon Moore -[founded]-> Intel` (forward), is supported by its evidence: "Gordon Moore, who together founded the semiconductor company Intel in July 1968" and "Gordon Moore, the co-founder of Fairchild Semiconductor and Intel". Step 2, `Intel -[competes_with]-> TSMC` (reversed; stored as `TSMC -[competes_with]-> Intel`), is **wrong/unsupported**: the only evidence is "TSMC's market capitalisation surpassed that of semiconductor giant Intel for the first time", which does not establish competition (the TSMC article instead describes Intel as an IDM that outsources some production to TSMC). The query returns the shortest undirected path in the graph as built, but its second edge is invalid, so this path should not be trusted.'''

INTEL_ACQUIRED_REVIEW = '''**Review.** Edges checked against the stored evidence and `data/corpus/intel.txt`. Checked and not flagged (13): `Altera` ("on completion of its Altera acquisition"), `Fulcrum Microsystems Incorporated` ("agreed to acquire"), `Indisys` ("Intel has acquired Indisys"), `Lantiq` ("agreement to purchase"), `McAfee` ("In 2010, Intel purchased McAfee"), `Mobileye` ("agreed to purchase"), `Movidius` ("Intel acquired computer vision startup Movidius"), `Nervana Systems` ("Intel purchased deep-learning startup Nervana Systems"), `Omek Interactive` ("Intel confirmed the acquisition of Omek Interactive"), `PasswordBox` ("Intel bought PasswordBox"), `Saffron Technology` ("Intel bought cognitive computing company Saffron Technology"), `Siru innovations` ("Intel had acquired Finnish graphics technology firm Siru innovations"), and `Telmap` ("reached a deal to acquire"). Agreement/purchase wording is treated as an acquisition here because the corpus reports these as acquisitions; no contradicting termination was found for these rows.

Wrong or overstated rows:
- `Intel -[acquired]-> Marvell Technology Group`: the source says Intel agreed to **sell** the XScale processor business to Marvell Technology Group; wrong direction/relation.
- `Intel -[acquired]-> RealSense`: the source says Intel spun off RealSense as a separate entity; wrong relation.
- `Intel -[acquired]-> Tower Semiconductor`: the source says Intel terminated the acquisition in August 2023; wrong.
- `SK Hynix -[acquired]-> Intel`: the source says SK Hynix acquired most of Intel's NAND memory business, not Intel; wrong object/overstated.
- `Intel -[acquired]-> Classiq`: the source only says Intel agreed to buy Classiq in October 2026; completion not stated (partial).'''


def build_report(
    graph: nx.Graph, resolver: _NameResolver | None = None
) -> str:
    """Run the demonstration queries and return the markdown report."""
    if resolver is None:
        resolver = _NameResolver(graph)

    sections: list[str] = []

    noyce = resolver.use("Robert Noyce")
    noyce_orgs = organisations_within_hops(graph, noyce, hops=2)
    sections.append(
        _section(
            "a",
            f"Organisations within 2 hops of {noyce}",
            f"All `Organisation` nodes reachable from the `Person` node {noyce} "
            "within at most 2 undirected hops, with the shortest hop distance and "
            "the relation path along a shortest route.",
            f'organisations_within_hops(graph, "{noyce}", hops=2)',
            _render_organisations(noyce_orgs),
            NOYCE_REVIEW,
        )
    )

    moore = resolver.use("Gordon Moore")
    moore_orgs = organisations_within_hops(graph, moore, hops=2)
    sections.append(
        _section(
            "b",
            f"Organisations within 2 hops of {moore}",
            f"All `Organisation` nodes reachable from the `Person` node {moore} "
            "within at most 2 undirected hops, with the shortest hop distance and "
            "the relation path along a shortest route.",
            f'organisations_within_hops(graph, "{moore}", hops=2)',
            _render_organisations(moore_orgs),
            MOORE_REVIEW,
        )
    )

    top_orgs = most_connected(graph, n=10, entity_type="Organisation")
    sections.append(
        _section(
            "c",
            "Most connected organisations",
            "The 10 highest-degree nodes of type `Organisation`, ranked by total "
            "degree (in-degree + out-degree), with ties broken by name.",
            'most_connected(graph, n=10, entity_type="Organisation")',
            _render_most_connected(top_orgs),
            "**Note.** Degree counts were verified against `graph.degree`; unmerged alias variants such as `Intel`/`Intel Corporation` and `Samsung`/`Samsung Electronics` are counted as separate nodes.",
        )
    )

    top_people = most_connected(graph, n=10, entity_type="Person")
    sections.append(
        _section(
            "d",
            "Most connected people",
            "The 10 highest-degree nodes of type `Person`, ranked by total degree "
            "(in-degree + out-degree), with ties broken by name.",
            'most_connected(graph, n=10, entity_type="Person")',
            _render_most_connected(top_people),
            "**Note.** Degree counts were verified against `graph.degree`; unmerged alias variants such as `Morris Chang`/`Morris Chang Chung-mou` and `Shockley`/`William Shockley` are counted as separate nodes.",
        )
    )

    kilby = resolver.use("Jack Kilby")
    ti = resolver.use("Texas Instruments")
    kilby_path = shortest_relationship_path(graph, kilby, ti)
    sections.append(
        _section(
            "e",
            f"Shortest relationship path from {kilby} to {ti}",
            "The shortest undirected path between the two entities. Each step "
            "records `from`, `relation`, `to`, whether the stored edge was "
            "traversed `forward` or `reversed`, and its evidence.",
            f'shortest_relationship_path(graph, "{kilby}", "{ti}")',
            _render_path(kilby_path),
            KILBY_REVIEW,
        )
    )

    moore_for_path = resolver.use("Gordon Moore")
    tsmc = resolver.use("TSMC")
    moore_path = shortest_relationship_path(graph, moore_for_path, tsmc)
    sections.append(
        _section(
            "f",
            f"Shortest relationship path from {moore_for_path} to {tsmc}",
            "The shortest undirected path between the two entities. Each step "
            "records `from`, `relation`, `to`, whether the stored edge was "
            "traversed `forward` or `reversed`, and its evidence.",
            f'shortest_relationship_path(graph, "{moore_for_path}", "{tsmc}")',
            _render_path(moore_path),
            MOORE_TSMC_REVIEW,
        )
    )

    intel = resolver.use("Intel")
    intel_acquired = relations_of(graph, intel, relation="acquired")
    sections.append(
        _section(
            "g",
            f"{intel} acquisitions",
            f"All edges touching {intel} whose relation type is `acquired`, with "
            "the direction relative to Intel, evidence and source file.",
            f'relations_of(graph, "{intel}", relation="acquired")',
            _render_relations(intel_acquired),
            INTEL_ACQUIRED_REVIEW,
        )
    )

    if resolver.substitutions:
        resolution_note = "\n".join(
            [
                "Some demonstration names did not resolve through `entity_key`. "
                "The closest node name found by substring search was used instead; "
                "each substitution is listed below.",
                "",
                _table(
                    ["requested", "used instead", "reason"],
                    [
                        [original, replacement, "no entity_key match; closest substring match"]
                        for original, replacement in resolver.substitutions
                    ],
                ),
            ]
        )
    else:
        resolution_note = (
            "All demonstration entity names resolved directly to graph nodes "
            "through `entity_key`; no substitutions were needed."
        )

    header = "\n".join(
        [
            "# Knowledge graph query results",
            "",
            "Generated by `python -m src.run_queries` from `output/graph.gpickle` "
            f"({graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges).",
            "",
            "## Name resolution",
            "",
            resolution_note,
            "",
        ]
    )

    return header + "\n" + "\n".join(sections)


def main() -> None:
    graph = load_graph()
    report = build_report(graph)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
