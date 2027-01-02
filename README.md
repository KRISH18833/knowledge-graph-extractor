# knowledge-graph-extractor

LLM-based knowledge graph extraction from unstructured text: entities and relationships stored in NetworkX, with queries and graph visualisation.

## Corpus

The text corpus covers the **history of the semiconductor industry**. It is built from the plain-text extracts of these English Wikipedia articles:

- Semiconductor industry
- Transistor
- Integrated circuit
- Moore's law
- Gordon Moore
- Robert Noyce
- William Shockley
- Shockley Semiconductor
- Fairchild Semiconductor
- Intel
- Jack Kilby
- Texas Instruments
- Silicon Valley
- TSMC
- Morris Chang
- ASML
- Nvidia
- Jensen Huang
- Advanced Micro Devices
- Samsung Electronics

Each page is cleaned (the `== References ==` section and everything after it is removed, trailing whitespace is stripped and runs of blank lines are collapsed) and saved as one `.txt` file per article in `data/corpus/`, with per-page and total word counts recorded in `data/corpus/manifest.json`. A page that fails to download is skipped with a warning instead of stopping the run.

Rebuild the corpus with:

```bash
python -m src.corpus
```

The live fetch test is marked `network` and is deselected in normal test runs; run it with `pytest -m network`.

## Schema

Extractions are JSON objects with an `entities` list (`name`, `type`) and a `relations` list (`subject`, `relation`, `object`, `evidence`). `src/schema.py` defines the vocabulary and validates raw model output with `validate_extraction()`.

**Entity types:** `Person`, `Organisation`, `Place`, `Product`, `Technology`, `Event`

**Relation types:** `founded`, `works_at`, `led`, `acquired`, `invested_in`, `located_in`, `manufactures`, `invented`, `competes_with`, `partner_of`, `part_of`, `developed`, `succeeded_by`

Each relation must use an allowed (subject type, object type) pair from `RELATION_SIGNATURES`. Validation also drops self-relations and relations whose subject or object is not a kept entity. The extraction prompt lives in `src/prompts.py`; try it on one page with `python -m src.sample_extract` (writes `output/sample_raw.json` and `output/sample_validated.json`).

## Extraction

The full corpus pipeline lives in `src/extract.py` and `src/chunking.py`.

**Chunking.** `chunk_text()` in `src/chunking.py` splits text on paragraph boundaries (`\n\n`) and greedily packs paragraphs into chunks of at most 6,000 characters of new content. A paragraph longer than the limit is split first on sentence boundaries and, only if a single sentence is still too long, on word boundaries. Each chunk after the first starts with up to about 500 characters copied from the end of the previous chunk, aligned to a word boundary (the separator is counted inside that overlap budget), so relations that span a boundary remain visible and every chunk stays within `max_chars + overlap` characters. No word is ever cut.

**Retries.** `extract_chunk()` sends `EXTRACTION_PROMPT` in JSON mode and parses the reply with `json.loads`. It retries up to 3 times with exponential backoff (2s, 4s, 8s) when the error message contains `503`, `429` or `UNAVAILABLE`, and when the reply is not valid JSON. After the final failure it logs a warning and returns `{"entities": [], "relations": []}` so one bad chunk does not stop the run; the chunk is counted as failed in the statistics. Non-transient errors (for example a 400) are not retried.

**Recall pass.** After extracting a chunk, `extract_missed_entities()` sends a short follow-up prompt containing the chunk and the entity names already found, and asks for any additional entities of the allowed types that appear in the text. The returned entities are merged into the chunk's result before `validate_extraction()` runs. Each chunk's validated entities and relations are then merged into the file result, deduplicated, and tagged with `source_file` and `chunk_index`.

**Running it.** The corpus run sleeps 1 second between chunks, writes one JSON file per source to `output/extractions/<stem>.json` (raw first-pass response, recall-pass entities, validated per-chunk results, drop reasons, merged entities and relations, and stats), and skips a file whose output already exists so an interrupted run can be resumed. Use `--force` to redo files and `--model` to override the configured model:

```bash
python -m src.extract
python -m src.extract --model gemini-3.5-flash
python -m src.extract --model gemini-3.5-flash --force
```

For each source file it prints chunks processed, chunks that failed after retries, entities and relations kept, dropped counts with the most common drop reasons, and a total line.

**Model note.** Extraction used `gemini-3.5-flash-lite` after the daily quota was reached; the default model (`gemini-3.8-flash`) was not used for the full run. The three files rebuilt after the Step 6 review were also re-extracted with `gemini-3.5-flash-lite`.

## Graph

The graph is built with NetworkX from the per-file extractions in `output/extractions/`.

**Merging entities.** `load_extractions()` in `src/build_graph.py` reads every extraction JSON file and combines the entity and relation lists while keeping each item's `source_file`. `merge_entities()` groups entity mentions by `entity_key(name)` — case- and punctuation-insensitive, so `"Intel Corp."` and `"intel corp"` become the same entity. For each group the most frequent surface form is the canonical name (ties keep the first seen form), the most frequent type is kept as the node type, every other surface form is listed in `aliases`, and the sorted unique source files are listed in `sources`. When a group's mentions have different types, the node gets `type_conflict = True`. On the current corpus 4,082 entity mentions merge into 3,384 nodes, 22 of which have aliases, and 34 of which have a type conflict.

**Nodes and edges.** Each canonical entity becomes one node with `name`, `type`, `aliases`, `sources` and `type_conflict` attributes. Relation subjects and objects are resolved through the same `entity_key` mapping. A relation whose subject or object is not in the graph is skipped and counted in `graph.graph["skipped_relations"]` (0 for the current corpus, because validation already kept only endpoints that exist in each file). Exact duplicate edges — same subject, relation and object — are merged into one edge keyed by relation type. A merged edge keeps the first occurrence's `source_file` and `chunk_index`, stores all evidence strings in an `evidence` list, counts occurrences in `count`, and records all occurrences in `source_files`, `chunk_indices` and `evidence_records`. The 853 extracted relations become 824 unique edges: 29 duplicate occurrences collapsed into 21 multi-occurrence edges, with a maximum `count` of 4.

**Validation rules added after the Step 6 review.** `KNOWN_BAD_PATTERNS` in `src/schema.py` lists relation-level guards as `(relation, subject_pattern, object_pattern, reason)` tuples. `validate_extraction()` checks them with case-insensitive substring matching on `entity_key` names and drops matching relations with a drop reason:

- `acquired` with subject `intel` and object `marvell`: Intel sold XScale to Marvell; direction/relation wrong.
- `acquired` with subject `intel` and object `realsense`: RealSense was spun off, not acquired.
- `acquired` with subject `intel` and object `tower semiconductor`: Intel terminated the Tower acquisition.
- `acquired` with subject `sk hynix` and object `intel`: SK Hynix acquired only Intel's NAND business.
- `competes_with` with subject `tsmc` and object `intel`: evidence is a market-cap comparison only.
- `competes_with` with subject `intel` and object `transmeta`: evidence is a licence and lawsuit settlement.

The extraction prompt in `src/prompts.py` also states that spin-offs, renamings and sales of divisions are not acquisitions, and that an agreement to buy without completion must not be recorded as `acquired`.

**Rebuild after the Step 6 review.** `intel.json`, `samsung_electronics.json` and `silicon_valley.json` in `output/extractions/` were deleted and re-extracted with `python -m src.extract --model gemini-3.5-flash-lite` (other files were skipped because their outputs existed). The first `intel` run had 2 failed chunks and the first `samsung_electronics` run had 1 failed chunk; both files were rerun until all chunks completed. Final results:

| file | chunks processed | chunks failed | entities kept | relations kept | dropped (entities / relations) | drop reasons |
| --- | --- | --- | --- | --- | --- | --- |
| `intel.txt` | 19 | 0 | 563 | 138 | 10 (0 / 10) | disallowed type pair 7, known bad pattern 2, self-relation 1 |
| `samsung_electronics.txt` | 12 | 0 | 374 | 85 | 26 (0 / 26) | disallowed type pair 24, endpoint not a kept entity 1, self-relation 1 |
| `silicon_valley.txt` | 7 | 0 | 281 | 48 | 3 (1 / 2) | disallowed type pair 2, unknown entity type 1 |

**Running the build.** The command loads the extractions, builds the graph, saves `output/graph.gpickle`, writes `output/graph_nodes.csv` and `output/graph_edges.csv` for inspection, and prints the statistics:

```bash
python -m src.build_graph
```

Current statistics after the rebuild: 3,384 nodes (down from 3,496 at Step 5) and 824 edges (down from 844); entity types Event 116, Organisation 1,043, Person 464, Place 303, Product 889, Technology 569; relation types `acquired` 90, `competes_with` 42, `developed` 102, `founded` 84, `invented` 52, `invested_in` 21, `led` 26, `located_in` 80, `manufactures` 98, `part_of` 28, `partner_of` 34, `succeeded_by` 55, `works_at` 112; 2,683 weakly connected components, the largest containing 570 nodes; 34 type conflicts and 0 skipped relations. The loaded relations fell from 870 to 853 and entity mentions from 4,203 to 4,082. The rebuilt graph no longer contains the `Intel — acquired → Marvell Technology Group`, `Intel — acquired → RealSense`, `Intel — acquired → Tower Semiconductor`, `SK Hynix — acquired → Intel`, `Intel — competes_with → Transmeta` or `Intel — acquired → Classiq` edges, and the reversed `Samsung SDI — succeeded_by → Samsung-NEC` edge is replaced by the correct `Samsung-NEC — succeeded_by → Samsung SDI` direction. `Lantiq` and `Mobileye` no longer appear among Intel's acquisitions because the rebuilt extraction did not emit them.

**Edge quality sample.** `src/quality.py` samples 20 edges with a fixed seed (`sample_edges(graph, n=20, seed=42)`) and prints each edge with its evidence and source file. It also writes `results/edge_sample.md`, a markdown table with the columns `subject`, `relation`, `object`, `evidence`, `source` and an empty `Correct?` column for manual labelling:

```bash
python -m src.quality
```

The 20-edge check from Step 5 was a small sample and is superseded by the 100-edge measurement in the Precision section below: on the current graph, 100 sampled edges score **85.0% strict precision (85/100)** and **97.0% lenient precision (97/100)**, with 85 yes, 12 partial and 3 no labels. The Step 5 sample's three flagged edges (`ArtX — manufactures → Flipper`, `Lucent — partner_of → Bell Labs`, and `Samsung SDI — succeeded_by → Samsung-NEC`) are kept in Known limitations.

## Precision

`src/precision_sample.py` measures edge precision on a reproducible stratified random sample of the current graph:

- `sample_edges_for_review(graph, n=100, seed=7)` sorts edges by `(subject, relation, object)`, gives every relation type at least 3 sampled edges where it has at least that many (and all its edges when it has fewer), then randomly fills the remaining slots from the unselected edges. Each sampled edge carries `subject`, `relation`, `object`, `evidence`, `source_file` and `count`.
- `python -m src.precision_sample` writes `results/precision_review.csv` with columns `id`, `subject`, `relation`, `object`, `evidence`, `source_file`, `label` and `note`; the `label` and `note` columns start empty.
- The 100 rows were labelled manually as `yes` (the text clearly supports subject, relation and object in the stated direction), `partial` (the pair is supported but the relation type or direction is imprecise, or the evidence is only an agreement, plan or comparison) or `no` (unsupported or reversed direction) after reading the passage around the evidence in the named `data/corpus/` file. Every `partial` and `no` row has a note.
- `python -m src.precision_sample --score` validates that every row has a label in `{yes, partial, no}` (case-insensitive) and prints counts, strict precision (`yes / total`), lenient precision (`(yes + partial) / total`) and per-relation precision. Empty or unrecognised labels raise a clear error.

Measured result on the 100-edge sample from the 824-edge graph (seed 7): **85 yes, 12 partial, 3 no; strict precision 85.0% (85/100); lenient precision 97.0% (97/100)**. For relation types with at least 10 sampled edges:

| relation | sampled | yes | partial | no | strict | lenient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `acquired` | 11 | 8 | 1 | 2 | 72.7% | 81.8% |
| `developed` | 11 | 11 | 0 | 0 | 100.0% | 100.0% |
| `founded` | 10 | 8 | 2 | 0 | 80.0% | 100.0% |
| `manufactures` | 10 | 7 | 3 | 0 | 70.0% | 100.0% |
| `works_at` | 12 | 11 | 1 | 0 | 91.7% | 100.0% |

The per-row labels and notes are in `results/precision_review.csv`.

## Queries

`src/queries.py` provides four read-only query functions that take a NetworkX graph (the `MultiDiGraph` built by `src.build_graph`) and return plain Python lists and dicts rather than printed text:

- `organisations_within_hops(graph, person_name, hops=2)` resolves `person_name` through `entity_key`, traverses the graph as undirected, and returns every `Organisation` node within `hops` steps as `{name, type, distance, path}`. `path` is the list of relation labels along a shortest route; results are sorted by distance then name. If the person cannot be resolved, a warning is logged and `[]` is returned.
- `most_connected(graph, n=10, entity_type=None)` returns the top `n` nodes by total degree (in-degree + out-degree, ties broken by name), optionally restricted to one `type`, as `{name, type, in_degree, out_degree, degree}`.
- `shortest_relationship_path(graph, source_name, target_name)` finds the shortest undirected path between two resolved entities and returns a list of steps `{from, relation, to, direction, evidence}`, where `direction` is `forward` if the stored edge points from `from` to `to` and `reversed` otherwise, and `evidence` is the edge's evidence list. It returns `None` when the entities are disconnected (or an endpoint cannot be resolved), and `[]` when they are the same node.
- `relations_of(graph, name, relation=None)` returns every edge touching a resolved entity, optionally filtered to one relation type, as `{subject, relation, object, direction, evidence, source_file, chunk_index, count}`; `direction` is `outgoing` or `incoming` relative to the queried entity.

Run the demonstration queries with:

```bash
python -m src.run_queries
```

The command loads `output/graph.gpickle` with `load_graph()`, runs the seven required demonstrations, writes labelled sections (description, query call, table and evidence review notes) to [results/queries.md](results/queries.md), and prints the identical report. All six demonstration names resolve directly through `entity_key` in the current graph, so no substitutions were needed; the report includes a "Name resolution" section that records substitutions automatically if a future graph requires them. See [results/queries.md](results/queries.md) for the full output and the evidence review of the returned paths and neighbourhoods.

Tests for the query functions use a small hand-built `MultiDiGraph` (no pickle or network) in `tests/test_queries.py`:

```bash
pytest tests/test_queries.py
```

## Known limitations

The following edges are still judged wrong or partial after the Step 6 rebuild. Nothing was removed by hand: the rebuilt extractions and graph are used as produced, and `results/queries.md` records the affected query results and paths.

The precision figures in this README come from one labelling pass on one sample of a graph built from one extraction model (`gemini-3.5-flash-lite`); they describe this graph and are not a general guarantee of precision for other runs, models or corpora.

From the Step 5 20-edge quality sample (`results/edge_sample.md`):

- **Partial — `ArtX — manufactures → Flipper`** (`advanced_micro_devices.txt`): still present; the source says ArtX "engineered" the Flipper graphics chip, which supports `developed` but not `manufactures`.
- **Partial — `Lucent — partner_of → Bell Labs`** (`moores_law.txt`): still present; the source mentions Lucent's Optical Networking Group at Bell Labs, an organisational affiliation rather than a partnership (Bell Labs was Lucent's research arm).
- **Resolved from Step 5 — `Samsung SDI — succeeded_by → Samsung-NEC`** (`samsung_electronics.txt`): the reversed edge is no longer in the rebuilt graph; the re-extracted relation is the correct `Samsung-NEC — succeeded_by → Samsung SDI` ("Samsung-NEC later became Samsung SDI").

Step 6 review edges still present after the rebuild:

- **Unsupported relation / invalid path — `TSMC — competes_with → Intel`** (`tsmc.txt`): the only evidence is that TSMC's market capitalisation surpassed Intel's; it is not a statement of competition. The edge remains because `tsmc.json` was not rebuilt, and it is still step 2 of the returned `Gordon Moore` → `TSMC` path (shown in `results/queries.md`), so that path should not be trusted.
- **Wrong relation — `Intel — invested_in → Classiq`** (`intel.txt`): the source only says Intel "agreed to buy" Classiq in October 2026; completion is not stated and no investment is mentioned. The earlier `Intel — acquired → Classiq` row is gone, but this replacement relation is also wrong and appears in the rebuilt query output.
- **Partial relation — `Intel — founded → SpectraWatt Incorporated`** (`intel.txt`): still present in the rebuilt extraction; the source says Intel "spun off key assets ... to form an independent company, SpectraWatt Incorporated", and the relation vocabulary has no `spun_off` type.
- **Agreement only (partial) — `Intel — acquired → Fulcrum Microsystems Incorporated`** (`intel.txt`): the evidence says Intel "announced that it had agreed to acquire" Fulcrum; completion is not stated, so under the added prompt rule this should not be recorded as `acquired`.
- **Agreement only (partial) — `Intel — acquired → Telmap`** (`intel.txt`): the evidence says Intel "reached a deal to acquire" Telmap; completion is not stated.

Removed from the graph by the rebuild (previously flagged in Step 6): `Intel — acquired → Marvell Technology Group`, `Intel — acquired → RealSense`, `Intel — acquired → Tower Semiconductor`, `SK Hynix — acquired → Intel`, `Intel — competes_with → Transmeta`, and `Intel — acquired → Classiq`. The guard also drops `Intel — acquired → Marvell Technology Group` and `SK Hynix — acquired → Intel` at validation time if they are extracted again.

Other errors noticed while reviewing the rebuilt extraction files and query output:

- **Wrong direction — `Samsung — acquired → Seagate`** and **`Samsung — acquired → Seagate Technology`** (`samsung_electronics.txt`): the source says Samsung sold its hard disk drive operations to Seagate Technology in 2011; Samsung did not acquire Seagate.
- **Wrong relation — `Samsung — invested_in → British Gas`** (`samsung_electronics.txt`): the source describes a partnership to integrate British Gas services into SmartThings, not an investment.
- **Wrong relation — `Samsung Electronics — succeeded_by → Intel`** (`intel.txt`): the source only says Samsung Electronics briefly surpassed Intel's market position in 2018 and that Intel returned to its former position the following year; this is not corporate succession.
- **Weak/unsupported competition evidence (partial) — `Samsung — competes_with → Intel`**, **`Samsung Electronics — competes_with → Intel`**, and **`Samsung — competes_with → Hewlett-Packard`** (`samsung_electronics.txt`): the evidence states only that Samsung overtook or surpassed the other company in size/sales, not that they competed directly.
- **Wrong direction — `World Labs — acquired → AMD`** (`advanced_micro_devices.txt`): the source says AMD agreed to acquire World Labs (completed in November 2026); the direction is reversed. Found in the 100-edge precision sample.
- **Wrong direction — `Andy Grove — succeeded_by → Gordon Moore`** (`intel.txt`): the source says Moore handed the CEO position to Andy Grove in 1987, so Gordon Moore was succeeded by Andy Grove; the direction is reversed. Found in the 100-edge precision sample.

The 100-edge precision sample also flagged 12 partial edges (notes for each are in `results/precision_review.csv`), covering agreement-only or comparison-only evidence, brand-versus-product `manufactures` edges, and imprecise founder, location, part-of and employment relations.

Additional query-layer limitations:

- Entity resolution merges only exact `entity_key` matches, so variant surface forms such as `Intel`/`Intel Corporation`, `Samsung`/`Samsung Electronics`, `Fairchild`/`Fairchild Semiconductor`, `AMD`/`Advanced Micro Devices`, `ASML`/`ASML Holding N.V.`, `Morris Chang`/`Morris Chang Chung-mou`, and `Shockley`/`William Shockley` remain separate nodes. Neighbour lists therefore include duplicate variants, and several variants can occupy places in the `most_connected` top 10.
- The review of the stored evidence recorded these mislabelled edges without hand-editing the graph; `results/queries.md` demonstrates the queries against the graph as built (`output/graph.gpickle`) and records the affected paths and rows rather than filtering them out.

## Setup

```bash
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your environment file and add your Gemini API key
cp .env.example .env          # macOS / Linux (Windows: copy .env.example .env)

# 5. Run
python main.py
```
