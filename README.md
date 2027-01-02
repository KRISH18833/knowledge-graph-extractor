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

Each relation must use an allowed (subject type, object type) pair from `RELATION_SIGNATURES`. Validation also drops self-relations and relations whose subject or object is not a kept entity. `direction_warnings()` in `src/schema.py` checks kept relations for two suspicious direction patterns without dropping them: `acquired` claims whose evidence contains sale/divestiture wording (`sold`, `divest`, `spun off`, `spin off`) where the subject does not appear after the cue (the subject is probably the seller), and `succeeded_by` claims whose evidence contains handover wording (`handed over`, `handed the`, `took over`) where the object does not appear after the cue. The extraction prompt lives in `src/prompts.py` and includes direction rules for `acquired` (subject buyer, object bought; on a sale the seller is the object and the buyer is the subject), `succeeded_by` (subject predecessor, object successor, with the worked example `"In 1987, Gordon Moore handed the CEO role to Andy Grove"` → `Gordon Moore — succeeded_by → Andy Grove`), and `part_of` (subject smaller unit, object larger whole). Try the prompt on one page with `python -m src.sample_extract` (writes `output/sample_raw.json` and `output/sample_validated.json`).

## Extraction

The full corpus pipeline lives in `src/extract.py` and `src/chunking.py`.

**Chunking.** `chunk_text()` in `src/chunking.py` splits text on paragraph boundaries (`\n\n`) and greedily packs paragraphs into chunks of at most 6,000 characters of new content. A paragraph longer than the limit is split first on sentence boundaries and, only if a single sentence is still too long, on word boundaries. Each chunk after the first starts with up to about 500 characters copied from the end of the previous chunk, aligned to a word boundary (the separator is counted inside that overlap budget), so relations that span a boundary remain visible and every chunk stays within `max_chars + overlap` characters. No word is ever cut.

**Retries.** `extract_chunk()` sends `EXTRACTION_PROMPT` in JSON mode and parses the reply with `json.loads`. It retries up to 3 times with exponential backoff (2s, 4s, 8s) when the error message contains `503`, `429` or `UNAVAILABLE`, and when the reply is not valid JSON. After the final failure it logs a warning and returns `{"entities": [], "relations": []}` so one bad chunk does not stop the run; the chunk is counted as failed in the statistics. Non-transient errors (for example a 400) are not retried.

**Recall pass.** After extracting a chunk, `extract_missed_entities()` sends a short follow-up prompt containing the chunk and the entity names already found, and asks for any additional entities of the allowed types that appear in the text. The returned entities are merged into the chunk's result before `validate_extraction()` runs. Each chunk's validated entities and relations are then merged into the file result, deduplicated, and tagged with `source_file` and `chunk_index`.

**Running it.** The corpus run sleeps 1 second between chunks, writes one JSON file per source to `output/extractions/<stem>.json` (raw first-pass response, recall-pass entities, validated per-chunk results, drop reasons, direction warnings, merged entities and relations, and stats), and skips a file whose output already exists so an interrupted run can be resumed. Use `--force` to redo files, `--model` to override the configured model, and `--file` (repeatable) to limit a run to named corpus files or stems:

```bash
python -m src.extract
python -m src.extract --model gemini-3.5-flash
python -m src.extract --model gemini-3.5-flash --force
python -m src.extract --model gemini-3.5-flash-lite --force --file intel.txt
```

For each source file it prints chunks processed, chunks that failed after retries, entities and relations kept, dropped counts with the most common drop reasons, and a total line. Direction warnings are logged per chunk and stored under `direction_warnings` in each chunk record; they do not drop relations.

**Model note.** The full corpus extraction used `gemini-3.5-flash-lite` after the daily quota was reached; the default model (`gemini-3.8-flash`) was not used for the full run. The two extraction runs used different models for some files. The seven files rebuilt in Step 9 used: `advanced_micro_devices.txt` — `gemini-3.5-flash-lite`; `intel.txt` — `gemini-3.5-flash-lite`; `nvidia.txt` — `gemini-3.1-flash-lite`; `samsung_electronics.txt` — `gemini-3.1-flash-lite`; `silicon_valley.txt` — `gemini-3.5-flash-lite`; `texas_instruments.txt` — `gemini-3.5-flash-lite`; `tsmc.txt` — `gemini-3.5-flash-lite`. The free-tier daily quota (500 requests) for `gemini-3.5-flash-lite` was exhausted after the first five, so `nvidia.txt` and `samsung_electronics.txt` were rebuilt with `gemini-3.1-flash-lite` instead; those two extraction JSONs record `"model": "gemini-3.1-flash-lite"`, while all other extraction files record `gemini-3.5-flash-lite`.

## Graph

The graph is built with NetworkX from the per-file extractions in `output/extractions/`.

**Merging entities.** `load_extractions()` in `src/build_graph.py` reads every extraction JSON file and combines the entity and relation lists while keeping each item's `source_file`. `merge_entities()` groups entity mentions by `entity_key(name)` — case- and punctuation-insensitive, so `"Intel Corp."` and `"intel corp"` become the same entity. For each group the most frequent surface form is the canonical name (ties keep the first seen form), the most frequent type is kept as the node type, every other surface form is listed in `aliases`, and the sorted unique source files are listed in `sources`. When a group's mentions have different types, the node gets `type_conflict = True`. On the current corpus 4,184 entity mentions merge into 3,469 nodes, 27 of which have aliases, and 44 of which have a type conflict.

**Nodes and edges.** Each canonical entity becomes one node with `name`, `type`, `aliases`, `sources` and `type_conflict` attributes. Relation subjects and objects are resolved through the same `entity_key` mapping. A relation whose subject or object is not in the graph is skipped and counted in `graph.graph["skipped_relations"]` (0 for the current corpus, because validation already kept only endpoints that exist in each file). Exact duplicate edges — same subject, relation and object — are merged into one edge keyed by relation type. A merged edge keeps the first occurrence's `source_file` and `chunk_index`, stores all evidence strings in an `evidence` list, counts occurrences in `count`, and records all occurrences in `source_files`, `chunk_indices` and `evidence_records`. The 1,056 extracted relations become 1,024 unique edges: 32 duplicate occurrences collapsed into 26 multi-occurrence edges, with a maximum `count` of 4.

**Validation rules added after the Step 6 review.** `KNOWN_BAD_PATTERNS` in `src/schema.py` lists relation-level guards as `(relation, subject_pattern, object_pattern, reason)` tuples. `validate_extraction()` checks them with case-insensitive substring matching on `entity_key` names and drops matching relations with a drop reason:

- `acquired` with subject `intel` and object `marvell`: Intel sold XScale to Marvell; direction/relation wrong.
- `acquired` with subject `intel` and object `realsense`: RealSense was spun off, not acquired.
- `acquired` with subject `intel` and object `tower semiconductor`: Intel terminated the Tower acquisition.
- `acquired` with subject `sk hynix` and object `intel`: SK Hynix acquired only Intel's NAND business.
- `competes_with` with subject `tsmc` and object `intel`: evidence is a market-cap comparison only.
- `competes_with` with subject `intel` and object `transmeta`: evidence is a licence and lawsuit settlement.

The extraction prompt in `src/prompts.py` also states that spin-offs, renamings and sales of divisions are not acquisitions, and that an agreement to buy without completion must not be recorded as `acquired`.

**Direction checks.** The prompt also gives direction rules for `acquired`, `succeeded_by` and `part_of` (including the worked example `"In 1987, Gordon Moore handed the CEO role to Andy Grove"` → `Gordon Moore — succeeded_by → Andy Grove`). `direction_warnings()` flags suspicious `acquired` sale/divestiture evidence and `succeeded_by` handover evidence without dropping relations; each warning is logged and stored in the chunk's `direction_warnings` list. The current extractions contain 6 warnings: 2 for `Samsung — acquired → Seagate Technology` (duplicated across chunks) and 4 for `Texas Instruments — acquired → Raytheon Company`, `TriQuint Semiconductor, Inc.`, `Sterling Software` and `Siemens`. All point to sales where the subject is the seller, not the buyer; the edges remain in the graph because warnings do not filter.

**Re-extraction after the direction-rule update.** Seven source files (`advanced_micro_devices.txt`, `intel.txt`, `nvidia.txt`, `samsung_electronics.txt`, `silicon_valley.txt`, `texas_instruments.txt`, `tsmc.txt`) were re-extracted with `python -m src.extract --model gemini-3.5-flash-lite --force --file <name>` (other extraction files were left untouched). Five completed with `gemini-3.5-flash-lite`; after repeated failed chunks and the daily quota limit, `nvidia.txt` and `samsung_electronics.txt` were finished with `gemini-3.1-flash-lite` (see the model note above). Every target file ended with 0 failed chunks. Final results:

| file | model | chunks processed | chunks failed | entities kept | relations kept | dropped (entities / relations) | direction warnings | drop reasons |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `advanced_micro_devices.txt` | `gemini-3.5-flash-lite` | 15 | 0 | 503 | 134 | 8 (1 / 7) | 0 | disallowed type pair 3, self-relation 2, unknown entity type 1, endpoint not a kept entity 1, missing field 1 |
| `intel.txt` | `gemini-3.5-flash-lite` | 19 | 0 | 565 | 172 | 19 (0 / 19) | 0 | disallowed type pair 16, known bad pattern 2, missing field 1 |
| `nvidia.txt` | `gemini-3.1-flash-lite` | 15 | 0 | 473 | 190 | 12 (0 / 12) | 0 | disallowed type pair 9, endpoint not a kept entity 3 |
| `samsung_electronics.txt` | `gemini-3.1-flash-lite` | 12 | 0 | 439 | 136 | 5 (2 / 3) | 2 | disallowed type pair 3, unknown entity type 2 |
| `silicon_valley.txt` | `gemini-3.5-flash-lite` | 7 | 0 | 290 | 52 | 3 (0 / 3) | 0 | endpoint not a kept entity 1, missing field 1, self-relation 1 |
| `texas_instruments.txt` | `gemini-3.5-flash-lite` | 6 | 0 | 243 | 123 | 4 (0 / 4) | 4 | endpoint not a kept entity 3, disallowed type pair 1 |
| `tsmc.txt` | `gemini-3.5-flash-lite` | 6 | 0 | 151 | 26 | 0 (0 / 0) | 0 | none |

**Running the build.** The command loads the extractions, builds the graph, saves `output/graph.gpickle`, writes `output/graph_nodes.csv` and `output/graph_edges.csv` for inspection, and prints the statistics:

```bash
python -m src.build_graph
```

Current statistics after the rebuild: 3,469 nodes (up from 3,384 on the previous graph) and 1,024 edges (up from 824); entity types Event 120, Organisation 1,042, Person 462, Place 311, Product 899, Technology 635; relation types `acquired` 102, `competes_with` 58, `developed` 133, `founded` 81, `invented` 46, `invested_in` 27, `led` 44, `located_in` 66, `manufactures` 143, `part_of` 75, `partner_of` 61, `succeeded_by` 67, `works_at` 121; 2,617 weakly connected components, the largest containing 703 nodes; 44 type conflicts and 0 skipped relations. The loaded relations rose from 853 to 1,056 and entity mentions from 4,082 to 4,184; the seven rebuilt files account for 2,664 entity mentions and 833 loaded relations. The rebuilt graph no longer contains `TSMC — competes_with → Intel`, `Intel — invested_in → Classiq`, `Intel — founded → SpectraWatt Incorporated` (replaced by `Intel — invested_in → SpectraWatt Incorporated`), `Intel — acquired → Marvell Technology Group` (replaced by incoming `Marvell Technology Group — acquired → Intel`), `Samsung — invested_in → British Gas` (now `Samsung — partner_of → British Gas`), `Samsung Electronics — succeeded_by → Intel`, `Andy Grove — succeeded_by → Gordon Moore` (now correctly `Gordon Moore — succeeded_by → Andy Grove`) or `World Labs — acquired → AMD` (now correctly `AMD — acquired → World Labs`, whose passage states the acquisition completed in November). `Lantiq`, `Mobileye` and `Classiq` no longer appear among Intel's relations, and the reversed `Samsung SDI — succeeded_by → Samsung-NEC` edge remains replaced by the correct `Samsung-NEC — succeeded_by → Samsung SDI` direction.

**Edge quality sample.** `src/quality.py` samples 20 edges with a fixed seed (`sample_edges(graph, n=20, seed=42)`) and prints each edge with its evidence and source file. It also writes `results/edge_sample.md`, a markdown table with the columns `subject`, `relation`, `object`, `evidence`, `source` and an empty `Correct?` column for manual labelling:

```bash
python -m src.quality
```

The 20-edge check from Step 5 was a small sample and is superseded by the 100-edge samples and paired comparison in the Precision section below. The Step 8 baseline sample scored 85.0% strict and 97.0% lenient precision; the Step 9 sample scored 87.0% strict and 97.0% lenient on its own. Those two raw numbers are not a valid before/after comparison because the samples share only 8 edges and two rebuilt files used a different model (see Precision and `results/precision_comparison.md`). On the 8 shared edges the paired comparison found no improvement (87.5% strict and 100.0% lenient for both old and new labels, with 0 label changes). Of the Step 5 sample's three flagged edges, `ArtX — manufactures → Flipper` is no longer in the graph after re-extracting `advanced_micro_devices.txt`, `Lucent — partner_of → Bell Labs` remains (see Known limitations), and `Samsung SDI — succeeded_by → Samsung-NEC` remains corrected as `Samsung-NEC — succeeded_by → Samsung SDI`.

## Precision

`src/precision_sample.py` measures edge precision on a reproducible stratified random sample of the current graph:

- `sample_edges_for_review(graph, n=100, seed=7)` sorts edges by `(subject, relation, object)`, gives every relation type at least 3 sampled edges where it has at least that many (and all its edges when it has fewer), then randomly fills the remaining slots from the unselected edges. Each sampled edge carries `subject`, `relation`, `object`, `evidence`, `source_file` and `count`.
- `python -m src.precision_sample --path <path>` writes a review sheet with columns `id`, `subject`, `relation`, `object`, `evidence`, `source_file`, `label` and `note`; the `label` and `note` columns start empty. The Step 8 baseline sheet is `results/precision_review.csv` (85 yes, 12 partial, 3 no; strict 85.0%, lenient 97.0%). The Step 9 sheet from the rebuilt 1,024-edge graph is `results/precision_review_v2.csv` (87 yes, 10 partial, 3 no; strict 87.0%, lenient 97.0% on its own).
- The 100 rows in each sheet were labelled manually as `yes` (the text clearly supports subject, relation and object in the stated direction), `partial` (the pair is supported but the relation type or direction is imprecise, or the evidence is only an agreement, plan or comparison) or `no` (unsupported or reversed direction) after reading the passage around the evidence in the named `data/corpus/` file. Every `partial` and `no` row has a note.
- `python -m src.precision_sample --score --path <sheet>` validates that every row has a label in `{yes, partial, no}` (case-insensitive) and prints counts, strict precision (`yes / total`), lenient precision (`(yes + partial) / total`) and per-relation precision. Empty or unrecognised labels raise a clear error.
- `python -m src.precision_sample --score-paired` scores `results/paired_edges.csv`, the union of the Step 8 and Step 9 sheets keyed by `(subject, relation, object, source_file)`. Removed edges (no longer in the current graph/extraction output) are excluded; edges present in only one extraction are not counted as wrong for the other.

### Step 10 paired comparison (Step 8 vs Step 9)

The raw Step 9 sample score is **87.0% strict (87/100) and 97.0% lenient (97/100)** vs the Step 8 baseline **85.0% strict (85/100) and 97.0% lenient (97/100)**. **These non-paired numbers are not a valid before/after comparison and should not be cited as evidence that the direction rules helped.** The samples come from different graphs and share only 8 of 100 edges, and the two extraction runs used different models for some files. The Step 10 paired comparison in `results/precision_comparison.md` is the valid comparison:

| group | edges |
| --- | ---: |
| Shared by both sheets | 8 |
| Old only, still present in current graph/extraction output | 58 |
| New only | 92 |
| Removed (old only, no longer present) | 34 |
| **Total union** | **192** |

Old-only edges total 92 (58 retained plus 34 removed). Over edges present in the current graph/extraction output, excluding removed edges and treating edges absent from an extraction as not present rather than wrong:

| extraction | present edges counted | yes | partial | no | strict precision | lenient precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Old (Step 8) | 66 | 60 | 6 | 0 | 90.9% (60/66) | 100.0% (66/66) |
| New (Step 9) | 100 | 87 | 10 | 3 | 87.0% (87/100) | 97.0% (97/100) |

On the **8 shared edges** the labels did not change (0 upgraded, 0 downgraded, 8 unchanged): both old and new labels score **87.5% strict (7/8) and 100.0% lenient (8/8)**. The paired comparison therefore shows **no improvement** in precision on the like-for-like shared subset. The direction rules are not shown to have fixed precision, and no label changes were made in the paired review.

The two extraction runs used different models for some files. The seven files rebuilt in Step 9 used:

- `advanced_micro_devices.txt` — `gemini-3.5-flash-lite`
- `intel.txt` — `gemini-3.5-flash-lite`
- `nvidia.txt` — `gemini-3.1-flash-lite`
- `samsung_electronics.txt` — `gemini-3.1-flash-lite`
- `silicon_valley.txt` — `gemini-3.5-flash-lite`
- `texas_instruments.txt` — `gemini-3.5-flash-lite`
- `tsmc.txt` — `gemini-3.5-flash-lite`

For reference only, per-relation results from scoring the Step 9 sheet alone (not a comparison) via `python -m src.precision_sample --score --path results/precision_review_v2.csv`:

| relation | sampled | yes | partial | no | strict | lenient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `acquired` | 9 | 8 | 1 | 0 | 88.9% | 100.0% |
| `competes_with` | 6 | 5 | 1 | 0 | 83.3% | 100.0% |
| `developed` | 13 | 10 | 3 | 0 | 76.9% | 100.0% |
| `founded` | 7 | 7 | 0 | 0 | 100.0% | 100.0% |
| `invented` | 4 | 4 | 0 | 0 | 100.0% | 100.0% |
| `invested_in` | 6 | 4 | 2 | 0 | 66.7% | 100.0% |
| `led` | 7 | 6 | 1 | 0 | 85.7% | 100.0% |
| `located_in` | 8 | 8 | 0 | 0 | 100.0% | 100.0% |
| `manufactures` | 10 | 10 | 0 | 0 | 100.0% | 100.0% |
| `part_of` | 7 | 4 | 1 | 2 | 57.1% | 71.4% |
| `partner_of` | 6 | 5 | 0 | 1 | 83.3% | 83.3% |
| `succeeded_by` | 5 | 4 | 1 | 0 | 80.0% | 100.0% |
| `works_at` | 12 | 12 | 0 | 0 | 100.0% | 100.0% |

Per-row labels and notes are in `results/precision_review.csv` (Step 8 baseline), `results/precision_review_v2.csv` (Step 9), and `results/paired_edges.csv` (paired union), with the computed report in `results/precision_comparison.md`.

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

## Visualisation

`src/visualise.py` renders the current graph with NetworkX and matplotlib using a fixed layout seed (`LAYOUT_SEED = 42`):

- `draw_subgraph(graph, center_name, hops=1, out_path=RESULTS_DIR / "graph_subgraph.png")` resolves `center_name` through `entity_key`, takes the undirected ego subgraph up to `hops` steps, colours nodes by entity type, sizes nodes by degree, labels edges with their relation types, and includes a legend for the entity types. An unknown entity name raises a clear `ValueError`.
- `draw_overview(graph, top_n=60, out_path=RESULTS_DIR / "graph_overview.png")` draws the induced subgraph of the `top_n` highest-degree nodes with the same colour and node-size rules and no edge labels.

Run both and print the image paths with:

```bash
python -m src.visualise
```

The committed images show a 1-hop ego subgraph centred on Robert Noyce and the 60 highest-degree entities:

![Robert Noyce 1-hop ego subgraph](results/graph_subgraph.png)

![Top 60 entities by degree](results/graph_overview.png)

## Known limitations

The following edges are still judged wrong or partial after the Step 9 re-extraction. Nothing was removed by hand: the rebuilt extractions and graph are used as produced, and `results/queries.md` records the affected query results and paths.

The precision figures in this README come from manual labelling of the Step 8 and Step 9 samples of graphs built with `gemini-3.5-flash-lite` for 18 files and `gemini-3.1-flash-lite` for `nvidia.txt` and `samsung_electronics.txt`; they describe these graphs and are not a general guarantee of precision for other runs, models or corpora.

Edges no longer in the current graph after the seven-file re-extraction:

- **`ArtX — manufactures → Flipper`** (Step 5 partial) is no longer in the graph.
- **`Samsung SDI — succeeded_by → Samsung-NEC`** remains corrected as `Samsung-NEC — succeeded_by → Samsung SDI` ("Samsung-NEC later became Samsung SDI").
- **`TSMC — competes_with → Intel`** and **`Intel — invested_in → Classiq`** are no longer in the graph.
- **`Intel — founded → SpectraWatt Incorporated`** is gone, replaced by `Intel — invested_in → SpectraWatt Incorporated` (still wrong/partial; listed below).
- **`Intel — acquired → Marvell Technology Group`** is gone, replaced by incoming `Marvell Technology Group — acquired → Intel` (still wrong/partial; listed below).
- **`Samsung — invested_in → British Gas`** is gone; the rebuilt extraction has `Samsung — partner_of → British Gas` for the announced partnership.
- **`Samsung Electronics — succeeded_by → Intel`** is gone.
- **`Andy Grove — succeeded_by → Gordon Moore`** is gone; the rebuilt edge is the correct direction `Gordon Moore — succeeded_by → Andy Grove` ("Moore handed over his position as CEO to Andy Grove in 1987").
- **`World Labs — acquired → AMD`** is gone; the rebuilt edge is `AMD — acquired → World Labs`, and the passage states the acquisition completed in November.

Still present or newly observed wrong/partial edges:

- **Direction warnings kept — `Samsung — acquired → Seagate Technology`** (`samsung_electronics.txt`, 2 warnings): Samsung sold its hard disk drive operations to Seagate Technology, so Samsung was the seller. Related sale-passage errors are **`Seagate — acquired → Samsung`** and **`Samsung Electronics — part_of → Seagate`**, both unsupported by "the hard disk division was sold to Seagate".
- **Direction warnings kept — `Texas Instruments — acquired → Raytheon Company`**, **`Texas Instruments — acquired → TriQuint Semiconductor, Inc.`**, **`Texas Instruments — acquired → Sterling Software`**, and **`Texas Instruments — acquired → Siemens`** (`texas_instruments.txt`, 4 warnings): the passage says TI sold its defense, software and industrial divisions to those buyers; all four trigger the sale-wording warning and remain in the graph because warnings do not drop relations.
- **Wrong direction/object — `Marvell Technology Group — acquired → Intel`** (`intel.txt`): Intel agreed to sell its XScale processor business to Marvell; Marvell acquired the XScale business, not Intel.
- **Wrong relation — `Intel — invested_in → SpectraWatt Incorporated`** (`intel.txt`): Intel spun off assets to form SpectraWatt, not an investment.
- **Partial — `Intel — invested_in → Intel Capital`** (`intel.txt`): the evidence only describes Intel Capital (Intel's investment arm) announcing a startup fund.
- **Agreement only (partial) — `Intel — acquired → Fulcrum Microsystems Incorporated`** and **`Intel — acquired → Telmap`** (`intel.txt`): the evidence only says Intel announced an agreement / reached a deal to acquire them; completion is not stated.
- **Partial/outdated part-of — `RealSense — part_of → Intel`** and **`Programmable Solutions Group — part_of → Intel`** (`intel.txt`): the passage says RealSense was spun off as a separate entity, and PSG was spun off and later had its majority stake sold (Intel retained a 49% passive stake).
- **Partial — `Lucent — partner_of → Bell Labs`** (`moores_law.txt`, Step 5 sample): the source mentions Lucent's Optical Networking Group at Bell Labs, an organisational affiliation rather than a partnership.
- **Partial competition comparisons — `Samsung — competes_with → Intel`**, **`Samsung Electronics — competes_with → Intel`**, and **`Samsung — competes_with → Hewlett-Packard`** (`samsung_electronics.txt`): the evidence states only that Samsung overtook or surpassed the other company in size/sales, not that they competed directly.
- **Partial/wrong succession — `Intel — succeeded_by → Fairchild Semiconductor`** (`robert_noyce.txt`): the evidence says Noyce and Moore founded Intel after leaving Fairchild; leaving is not succession.
- **Partial (retained Step 8 edges) — `Fairchild Camera and Instrument — founded → Fairchild Semiconductor International, Inc.`** (`fairchild_semiconductor.txt`): the text says the company was founded as a division of Fairchild Camera and Instrument; parent affiliation is supported, but the parent is not stated as founder.
- **Partial (retained Step 8 edge) — `Nvidia — acquired → 3dfx`** (`nvidia.txt`): Nvidia acquired 3dfx's intellectual assets, not 3dfx itself (3dfx went bankrupt).
- **Partial (retained Step 8 edge) — `Pioneer Fund — invested_in → Foundation for Research and Education on Eugenics and Dysgenics`** (`william_shockley.txt`): Pioneer Fund distributed grant funding to FREED; this is grant funding, not an investment.
- **Partial (retained Step 8 edge) — `Robert Norman — works_at → General Microelectronics`** (`integrated_circuit.txt`): the text says General Microelectronics introduced a chip developed by Norman and Wanlass; Norman's employment there is not stated.

The Step 9 100-edge precision sample has 10 partial and 3 no rows (notes for each are in `results/precision_review_v2.csv`). The 3 `no` rows are `Nemotron 3 — part_of → Ultra` (direction reversed: Ultra is a model in the Nemotron 3 family), `San Mateo County — part_of → Silicon Valley` (direction reversed: the text says Silicon Valley lies partly in southern San Mateo County), and `Nvidia — partner_of → Microsoft` (only co-mentioned in antitrust investigations). The 10 partial rows cover agreement/plan-only `acquired` or `invested_in` pairs (ASML–Hermes Microvision, Nvidia–OpenAI), lawsuit-only competition (Apple–Samsung), weak `developed` evidence (Nvidia–SoCs, Samsung–5G, TI–Harpoon), `Intel — invested_in → Intel Capital`, `Elon Musk — led → xAI`, `General Court — part_of → European Court of Justice`, and `Ivy Bridge — succeeded_by → Skylake`. No labels were changed while building the paired comparison (`relabel_note` is empty in `results/paired_edges.csv`).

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
