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

## Graph

The graph is built with NetworkX from the per-file extractions in `output/extractions/`.

**Merging entities.** `load_extractions()` in `src/build_graph.py` reads every extraction JSON file and combines the entity and relation lists while keeping each item's `source_file`. `merge_entities()` groups entity mentions by `entity_key(name)` — case- and punctuation-insensitive, so `"Intel Corp."` and `"intel corp"` become the same entity. For each group the most frequent surface form is the canonical name (ties keep the first seen form), the most frequent type is kept as the node type, every other surface form is listed in `aliases`, and the sorted unique source files are listed in `sources`. When a group's mentions have different types, the node gets `type_conflict = True`. On the current corpus 4,203 entity mentions merge into 3,496 nodes, 25 of which have aliases, and 38 of which have a type conflict.

**Nodes and edges.** Each canonical entity becomes one node with `name`, `type`, `aliases`, `sources` and `type_conflict` attributes. Relation subjects and objects are resolved through the same `entity_key` mapping. A relation whose subject or object is not in the graph is skipped and counted in `graph.graph["skipped_relations"]` (0 for the current corpus, because validation already kept only endpoints that exist in each file). Exact duplicate edges — same subject, relation and object — are merged into one edge keyed by relation type. A merged edge keeps the first occurrence's `source_file` and `chunk_index`, stores all evidence strings in an `evidence` list, counts occurrences in `count`, and records all occurrences in `source_files`, `chunk_indices` and `evidence_records`. The 870 extracted relations become 844 unique edges: 26 duplicate occurrences collapsed into 21 multi-occurrence edges, with a maximum `count` of 4.

**Running the build.** The command loads the extractions, builds the graph, saves `output/graph.gpickle`, writes `output/graph_nodes.csv` and `output/graph_edges.csv` for inspection, and prints the statistics:

```bash
python -m src.build_graph
```

Current statistics: 3,496 nodes and 844 edges; entity types Event 123, Organisation 1,034, Person 464, Place 314, Product 970, Technology 591; relation types `acquired` 102, `competes_with` 47, `developed` 127, `founded` 84, `invented` 40, `invested_in` 19, `led` 31, `located_in` 76, `manufactures` 80, `part_of` 35, `partner_of` 32, `succeeded_by` 52, `works_at` 119; 2,783 weakly connected components, the largest containing 576 nodes; 38 type conflicts and 0 skipped relations.

**Edge quality sample.** `src/quality.py` samples 20 edges with a fixed seed (`sample_edges(graph, n=20, seed=42)`) and prints each edge with its evidence and source file. It also writes `results/edge_sample.md`, a markdown table with the columns `subject`, `relation`, `object`, `evidence`, `source` and an empty `Correct?` column for manual labelling:

```bash
python -m src.quality
```

Each sampled evidence string was checked against the named file in `data/corpus/` and the `Correct?` column filled in. Out of 20 edges, **17 are yes, 2 are partial and 1 is no**:

- **Partial — `ArtX — manufactures → Flipper`** (`advanced_micro_devices.txt`): the source says ArtX "engineered" the Flipper graphics chip, which supports `developed` but not `manufactures`.
- **Partial — `Lucent — partner_of → Bell Labs`** (`moores_law.txt`): the source mentions Lucent's Optical Networking Group at Bell Labs, an organisational affiliation rather than a partnership (Bell Labs was Lucent's research arm).
- **No — `Samsung SDI — succeeded_by → Samsung-NEC`** (`samsung_electronics.txt`): the direction is reversed; the source says Samsung-NEC later became Samsung SDI, i.e. Samsung-NEC was succeeded by Samsung SDI.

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
