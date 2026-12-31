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
