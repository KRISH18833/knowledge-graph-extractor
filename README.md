# knowledge-graph-extractor

LLM-based knowledge graph extraction from unstructured text: entities and relationships stored in NetworkX, with queries and graph visualisation.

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
