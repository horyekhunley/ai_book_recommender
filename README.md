# Semantic Book Recommender

A hybrid **Semantic + BM25** book recommendation system that suggests books based on natural language queries, normalized categories, minimum ratings, and emotional tones.

## Key Features

- **Hybrid Search (Reciprocal Rank Fusion):** Combines persistent **ChromaDB** (`HuggingFaceEmbeddings`) vector search with **BM25** lexical search so both conceptual descriptions and exact title/author queries rank accurately.
- **Persistent Vector Store:** Caches embeddings in `.cache/chroma_books/` instead of re-embedding ~5,200 books on every startup.
- **Emotional Tone & Category Filtering:** Normalizes emotion scores (`joy`, `surprise`, `anger`, `fear`, `sadness`) and category labels, with minimum rating filtering.
- **Interactive Gradio UI:** Includes search mode selection (`Hybrid`, `Semantic`, `Keyword`), rating slider, and one-click example queries.
- **Automated Retrieval Evaluation:** Offline `Recall@K` and `MRR` benchmark (`eval_recommender.py`) and `pytest` suite.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python frontend.py
```

## Testing & Evaluation

```bash
pip install pytest
pytest -v
python eval_recommender.py --mode keyword --top-k 10
```
