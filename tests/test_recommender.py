from types import SimpleNamespace

import pandas as pd

import eval_recommender
from recommender import BookRecommender, format_authors, load_books


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "isbn13": 1001,
                "title": "Gilead",
                "authors": "Marilynne Robinson",
                "thumbnail": "http://example.com/1.jpg",
                "description": "A story about forgiveness, faith, and family in 1956 Iowa.",
                "average_rating": 4.2,
                "simple_categories": "Fiction",
                "joy_x": 0.9,
                "surprise_x": 0.1,
                "anger_x": 0.1,
                "fear_x": 0.2,
                "sadness_x": 0.8,
            },
            {
                "isbn13": 1002,
                "title": "Spider's Web",
                "authors": "Charles Osborne;Agatha Christie",
                "thumbnail": None,
                "description": "A suspenseful murder mystery in a country house library.",
                "average_rating": 3.8,
                "simple_categories": "fiction",
                "joy_x": 0.2,
                "surprise_x": 0.7,
                "anger_x": 0.4,
                "fear_x": 0.95,
                "sadness_x": 0.3,
            },
            {
                "isbn13": 1003,
                "title": "Deep Learning Systems",
                "authors": "A. Author;B. Author;C. Author",
                "thumbnail": "http://example.com/3.jpg",
                "description": "Practical architectures for vector search and neural networks.",
                "average_rating": 4.7,
                "simple_categories": "Nonfiction",
                "joy_x": 0.4,
                "surprise_x": 0.6,
                "anger_x": 0.05,
                "fear_x": 0.1,
                "sadness_x": 0.1,
            },
        ]
    )


def test_load_books_normalizes_categories_and_emotions(tmp_path):
    csv_path = tmp_path / "books.csv"
    _sample_df().to_csv(csv_path, index=False)

    df = load_books(csv_path)
    assert set(df["simple_categories"].unique()) == {"Fiction", "Nonfiction"}
    assert "joy" in df.columns
    assert df.loc[df["isbn13"] == 1002, "large_thumbnail"].iloc[0] == "cover-not-found.jpg"


def test_keyword_and_hybrid_recommend_with_tone_and_category(tmp_path):
    csv_path = tmp_path / "books.csv"
    _sample_df().to_csv(csv_path, index=False)
    df = load_books(csv_path)

    class FakeVectorStore:
        def similarity_search(self, query, k=50):
            return [
                SimpleNamespace(page_content="1002 murder mystery"),
                SimpleNamespace(page_content="1001 forgiveness"),
            ]

    rec = BookRecommender(df, vector_store=FakeVectorStore())

    # Hybrid search combines BM25 + semantic
    hybrid = rec.recommend("murder mystery library", category="Fiction", tone="Suspenseful", mode="hybrid")
    assert hybrid["isbn13"].iloc[0] == 1002

    # Rating filter excludes 1002 (3.8 < 4.0)
    rated = rec.recommend("story", mode="keyword", min_rating=4.0)
    assert 1002 not in rated["isbn13"].tolist()


def test_format_authors_handles_multiple_authors():
    assert format_authors("Jane Doe") == "Jane Doe"
    assert format_authors("Jane Doe;John Smith") == "Jane Doe and John Smith"
    assert format_authors("A;B;C") == "A, B, and C"


def test_eval_recommender_on_real_csv_keyword_mode():
    books = load_books()
    rec = BookRecommender(books)
    metrics = eval_recommender.evaluate_recommender(rec, mode="keyword", top_k=10)
    assert metrics["cases"] >= 2
    assert metrics["recall_at_10"] >= 0.80


def test_filters_apply_before_candidate_cutoff(tmp_path):
    path = tmp_path / "books.csv"
    _sample_df().to_csv(path, index=False)
    rec = BookRecommender(load_books(path))
    results = rec.recommend("story neural", mode="keyword", category="Nonfiction", initial_top_k=1)
    assert results["isbn13"].tolist() == [1003]


def test_versioned_chroma_collection_with_fake_embeddings(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("langchain_chroma")
    hf = pytest.importorskip("langchain_huggingface")
    from recommender import build_or_load_chroma

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            pass

        def embed_documents(self, texts):
            return [[float(len(text) % 7 + 1), 1.0, 2.0] for text in texts]

        def embed_query(self, text):
            return self.embed_documents([text])[0]

    monkeypatch.setattr(hf, "HuggingFaceEmbeddings", FakeEmbeddings)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    books = pd.DataFrame({"isbn13": [123, 456], "search_text": ["first book", "second book"]})
    store = build_or_load_chroma(books, tmp_path)
    assert store._collection.count() == 2
    assert store.similarity_search("first", k=1)[0].metadata["isbn13"] in {123, 456}
    store._collection.delete(ids=["123"])
    rebuilt = build_or_load_chroma(books, tmp_path)
    assert rebuilt._collection.count() == 2
    changed = books.copy()
    changed.loc[0, "search_text"] = "changed book"
    new_store = build_or_load_chroma(changed, tmp_path)
    assert new_store._collection.name != rebuilt._collection.name
