"""Hybrid semantic + BM25 book recommendation engine with emotion and category filtering."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BOOKS_CSV = ROOT / "books_with_emotions.csv"
TAGGED_PATH = ROOT / "tagged_description.txt"
CHROMA_DIR = ROOT / ".cache" / "chroma_books"

TONE_TO_COLUMN = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}

SearchMode = Literal["hybrid", "semantic", "keyword"]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


def load_books(csv_path: Path = BOOKS_CSV) -> pd.DataFrame:
    """Load and normalize the books dataset, fixing mixed category casing and emotion columns."""
    df = pd.read_csv(csv_path)

    for emotion in TONE_TO_COLUMN.values():
        if emotion not in df.columns:
            for candidate in (f"{emotion}_x", f"{emotion}_y"):
                if candidate in df.columns:
                    df[emotion] = pd.to_numeric(df[candidate], errors="coerce").fillna(0.0)
                    break
            else:
                df[emotion] = 0.0

    df["title"] = df["title"].fillna("Untitled").astype(str)
    df["authors"] = df["authors"].fillna("Unknown author").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    df["simple_categories"] = (
        df["simple_categories"].fillna("Unknown").astype(str).str.strip().str.title()
    )
    df["average_rating"] = pd.to_numeric(df.get("average_rating", 0.0), errors="coerce").fillna(0.0)
    df["isbn13"] = pd.to_numeric(df["isbn13"], errors="coerce").fillna(0).astype(int)

    df["large_thumbnail"] = np.where(
        df["thumbnail"].isna(),
        "cover-not-found.jpg",
        df["thumbnail"].astype(str) + "&fife=w800",
    )
    df["search_text"] = (
        df["title"] + " " + df["authors"] + " " + df["simple_categories"] + " " + df["description"]
    )
    return df


def format_authors(authors: str) -> str:
    """Format semicolon-separated author names cleanly."""
    parts = [part.strip() for part in str(authors).split(";") if part.strip()]
    if not parts:
        return "Unknown author"
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


class BM25Index:
    """Lightweight BM25 lexical retriever over book metadata and descriptions."""

    def __init__(self, books: pd.DataFrame, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.isbns = books["isbn13"].tolist()
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df_counts: Counter[str] = Counter()

        for text in books["search_text"].tolist():
            tokens = _tokenize(text)
            counts = Counter(tokens)
            self.doc_freqs.append(counts)
            self.doc_lens.append(len(tokens))
            for term in counts:
                df_counts[term] += 1

        n_docs = max(len(self.isbns), 1)
        self.avg_len = sum(self.doc_lens) / n_docs if self.doc_lens else 1.0
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df_counts.items()
        }

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        terms = _tokenize(query)
        if not terms or not self.isbns:
            return []

        scores = np.zeros(len(self.isbns), dtype=np.float32)
        for idx, (tf_map, doc_len) in enumerate(zip(self.doc_freqs, self.doc_lens)):
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / max(self.avg_len, 1e-9)))
            total = 0.0
            for term in terms:
                tf = tf_map.get(term, 0)
                if tf:
                    total += self.idf.get(term, 0.0) * (tf * (self.k1 + 1.0)) / (tf + norm)
            scores[idx] = total

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            (self.isbns[int(i)], float(scores[i]))
            for i in top_indices
            if scores[i] > 0.0
        ]


def build_or_load_chroma(
    books: pd.DataFrame,
    persist_dir: Path = CHROMA_DIR,
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Any:
    """Build a versioned collection with ISBNs stored in document metadata."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    fingerprint = hashlib.sha256(
        (embedding_model + books[["isbn13", "search_text"]].to_csv(index=False)).encode("utf-8")
    ).hexdigest()[:24]
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    persist_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=f"books_{fingerprint}",
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    if store._collection.count() != len(books):
        store.reset_collection()
        for start in range(0, len(books), 128):
            batch = books.iloc[start:start + 128]
            docs = [
                Document(page_content=row.search_text, metadata={"isbn13": int(row.isbn13)})
                for row in batch.itertuples()
            ]
            store.add_documents(docs, ids=[str(row.isbn13) for row in batch.itertuples()])
    return store


class BookRecommender:
    """Hybrid recommender combining BM25 lexical search and Chroma vector search via RRF."""

    def __init__(
        self,
        books: pd.DataFrame,
        *,
        vector_store: Any | None = None,
        persist_dir: Path = CHROMA_DIR,
        tagged_path: Path = TAGGED_PATH,
    ) -> None:
        self.books = books.reset_index(drop=True)
        self.bm25 = BM25Index(self.books)
        self._vector_store = vector_store
        self._persist_dir = persist_dir
        self._tagged_path = tagged_path

    def _get_vector_store(self) -> Any:
        if self._vector_store is None:
            self._vector_store = build_or_load_chroma(
                books=self.books,
                persist_dir=self._persist_dir,
            )
        return self._vector_store

    def _semantic_ranks(self, query: str, top_k: int) -> list[int]:
        docs = self._get_vector_store().similarity_search(query, k=top_k)
        isbns: list[int] = []
        for doc in docs:
            metadata = getattr(doc, "metadata", {})
            token = str(metadata.get("isbn13", ""))
            if not token:
                words = doc.page_content.strip('" ').split()
                token = words[0] if words else ""
            if token.isdigit():
                isbns.append(int(token))
        return list(dict.fromkeys(isbns))

    def recommend(
        self,
        query: str,
        *,
        category: str = "All",
        tone: str = "All",
        mode: SearchMode = "hybrid",
        min_rating: float = 0.0,
        initial_top_k: int = 50,
        final_top_k: int = 16,
    ) -> pd.DataFrame:
        """Return top recommended books ranked by hybrid RRF, semantic, or keyword search."""
        if not query.strip():
            return self.books.head(0).copy()

        rrf_scores: dict[int, float] = {}
        k_rrf = 60.0

        eligible = self.books
        if category and category != "All":
            eligible = eligible[eligible["simple_categories"] == category]
        if min_rating > 0.0:
            eligible = eligible[eligible["average_rating"] >= min_rating]
        allowed = set(eligible["isbn13"])
        if not allowed:
            return self.books.head(0).copy()

        if mode in ("keyword", "hybrid"):
            matches = [(isbn, score) for isbn, score in self.bm25.search(
                query, top_k=len(self.books)
            ) if isbn in allowed][:initial_top_k]
            for rank, (isbn, _) in enumerate(matches, start=1):
                rrf_scores[isbn] = rrf_scores.get(isbn, 0.0) + 1.0 / (k_rrf + rank)

        if mode in ("semantic", "hybrid"):
            fetch_k = min(max(initial_top_k, 1), len(self.books))
            while True:
                matches = [isbn for isbn in self._semantic_ranks(query, fetch_k) if isbn in allowed]
                if len(matches) >= initial_top_k or fetch_k >= len(self.books):
                    break
                fetch_k = min(fetch_k * 2, len(self.books))
            for rank, isbn in enumerate(matches[:initial_top_k], start=1):
                rrf_scores[isbn] = rrf_scores.get(isbn, 0.0) + 1.0 / (k_rrf + rank)

        if not rrf_scores:
            return self.books.head(0).copy()

        candidates = self.books[self.books["isbn13"].isin(rrf_scores)].copy()
        candidates["match_score"] = candidates["isbn13"].map(rrf_scores)
        candidates = candidates.sort_values(by="match_score", ascending=False)

        if category and category != "All":
            candidates = candidates[candidates["simple_categories"] == category]
        if min_rating > 0.0:
            candidates = candidates[candidates["average_rating"] >= min_rating]

        tone_col = TONE_TO_COLUMN.get(tone)
        if tone_col and tone_col in candidates.columns and not candidates.empty:
            relevance = candidates["match_score"] / candidates["match_score"].max()
            tone_scores = pd.to_numeric(candidates[tone_col], errors="coerce").fillna(0).clip(0, 1)
            candidates["ranking_score"] = 0.8 * relevance + 0.2 * tone_scores
            candidates = candidates.sort_values("ranking_score", ascending=False, kind="stable")

        return candidates.head(final_top_k).reset_index(drop=True)
