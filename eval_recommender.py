"""Offline retrieval evaluation (Recall@K and MRR) for the Book Recommender."""

from __future__ import annotations

import argparse

from recommender import BookRecommender, SearchMode, load_books


EVAL_QUERIES = [
    {"query": "Gilead Marilynne Robinson 1956 Iowa preacher forgiveness", "expected_isbn": 9780002005883},
    {"query": "Spider's Web Agatha Christie Charles Osborne dead body library", "expected_isbn": 9780002261982},
    {"query": "Four Past Midnight Stephen King", "expected_isbn": 9780006479888},
    {"query": "A Brief History of Time Stephen Hawking cosmology", "expected_isbn": 9780553380163},
    {"query": "The Hobbit Bilbo Baggins Middle-earth dragon", "expected_isbn": 9780618260300},
]


def evaluate_recommender(
    recommender: BookRecommender,
    *,
    mode: SearchMode = "keyword",
    top_k: int = 10,
    cases: list[dict] | None = None,
) -> dict[str, float]:
    """Evaluate Recall@K and MRR over known book-discovery queries."""
    eval_cases = cases if cases is not None else EVAL_QUERIES
    # Filter to cases whose expected_isbn exists in the loaded dataset
    present = set(recommender.books["isbn13"].tolist())
    active_cases = [c for c in eval_cases if c["expected_isbn"] in present]
    if not active_cases:
        return {f"recall_at_{top_k}": 0.0, "mrr": 0.0, "cases": 0.0, "configured_cases": float(len(eval_cases))}

    hits = 0
    rr_sum = 0.0
    for case in active_cases:
        recs = recommender.recommend(case["query"], mode=mode, final_top_k=top_k)
        isbns = recs["isbn13"].tolist()
        if case["expected_isbn"] in isbns:
            hits += 1
            rr_sum += 1.0 / (isbns.index(case["expected_isbn"]) + 1)

    n = len(active_cases)
    return {
        f"recall_at_{top_k}": hits / n,
        "mrr": rr_sum / n,
        "cases": float(n),
        "configured_cases": float(len(eval_cases)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate book recommender retrieval quality.")
    parser.add_argument("--mode", choices=["keyword", "semantic", "hybrid"], default="keyword")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-recall", type=float, default=0.80)
    args = parser.parse_args()

    books = load_books()
    recommender = BookRecommender(books)
    metrics = evaluate_recommender(recommender, mode=args.mode, top_k=args.top_k)
    recall_key = f"recall_at_{args.top_k}"
    print(f"Mode: {args.mode} | Cases: {int(metrics['cases'])}/{int(metrics['configured_cases'])}")
    print(f"Recall@{args.top_k}: {metrics[recall_key]:.2f}")
    print(f"MRR:       {metrics['mrr']:.2f}")

    if metrics[recall_key] < args.min_recall:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
