"""Gradio UI for the Hybrid Semantic + BM25 Book Recommender."""

from __future__ import annotations

from functools import lru_cache

import gradio as gr
from dotenv import load_dotenv

from recommender import BookRecommender, TONE_TO_COLUMN, format_authors, load_books


load_dotenv()


@lru_cache(maxsize=1)
def get_recommender() -> BookRecommender:
    books = load_books()
    return BookRecommender(books)


def recommend_books(
    query: str,
    category: str,
    tone: str,
    mode: str,
    min_rating: float,
) -> list[tuple[str, str]]:
    recommender = get_recommender()
    mode_key = mode.lower().split()[0]  # "hybrid", "semantic", or "keyword"
    recommendations = recommender.recommend(
        query,
        category=category,
        tone=tone,
        mode=mode_key,  # type: ignore[arg-type]
        min_rating=min_rating,
    )

    results: list[tuple[str, str]] = []
    for _, row in recommendations.iterrows():
        words = str(row["description"]).split()
        truncated = " ".join(words[:30]) + ("..." if len(words) > 30 else "")
        authors_str = format_authors(row["authors"])
        rating = float(row.get("average_rating", 0.0))
        caption = f"{row['title']} by {authors_str} ({rating:.1f}★): {truncated}"
        results.append((row["large_thumbnail"], caption))
    return results


books_df = load_books()
categories = ["All"] + sorted(books_df["simple_categories"].unique().tolist())
tones = ["All"] + list(TONE_TO_COLUMN.keys())
modes = ["Hybrid (Semantic + Keyword)", "Semantic", "Keyword"]

with gr.Blocks(theme=gr.themes.Glass(), title="Semantic Book Recommender") as dashboard:
    gr.Markdown(
        "# Semantic Book Recommender\n"
        "Discover books using **Hybrid Retrieval (ChromaDB + BM25 Reciprocal Rank Fusion)**, "
        "category filtering, rating thresholds, and emotional tone ranking."
    )

    with gr.Row():
        user_query = gr.Textbox(
            label="Describe a book you're looking for",
            placeholder="e.g., A story about forgiveness in 1950s rural America",
            scale=3,
        )
        category_dropdown = gr.Dropdown(choices=categories, label="Category", value="All", scale=1)
        tone_dropdown = gr.Dropdown(choices=tones, label="Emotional tone", value="All", scale=1)

    with gr.Row():
        mode_radio = gr.Radio(choices=modes, label="Search mode", value=modes[0], scale=2)
        rating_slider = gr.Slider(
            minimum=0.0, maximum=4.5, step=0.5, value=0.0, label="Minimum rating", scale=1
        )
        submit_button = gr.Button("Find recommendations", variant="primary", scale=1)

    gr.Examples(
        examples=[
            ["A story about forgiveness and family legacy", "Fiction", "Sad", "Hybrid (Semantic + Keyword)", 3.5],
            ["Agatha Christie murder mystery in a country house", "All", "Suspenseful", "Hybrid (Semantic + Keyword)", 3.5],
            ["Artificial intelligence and consciousness", "Nonfiction", "Surprising", "Hybrid (Semantic + Keyword)", 0.0],
        ],
        inputs=[user_query, category_dropdown, tone_dropdown, mode_radio, rating_slider],
    )

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label="Recommended books", columns=4, rows=4)

    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown, mode_radio, rating_slider],
        outputs=output,
    )


if __name__ == "__main__":
    dashboard.launch()
