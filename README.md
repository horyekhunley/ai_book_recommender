# Semantic Book Recommender

A semantic book recommendation system that suggests books based on natural language queries, categories, and emotional tones.

## Overview

This project uses natural language processing and semantic search to recommend books based on user descriptions. It allows users to find books similar to their interests by describing what they're looking for in plain language, and further refine recommendations by category and emotional tone.

## Features

- **Semantic Search**: Find books based on natural language descriptions
- **Category Filtering**: Filter recommendations by book categories
- **Emotional Tone Sorting**: Sort recommendations by emotional tones (Happy, Surprising, Angry, Suspenseful, Sad)
- **Interactive UI**: User-friendly interface built with Gradio
- **Book Information**: Display book covers, titles, authors, and brief descriptions

## Data

The system uses several datasets:
- `books_with_emotions.csv`: Main dataset containing book information and emotional tone scores
- `tagged_description.txt`: Text descriptions used for semantic search
- Additional CSV files for data processing

## Installation

1. Clone this repository:
   ```
   git clone https://github.com/yourusername/book_recommender.git
   cd book_recommender
   ```

2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your API keys (if using OpenAI embeddings):
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## Usage

Run the application:
```
python frontend.py
```

The Gradio interface will launch in your default web browser. From there:
1. Enter a description of the type of book you're looking for
2. Optionally select a category and emotional tone
3. Click "Find recommendations" to see suggested books

## How It Works

1. The system uses HuggingFace embeddings to convert book descriptions into vector representations
2. When a user enters a query, it's converted to the same vector space
3. Semantic similarity search finds books with descriptions closest to the query
4. Results are filtered by category (if specified)
5. Results are sorted by emotional tone (if specified)
6. Top recommendations are displayed with cover images and brief descriptions

## Requirements

See `requirements.txt` for a complete list of dependencies.

## License

[Add your license information here]
