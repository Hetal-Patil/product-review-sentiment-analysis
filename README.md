# Product Review Sentiment & Feedback Analysis

A data analyst project that cleans, analyzes, and extracts actionable insights from ~900 e-commerce product reviews across 6 categories — using Python, pandas, and VADER sentiment analysis.

## What it does
- **Cleans** messy review data: duplicates, missing text, missing vote counts
- **Scores sentiment** on every review using VADER (lexicon-based, tuned for short informal text)
- **Flags rating/sentiment mismatches** — reviews where the star rating disagrees with what the text actually says (useful for QA / fraud-adjacent review flagging)
- **Extracts category-level pain points** via keyword frequency on negative reviews
- **Visualizes** rating distribution, sentiment distribution, sentiment-by-category, and review volume over time

## Files
- `product_review_sentiment_analysis.ipynb` — main analysis notebook (run top to bottom)
- `data/product_reviews.csv` — the review dataset
- `generate_data.py` — script that generated the dataset
- `charts/` — exported PNG charts (usable directly in a resume/portfolio deck)
- `requirements.txt` — dependencies

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook product_review_sentiment_analysis.ipynb
```

## About the dataset
The dataset is **synthetically generated** (`generate_data.py`) to match the structure and statistical noise of real e-commerce review data — category-specific complaint language, rating/sentiment correlation with realistic noise, duplicate/missing-value messiness, and seasonal volume patterns. This was a deliberate choice to keep the project fully self-contained and instantly reproducible without needing a large external download.

**To run this on real data:** download a public review dataset (e.g. [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), Kaggle product review sets) and map it to the same columns: `review_id, product_category, product_name, reviewer_name, rating, review_text, review_date, verified_purchase, helpful_votes`. No other code changes are needed.

## Resume bullet
> Built an end-to-end sentiment analysis pipeline on 900+ product reviews using Python and VADER, uncovering category-level pain points and identifying rating/sentiment mismatches in ~9% of reviews flagged for QA review.

## Possible extensions
- Swap in a real Amazon/Kaggle dataset
- Replace VADER with a transformer sentiment classifier for higher nuance/accuracy
- Build a Streamlit or Power BI dashboard on top of the scored dataframe
