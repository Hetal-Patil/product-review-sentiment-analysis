"""
generate_data.py
-----------------
Generates a synthetic but realistic e-commerce product review dataset.

Why synthetic data? Public review dumps (Amazon Reviews, Yelp) are either
gated behind request forms or too large to ship in a small portfolio repo.
This generator creates reviews with the same *statistical texture* as real
review data (rating/sentiment mismatch, category-specific complaint themes,
seasonal volume swings, verified-purchase noise) so the downstream analysis
is genuinely meaningful rather than a toy. Swap in a real Kaggle/Amazon
dataset later by keeping the same column schema.
"""

import random
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)

CATEGORIES = {
    "Electronics": {
        "products": ["Wireless Earbuds Pro", "4K Streaming Stick", "Portable SSD 1TB",
                     "Smartwatch Series 5", "Bluetooth Speaker Mini", "Noise Cancelling Headphones"],
        "praise": ["sound quality is fantastic", "battery lasts all day", "setup took two minutes",
                   "build quality feels premium", "syncs instantly with my phone", "great value for the price"],
        "complaint": ["battery drains way too fast", "connection keeps dropping", "arrived with a dead pixel",
                      "charging case stopped working after a month", "software is buggy and laggy",
                      "customer support never responded"],
    },
    "Home & Kitchen": {
        "products": ["Stainless Steel Air Fryer", "Electric Kettle 1.7L", "Non-Stick Cookware Set",
                     "Robot Vacuum X200", "Memory Foam Pillow", "Ceramic Knife Set"],
        "praise": ["cooks food evenly every time", "so easy to clean", "quieter than I expected",
                   "sturdy and well made", "makes my kitchen routine so much faster", "looks great on the counter"],
        "complaint": ["stopped heating after two weeks", "coating started peeling off", "way too loud",
                      "smaller than the listing photos suggested", "plastic parts feel flimsy",
                      "leaked water from the base"],
    },
    "Beauty & Personal Care": {
        "products": ["Vitamin C Serum", "Hydrating Face Moisturizer", "Electric Facial Cleanser",
                     "Hair Straightener Pro", "SPF 50 Sunscreen", "Rechargeable Trimmer"],
        "praise": ["skin feels noticeably smoother", "absorbs quickly with no greasy residue",
                   "lasted longer than similar products I've tried", "gentle even on sensitive skin",
                   "packaging is travel friendly", "worth every penny"],
        "complaint": ["broke me out within days", "smells too strong", "pump dispenser stopped working",
                      "barely lasted three weeks", "caused irritation on sensitive skin",
                      "packaging arrived leaking"],
    },
    "Sports & Outdoors": {
        "products": ["Adjustable Dumbbell Set", "Trail Running Shoes", "Insulated Water Bottle",
                     "Yoga Mat Extra Thick", "Camping Tent 4-Person", "Resistance Bands Set"],
        "praise": ["grip is excellent even when sweaty", "kept water cold for over 24 hours",
                   "true to size and very comfortable", "held up great on rocky trails",
                   "easy to set up in under ten minutes", "perfect thickness for joint support"],
        "complaint": ["zipper broke on the first trip", "sizing runs way too small", "seams started fraying",
                      "lid doesn't seal properly and it leaks", "material tore after light use",
                      "poles bent in normal wind"],
    },
    "Books": {
        "products": ["The Silent Orchard (Novel)", "Atomic Habits Workbook", "Modern Python Cookbook",
                     "History of Ancient Trade", "Mindful Mornings Journal", "The Startup Playbook"],
        "praise": ["couldn't put it down", "explains complex ideas in a simple way",
                   "beautifully written and well paced", "practical exercises actually helped",
                   "print quality and binding are excellent", "recommended it to my whole book club"],
        "complaint": ["pages started falling out after a week", "editing errors on almost every chapter",
                      "felt repetitive after the first few chapters", "cover arrived bent and creased",
                      "content is outdated for the price", "ending felt rushed and unsatisfying"],
    },
    "Grocery": {
        "products": ["Organic Rolled Oats 2kg", "Cold Brew Coffee Concentrate", "Almond Butter Jar",
                     "Protein Bars Variety Pack", "Herbal Tea Sampler", "Extra Virgin Olive Oil 1L"],
        "praise": ["tastes fresh and authentic", "great texture, not overly sweet", "resealable packaging is handy",
                   "arrived well before the best-by date", "perfect portion size", "will definitely reorder"],
        "complaint": ["arrived past the expiration date", "jar was leaking inside the box",
                      "tastes artificial compared to the store version", "packaging was crushed on arrival",
                      "much smaller portion than advertised", "texture was off, seemed stale"],
    },
}

NEUTRAL_PHRASES = [
    "It's okay, does what it says but nothing special.",
    "Average product, met basic expectations but didn't wow me.",
    "Decent for the price, though I've used better.",
    "Not bad, not great — pretty middle of the road.",
    "Works fine so far, will update if anything changes.",
]

OPENERS_POS = ["Really happy with this purchase.", "Pleasantly surprised by this one.",
               "This exceeded my expectations.", "Been using it for a few weeks now and", "Honestly impressed —"]
OPENERS_NEG = ["Pretty disappointed with this.", "Wanted to like this but", "Regret buying this —",
               "Not what I expected at all.", "Two weeks in and"]

REVIEWER_NAMES = ["A. Sharma", "J. Patel", "M. Fernandes", "R. Gupta", "K. Nair", "S. Iyer",
                  "T. Das", "P. Verma", "N. Reddy", "L. Menon", "D'Souza", "V. Rao", "amazon_customer",
                  "H. Khan", "B. Chatterjee", "shopper_22", "G. Joshi", "review_guru", "C. Pillai", "O. Singh"]


def make_review_text(sentiment_bucket):
    cat = random.choice(list(CATEGORIES.keys()))
    info = CATEGORIES[cat]
    product = random.choice(info["products"])

    if sentiment_bucket == "positive":
        opener = random.choice(OPENERS_POS)
        detail1 = random.choice(info["praise"])
        detail2 = random.choice(info["praise"])
        text = f"{opener} The {detail1}, and {detail2}."
    elif sentiment_bucket == "negative":
        opener = random.choice(OPENERS_NEG)
        detail1 = random.choice(info["complaint"])
        detail2 = random.choice(info["complaint"])
        text = f"{opener} {detail1.capitalize()}, and on top of that {detail2}."
    else:
        text = random.choice(NEUTRAL_PHRASES)

    return cat, product, text


def sample_rating(sentiment_bucket):
    # ratings are correlated with sentiment but noisy, like real review data
    if sentiment_bucket == "positive":
        return random.choices([5, 4, 3], weights=[70, 22, 8])[0]
    elif sentiment_bucket == "negative":
        return random.choices([1, 2, 3], weights=[55, 30, 15])[0]
    else:
        return random.choices([3, 4, 2], weights=[55, 25, 20])[0]


def random_date():
    start = datetime(2025, 7, 1)
    end = datetime(2026, 6, 30)
    delta = end - start
    # weight recent months slightly higher (seasonal ramp)
    day_offset = int(random.triangular(0, delta.days, delta.days * 0.85))
    return start + timedelta(days=day_offset)


def generate(n=900):
    rows = []
    sentiment_weights = ["positive"] * 55 + ["negative"] * 30 + ["neutral"] * 15
    for i in range(n):
        bucket = random.choice(sentiment_weights)
        cat, product, text = make_review_text(bucket)
        rating = sample_rating(bucket)
        row = {
            "review_id": f"R{100000 + i}",
            "product_category": cat,
            "product_name": product,
            "reviewer_name": random.choice(REVIEWER_NAMES),
            "rating": rating,
            "review_text": text,
            "review_date": random_date().strftime("%Y-%m-%d"),
            "verified_purchase": random.choices(["Yes", "No"], weights=[85, 15])[0],
            "helpful_votes": max(0, int(random.gauss(4, 6))),
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # inject a light dose of realistic messiness for a data-cleaning step
    dup_sample = df.sample(frac=0.02, random_state=1)
    df = pd.concat([df, dup_sample], ignore_index=True)  # duplicate rows
    missing_idx = df.sample(frac=0.015, random_state=2).index
    df.loc[missing_idx, "review_text"] = None  # missing text
    df.loc[df.sample(frac=0.01, random_state=3).index, "helpful_votes"] = None

    return df.sample(frac=1, random_state=7).reset_index(drop=True)


if __name__ == "__main__":
    df = generate(900)
    df.to_csv("/home/claude/project/data/product_reviews.csv", index=False)
    print(df.shape)
    print(df.head())
