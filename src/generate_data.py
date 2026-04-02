"""
╔══════════════════════════════════════════════════════════════════╗
║        MARKET BASKET ANALYSIS — Data Generator                  ║
║        Generates realistic synthetic retail transactions         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ── Product catalog with realistic co-purchase affinities ──────────────────
PRODUCTS = {
    "Dairy": ["Whole Milk", "Butter", "Yogurt", "Cheese", "Cream"],
    "Bakery": ["Bread", "Rolls", "Croissants", "Bagels", "Muffins"],
    "Beverages": ["Coffee", "Tea", "Orange Juice", "Soda", "Sparkling Water"],
    "Snacks": ["Chips", "Popcorn", "Crackers", "Nuts", "Chocolate"],
    "Produce": ["Bananas", "Apples", "Tomatoes", "Onions", "Lettuce"],
    "Meat": ["Chicken Breast", "Ground Beef", "Bacon", "Sausages", "Tuna"],
    "Frozen": ["Frozen Pizza", "Ice Cream", "Frozen Fries", "Frozen Peas"],
    "Household": ["Detergent", "Toilet Paper", "Dish Soap", "Sponges"],
    "Personal Care": ["Shampoo", "Toothpaste", "Soap Bar", "Deodorant"],
    "Condiments": ["Ketchup", "Mayonnaise", "Mustard", "Hot Sauce", "Olive Oil"],
}

# Affinity rules: if item A is in cart → item B has higher probability
AFFINITIES = {
    "Whole Milk":     ["Butter", "Bread", "Coffee", "Cheese"],
    "Bread":          ["Butter", "Whole Milk", "Cheese", "Ketchup"],
    "Coffee":         ["Whole Milk", "Croissants", "Sugar"],
    "Chicken Breast": ["Onions", "Tomatoes", "Olive Oil", "Lettuce"],
    "Bacon":          ["Eggs", "Bread", "Butter", "Coffee"],
    "Chips":          ["Soda", "Popcorn", "Hot Sauce"],
    "Frozen Pizza":   ["Soda", "Ice Cream", "Chips"],
    "Pasta":          ["Tomatoes", "Olive Oil", "Cheese", "Ground Beef"],
    "Bananas":        ["Yogurt", "Whole Milk", "Apples"],
    "Shampoo":        ["Soap Bar", "Deodorant", "Toothpaste"],
    "Detergent":      ["Dish Soap", "Sponges", "Toilet Paper"],
}

ALL_ITEMS = [item for items in PRODUCTS.values() for item in items]

def weighted_basket(size: int) -> list:
    """Build a basket where affinities pull related items together."""
    basket = set()
    seed_item = random.choice(ALL_ITEMS)
    basket.add(seed_item)

    for _ in range(size - 1):
        if seed_item in AFFINITIES and random.random() < 0.65:
            candidates = AFFINITIES[seed_item]
            pick = random.choice(candidates)
            # only add if it's in our catalog
            if pick in ALL_ITEMS:
                basket.add(pick)
            else:
                basket.add(random.choice(ALL_ITEMS))
        else:
            basket.add(random.choice(ALL_ITEMS))
        # occasionally re-seed with a basket item for chain affinities
        if len(basket) > 1 and random.random() < 0.3:
            seed_item = random.choice(list(basket))

    return list(basket)


def generate_transactions(n: int = 1500) -> pd.DataFrame:
    """Generate n retail transactions."""
    rows = []
    start_date = datetime(2024, 1, 1)

    for i in range(n):
        basket_size = np.random.choice(
            [1, 2, 3, 4, 5, 6, 7, 8],
            p=[0.05, 0.15, 0.25, 0.25, 0.15, 0.08, 0.04, 0.03]
        )
        basket = weighted_basket(basket_size)
        txn_date = start_date + timedelta(
            days=random.randint(0, 364),
            hours=random.randint(8, 21),
            minutes=random.randint(0, 59)
        )
        customer_segment = random.choice(["Student", "Family", "Professional", "Senior", "Single"])

        for item in basket:
            rows.append({
                "TransactionID": f"TXN{i+1:05d}",
                "Date": txn_date.strftime("%Y-%m-%d"),
                "Hour": txn_date.hour,
                "Item": item,
                "CustomerSegment": customer_segment,
                "StoreSection": next(
                    (cat for cat, items in PRODUCTS.items() if item in items),
                    "Other"
                ),
            })

    df = pd.DataFrame(rows)
    print(f"✅  Generated {n} transactions → {len(df)} line items | {df['Item'].nunique()} unique products")
    return df


if __name__ == "__main__":
    df = generate_transactions(1500)
    df.to_csv("data/transactions.csv", index=False)
    print("💾  Saved → data/transactions.csv")
