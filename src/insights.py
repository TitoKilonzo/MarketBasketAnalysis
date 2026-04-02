"""
╔══════════════════════════════════════════════════════════════════╗
║        MARKET BASKET ANALYSIS — Insights & Recommendations      ║
║        Cross-Sell · Bundle · Layout · Promotion Engine          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
from typing import List, Dict


# ═══════════════════════════════════════════════════════════════════
#  RECOMMENDATION ENGINE
# ═══════════════════════════════════════════════════════════════════

class BasketRecommender:
    """
    Recommend products based on what's already in a customer's cart.
    Uses precomputed association rules.
    """

    def __init__(self, rules: pd.DataFrame):
        self.rules = rules

    def recommend(self, cart_items: List[str], top_n: int = 5) -> pd.DataFrame:
        """
        Given items already in the cart, return top_n recommendations.

        Strategy:
        1. Find rules where antecedents ⊆ cart_items
        2. Exclude items already in cart
        3. Rank by lift × confidence
        """
        matched = []

        for _, row in self.rules.iterrows():
            ants = set(row["antecedents"])
            cons = set(row["consequents"])

            # Check if antecedent items are all in cart
            if ants.issubset(set(cart_items)):
                new_items = cons - set(cart_items)
                for item in new_items:
                    matched.append({
                        "recommended_item": item,
                        "because_you_have": ", ".join(sorted(ants)),
                        "confidence":       round(row["confidence"], 3),
                        "lift":             round(row["lift"], 3),
                        "support":          round(row["support"], 4),
                        "score":            round(row["lift"] * row["confidence"], 3),
                    })

        if not matched:
            return pd.DataFrame(columns=["recommended_item", "confidence", "lift", "score"])

        result = (
            pd.DataFrame(matched)
            .sort_values("score", ascending=False)
            .drop_duplicates("recommended_item")
            .head(top_n)
            .reset_index(drop=True)
        )
        return result


# ═══════════════════════════════════════════════════════════════════
#  BUNDLE GENERATOR
# ═══════════════════════════════════════════════════════════════════

def generate_bundles(rules: pd.DataFrame, min_lift: float = 1.5, top_n: int = 10) -> pd.DataFrame:
    """
    Identify the strongest product bundles for promotional pricing.
    A bundle is a set of 2+ items with high lift AND high support.
    """
    bundle_rules = rules[rules["lift"] >= min_lift].copy()
    bundle_rules["bundle_score"] = (
        bundle_rules["lift"] * 0.5 +
        bundle_rules["confidence"] * 0.3 +
        bundle_rules["support"] * 100 * 0.2
    )

    bundles = []
    for _, row in bundle_rules.nlargest(top_n * 3, "bundle_score").iterrows():
        items = sorted(list(row["antecedents"]) + list(row["consequents"]))
        bundle_str = " + ".join(items)
        bundles.append({
            "bundle":         bundle_str,
            "items_count":    len(items),
            "lift":           round(row["lift"], 3),
            "confidence":     round(row["confidence"], 3),
            "support":        round(row["support"], 4),
            "bundle_score":   round(row["bundle_score"], 3),
            "recommendation": _bundle_insight(row["lift"], row["confidence"]),
        })

    return (
        pd.DataFrame(bundles)
        .drop_duplicates("bundle")
        .head(top_n)
        .reset_index(drop=True)
    )


def _bundle_insight(lift: float, conf: float) -> str:
    if lift > 3 and conf > 0.6:
        return "🔥 Highly synergistic — Premium bundle candidate"
    elif lift > 2:
        return "✅ Strong association — Good for combo promotion"
    elif conf > 0.5:
        return "📦 Reliable co-purchase — Bundle with discount"
    else:
        return "💡 Moderate association — Test in promotion"


# ═══════════════════════════════════════════════════════════════════
#  STORE LAYOUT SUGGESTIONS
# ═══════════════════════════════════════════════════════════════════

def store_layout_suggestions(rules: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    Items frequently bought together should be placed near each other
    (or deliberately far apart to maximize store traversal).
    """
    pair_rules = rules[
        (rules["antecedent_len"] == 1) & (rules["consequent_len"] == 1)
    ].nlargest(top_n, "support").copy()

    suggestions = []
    for _, row in pair_rules.iterrows():
        freq = row["support"]
        strategy = "🏪 Place close together" if freq > 0.05 else "🔀 Consider cross-aisle placement"
        suggestions.append({
            "product_A":    row["antecedents_str"],
            "product_B":    row["consequents_str"],
            "support":      round(row["support"], 4),
            "confidence":   round(row["confidence"], 3),
            "lift":         round(row["lift"], 3),
            "layout_tip":   strategy,
        })

    return pd.DataFrame(suggestions)


# ═══════════════════════════════════════════════════════════════════
#  CROSS-SELL OPPORTUNITY MATRIX
# ═══════════════════════════════════════════════════════════════════

def cross_sell_matrix(rules: pd.DataFrame, sections_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify cross-category selling opportunities:
    rules where antecedent and consequent are in different store sections.
    """
    item_section = sections_df.drop_duplicates("Item").set_index("Item")["StoreSection"].to_dict()

    cross_opps = []
    for _, row in rules.iterrows():
        ants = list(row["antecedents"])
        cons = list(row["consequents"])
        if len(ants) == 1 and len(cons) == 1:
            a_sec = item_section.get(ants[0], "Unknown")
            c_sec = item_section.get(cons[0], "Unknown")
            if a_sec != c_sec and a_sec != "Unknown" and c_sec != "Unknown":
                cross_opps.append({
                    "item_in_cart":      ants[0],
                    "cart_section":      a_sec,
                    "recommend":         cons[0],
                    "recommend_section": c_sec,
                    "confidence":        round(row["confidence"], 3),
                    "lift":              round(row["lift"], 3),
                    "action":            f"📢 When customer buys {ants[0]} ({a_sec}), suggest {cons[0]} ({c_sec})"
                })

    return (
        pd.DataFrame(cross_opps)
        .sort_values("lift", ascending=False)
        .drop_duplicates(subset=["item_in_cart", "recommend"])
        .head(20)
        .reset_index(drop=True)
    )


# ═══════════════════════════════════════════════════════════════════
#  FULL REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════

def generate_insight_report(rules: pd.DataFrame, freq_items: pd.DataFrame,
                             df: pd.DataFrame) -> dict:
    """Compile all business insights into a structured report."""

    recommender = BasketRecommender(rules)
    bundles     = generate_bundles(rules)
    layout      = store_layout_suggestions(rules)
    cross_sell  = cross_sell_matrix(rules, df[["Item", "StoreSection"]])

    # Sample recommendations for demo carts
    demo_carts = [
        ["Whole Milk", "Bread"],
        ["Coffee", "Croissants"],
        ["Chips", "Soda"],
        ["Shampoo", "Soap Bar"],
    ]

    rec_examples = {}
    for cart in demo_carts:
        recs = recommender.recommend(cart, top_n=3)
        rec_examples[" + ".join(cart)] = recs

    return {
        "bundles":       bundles,
        "layout_tips":   layout,
        "cross_sell":    cross_sell,
        "recommendations": rec_examples,
        "total_rules":   len(rules),
        "total_items":   df["Item"].nunique(),
        "total_txns":    df["TransactionID"].nunique(),
    }


def print_insight_report(report: dict):
    print("\n" + "═" * 65)
    print("  🏪  MARKET BASKET ANALYSIS — BUSINESS INSIGHTS REPORT")
    print("═" * 65)

    print(f"\n📊  Dataset: {report['total_txns']:,} transactions · "
          f"{report['total_items']} unique items · {report['total_rules']} rules\n")

    print("─" * 65)
    print("  🎁  TOP PRODUCT BUNDLES")
    print("─" * 65)
    print(report["bundles"][["bundle", "lift", "confidence", "recommendation"]].to_string(index=False))

    print("\n" + "─" * 65)
    print("  🏪  STORE LAYOUT TIPS")
    print("─" * 65)
    print(report["layout_tips"][["product_A", "product_B", "support", "layout_tip"]].to_string(index=False))

    print("\n" + "─" * 65)
    print("  🔁  CROSS-CATEGORY OPPORTUNITIES (Top 10)")
    print("─" * 65)
    print(report["cross_sell"].head(10)[["item_in_cart", "recommend", "lift", "action"]].to_string(index=False))

    print("\n" + "─" * 65)
    print("  🤖  SAMPLE CART RECOMMENDATIONS")
    print("─" * 65)
    for cart, recs in report["recommendations"].items():
        print(f"\n  Cart: [{cart}]")
        if len(recs) == 0:
            print("    → No strong recommendations found")
        else:
            for _, r in recs.iterrows():
                print(f"    → Suggest: {r['recommended_item']:20s} "
                      f"| lift={r['lift']:.2f} | conf={r['confidence']:.2f}")

    print("\n" + "═" * 65)
