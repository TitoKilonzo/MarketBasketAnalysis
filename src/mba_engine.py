"""
╔══════════════════════════════════════════════════════════════════╗
║        MARKET BASKET ANALYSIS — Core Engine                     ║
║        Apriori · FP-Growth · Rule Mining · Metrics              ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════
#  1. DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════

def load_transactions(filepath: str) -> pd.DataFrame:
    """Load raw transaction CSV."""
    df = pd.read_csv(filepath)
    print(f"📂  Loaded: {len(df)} rows | {df['TransactionID'].nunique()} transactions")
    return df


def build_basket_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert long-format transactions → one-hot encoded basket matrix.
    Rows = TransactionIDs, Columns = Items, Values = 0/1
    """
    # Group items per transaction
    basket = (
        df.groupby(["TransactionID", "Item"])["Item"]
        .count()
        .unstack(fill_value=0)
    )
    # Binarize (quantities > 1 → 1)
    basket = basket.map(lambda x: 1 if x > 0 else 0)
    print(f"🧺  Basket matrix: {basket.shape[0]} transactions × {basket.shape[1]} items")
    return basket


def encode_transactions(transactions: list) -> pd.DataFrame:
    """Encode a list-of-lists format using TransactionEncoder."""
    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    return pd.DataFrame(te_array, columns=te.columns_)


# ═══════════════════════════════════════════════════════════════════
#  2. FREQUENT ITEMSET MINING
# ═══════════════════════════════════════════════════════════════════

def run_apriori(basket_df: pd.DataFrame, min_support: float = 0.015) -> pd.DataFrame:
    """Mine frequent itemsets using Apriori algorithm."""
    freq_items = apriori(
        basket_df.astype(bool),
        min_support=min_support,
        use_colnames=True,
        max_len=4
    )
    freq_items["length"] = freq_items["itemsets"].apply(len)
    freq_items = freq_items.sort_values("support", ascending=False)
    print(f"⚙️  Apriori → {len(freq_items)} frequent itemsets (min_support={min_support})")
    return freq_items


def run_fpgrowth(basket_df: pd.DataFrame, min_support: float = 0.015) -> pd.DataFrame:
    """Mine frequent itemsets using FP-Growth algorithm (faster)."""
    freq_items = fpgrowth(
        basket_df.astype(bool),
        min_support=min_support,
        use_colnames=True,
        max_len=4
    )
    freq_items["length"] = freq_items["itemsets"].apply(len)
    freq_items = freq_items.sort_values("support", ascending=False)
    print(f"🌳  FP-Growth → {len(freq_items)} frequent itemsets (min_support={min_support})")
    return freq_items


# ═══════════════════════════════════════════════════════════════════
#  3. ASSOCIATION RULE GENERATION
# ═══════════════════════════════════════════════════════════════════

def generate_rules(
    freq_items: pd.DataFrame,
    metric: str = "confidence",
    min_threshold: float = 0.3
) -> pd.DataFrame:
    """Generate association rules from frequent itemsets."""
    rules = association_rules(
        freq_items,
        metric=metric,
        min_threshold=min_threshold
    )

    # Additional metrics
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules["rule"] = rules["antecedents_str"] + "  →  " + rules["consequents_str"]
    rules["antecedent_len"] = rules["antecedents"].apply(len)
    rules["consequent_len"] = rules["consequents"].apply(len)

    # Conviction: how much more likely consequent is given antecedent
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    print(f"📏  Rules generated: {len(rules)} (metric={metric}, threshold={min_threshold})")
    return rules


# ═══════════════════════════════════════════════════════════════════
#  4. INSIGHT EXTRACTION
# ═══════════════════════════════════════════════════════════════════

def top_rules_by_metric(rules: pd.DataFrame, metric: str = "lift", n: int = 10) -> pd.DataFrame:
    """Return top N rules sorted by a given metric."""
    return rules.nlargest(n, metric)[
        ["rule", "support", "confidence", "lift", "conviction", "leverage"]
    ].reset_index(drop=True)


def product_pair_summary(rules: pd.DataFrame) -> pd.DataFrame:
    """Summary of strongest 1-to-1 product associations."""
    pairs = rules[
        (rules["antecedent_len"] == 1) & (rules["consequent_len"] == 1)
    ].copy()
    return pairs[["antecedents_str", "consequents_str", "support", "confidence", "lift"]]\
        .sort_values("lift", ascending=False)\
        .reset_index(drop=True)


def segment_analysis(df: pd.DataFrame, basket_df: pd.DataFrame,
                     min_support: float = 0.04) -> dict:
    """Run MBA per customer segment."""
    segments = df["CustomerSegment"].unique()
    results = {}
    for seg in segments:
        txn_ids = df[df["CustomerSegment"] == seg]["TransactionID"].unique()
        seg_basket = basket_df.loc[basket_df.index.isin(txn_ids)]
        if len(seg_basket) < 30:
            continue
        freq = run_fpgrowth(seg_basket, min_support=min_support)
        if len(freq) == 0:
            continue
        rules = generate_rules(freq, min_threshold=0.25)
        results[seg] = {"freq_items": freq, "rules": rules, "n_transactions": len(seg_basket)}
        print(f"  🔍 {seg}: {len(seg_basket)} txns | {len(rules)} rules")
    return results


if __name__ == "__main__":
    from src.generate_data import generate_transactions
    df = generate_transactions(1500)
    basket = build_basket_matrix(df)
    freq_items = run_fpgrowth(basket, min_support=0.03)
    rules = generate_rules(freq_items)
    print("\n🏆  TOP 10 RULES BY LIFT:")
    print(top_rules_by_metric(rules, "lift", 10).to_string(index=False))
