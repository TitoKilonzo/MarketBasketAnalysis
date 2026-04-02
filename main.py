"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║    ███╗   ███╗██████╗  █████╗                                   ║
║    ████╗ ████║██╔══██╗██╔══██╗                                  ║
║    ██╔████╔██║██████╔╝███████║                                  ║
║    ██║╚██╔╝██║██╔══██╗██╔══██║                                  ║
║    ██║ ╚═╝ ██║██████╔╝██║  ██║                                  ║
║    ╚═╝     ╚═╝╚═════╝ ╚═╝  ╚═╝                                  ║
║                                                                  ║
║        MARKET BASKET ANALYSIS — Main Pipeline                   ║
║        Run this file to execute the full analysis               ║
╚══════════════════════════════════════════════════════════════════╝

Usage:
    python main.py                        # Full pipeline
    python main.py --no-viz               # Skip visualizations
    python main.py --algorithm apriori    # Use Apriori instead of FP-Growth
    python main.py --support 0.04         # Custom min support
    python main.py --confidence 0.35      # Custom min confidence
"""

import os
import sys
import time
import argparse
import pandas as pd

# ── Path setup ────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from src.generate_data import generate_transactions
from src.mba_engine    import (load_transactions, build_basket_matrix,
                                run_apriori, run_fpgrowth, generate_rules,
                                top_rules_by_metric, product_pair_summary,
                                segment_analysis)
from src.visualize     import generate_all_charts
from src.insights      import generate_insight_report, print_insight_report

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║  🛒  Market Basket Analysis  ·  Powered by Apriori & FP-Growth  ║
╚══════════════════════════════════════════════════════════════════╝
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Market Basket Analysis Pipeline")
    parser.add_argument("--algorithm",  default="fpgrowth", choices=["apriori", "fpgrowth"])
    parser.add_argument("--support",    type=float, default=0.015,
                        help="Minimum support threshold (default: 0.03)")
    parser.add_argument("--confidence", type=float, default=0.15,
                        help="Minimum confidence threshold (default: 0.30)")
    parser.add_argument("--no-viz",     action="store_true", help="Skip visualizations")
    parser.add_argument("--n-txns",     type=int, default=1500,
                        help="Number of transactions to generate (default: 1500)")
    return parser.parse_args()


def main():
    print(BANNER)
    args = parse_args()
    t0 = time.time()

    # ── 1. Data ───────────────────────────────────────────────────
    print("━" * 60)
    print("  STEP 1 / 5 — Data Generation & Loading")
    print("━" * 60)

    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    data_path = "data/transactions.csv"
    if not os.path.exists(data_path):
        df = generate_transactions(args.n_txns)
        df.to_csv(data_path, index=False)
    else:
        df = load_transactions(data_path)

    # ── 2. Preprocessing ──────────────────────────────────────────
    print("\n━" * 60)
    print("  STEP 2 / 5 — Preprocessing → Basket Matrix")
    print("━" * 60)
    basket = build_basket_matrix(df)

    # ── 3. Frequent Itemsets ──────────────────────────────────────
    print("\n━" * 60)
    print(f"  STEP 3 / 5 — Mining Frequent Itemsets [{args.algorithm.upper()}]")
    print("━" * 60)

    if args.algorithm == "apriori":
        freq_items = run_apriori(basket, min_support=args.support)
    else:
        freq_items = run_fpgrowth(basket, min_support=args.support)

    # ── 4. Association Rules ──────────────────────────────────────
    print("\n━" * 60)
    print("  STEP 4 / 5 — Generating Association Rules")
    print("━" * 60)

    rules = generate_rules(freq_items, min_threshold=args.confidence)

    print("\n🏆  TOP 10 RULES BY LIFT:")
    print(top_rules_by_metric(rules, "lift", 10).to_string(index=False))

    print("\n🎯  TOP 10 RULES BY CONFIDENCE:")
    print(top_rules_by_metric(rules, "confidence", 10).to_string(index=False))

    print("\n📦  STRONGEST 1-to-1 PRODUCT PAIRS:")
    print(product_pair_summary(rules).head(10).to_string(index=False))

    print("\n👥  SEGMENT-LEVEL ANALYSIS:")
    seg_results = segment_analysis(df, basket, min_support=0.04)

    # ── 5. Insights & Visualizations ─────────────────────────────
    print("\n━" * 60)
    print("  STEP 5 / 5 — Business Insights & Visualizations")
    print("━" * 60)

    report = generate_insight_report(rules, freq_items, df)
    print_insight_report(report)

    # ── Save outputs ──────────────────────────────────────────────
    rules.to_csv("outputs/association_rules.csv", index=False)
    freq_items.to_csv("outputs/frequent_itemsets.csv", index=False)
    report["bundles"].to_csv("outputs/product_bundles.csv", index=False)
    report["layout_tips"].to_csv("outputs/store_layout_tips.csv", index=False)
    report["cross_sell"].to_csv("outputs/cross_sell_opportunities.csv", index=False)
    print("\n💾  CSV outputs saved to outputs/")

    if not args.no_viz:
        generate_all_charts(df, freq_items, rules)

    elapsed = time.time() - t0
    print(f"\n{'═' * 60}")
    print(f"  ✅  Pipeline complete in {elapsed:.2f}s")
    print(f"  📁  Outputs → outputs/")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
