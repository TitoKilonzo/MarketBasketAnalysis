"""
╔══════════════════════════════════════════════════════════╗
║   Market Basket Analysis — Flask Web Application         ║
║   Run: python app.py  →  http://localhost:5000           ║
╚══════════════════════════════════════════════════════════╝
"""

import os, sys, json, base64, threading, time
from pathlib import Path
from flask import Flask, render_template, jsonify, request, Response

sys.path.insert(0, os.path.dirname(__file__))

from src.generate_data import generate_transactions
from src.mba_engine    import (load_transactions, build_basket_matrix,
                                run_fpgrowth, run_apriori, generate_rules,
                                top_rules_by_metric, product_pair_summary)
from src.visualize     import (plot_overview_dashboard, plot_scl_scatter,
                                plot_network_graph, plot_confidence_heatmap,
                                plot_top_rules, plot_frequent_itemsets)
from src.insights      import (BasketRecommender, generate_bundles,
                                store_layout_suggestions, cross_sell_matrix,
                                generate_insight_report)

import pandas as pd

app = Flask(__name__)

# ── Shared pipeline state ─────────────────────────────────────────
STATE = {
    "status":      "idle",   # idle | running | done | error
    "progress":    0,
    "log":         [],
    "df":          None,
    "basket":      None,
    "freq_items":  None,
    "rules":       None,
    "report":      None,
}
LOCK = threading.Lock()

DATA_PATH = "data/transactions.csv"
OUT_PATH  = "outputs"
os.makedirs(OUT_PATH, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────

def img_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def log(msg: str, pct: int = None):
    with LOCK:
        STATE["log"].append(msg)
        if pct is not None:
            STATE["progress"] = pct
        print(msg)


# ── Pipeline runner (background thread) ──────────────────────────

def run_pipeline(algorithm="fpgrowth", support=0.015, confidence=0.15, n_txns=1500):
    with LOCK:
        STATE.update({"status": "running", "progress": 0, "log": []})

    try:
        log("🔄 Generating / loading transactions...", 5)
        if not os.path.exists(DATA_PATH):
            df = generate_transactions(n_txns)
            df.to_csv(DATA_PATH, index=False)
        else:
            df = load_transactions(DATA_PATH)

        log(f"✅ Loaded {df['TransactionID'].nunique():,} transactions · {df['Item'].nunique()} products", 15)

        log("🧺 Building basket matrix...", 25)
        basket = build_basket_matrix(df)
        log(f"✅ Matrix: {basket.shape[0]} rows × {basket.shape[1]} items", 30)

        log(f"⛏️  Mining itemsets [{algorithm.upper()}]...", 38)
        freq_items = (run_apriori if algorithm == "apriori" else run_fpgrowth)(basket, min_support=support)
        if len(freq_items[freq_items["length"] > 1]) < 3:
            freq_items = run_fpgrowth(basket, min_support=0.012)
        log(f"✅ {len(freq_items)} frequent itemsets discovered", 50)

        log("📏 Generating association rules...", 58)
        rules = generate_rules(freq_items, min_threshold=confidence)
        if len(rules) == 0:
            rules = generate_rules(freq_items, min_threshold=0.12)
        log(f"✅ {len(rules)} rules generated", 65)

        log("📊 Rendering charts...", 72)
        plot_overview_dashboard(df, f"{OUT_PATH}/01_overview_dashboard.png")
        log("  ↳ Overview dashboard", 75)
        plot_scl_scatter(rules, f"{OUT_PATH}/02_support_confidence_lift.png")
        log("  ↳ Support·Confidence·Lift scatter", 78)
        plot_network_graph(rules, save_path=f"{OUT_PATH}/03_association_network.png")
        log("  ↳ Association network graph", 81)
        plot_confidence_heatmap(rules, save_path=f"{OUT_PATH}/04_confidence_heatmap.png")
        log("  ↳ Confidence heatmap", 84)
        plot_top_rules(rules, save_path=f"{OUT_PATH}/05_top_rules.png")
        log("  ↳ Top rules chart", 87)
        plot_frequent_itemsets(freq_items, save_path=f"{OUT_PATH}/06_frequent_itemsets.png")
        log("  ↳ Frequent itemsets chart", 90)

        log("💡 Extracting business insights...", 93)
        report = generate_insight_report(rules, freq_items, df)
        log("✅ Insights ready", 97)

        # Save CSVs
        rules.to_csv(f"{OUT_PATH}/association_rules.csv", index=False)
        freq_items.to_csv(f"{OUT_PATH}/frequent_itemsets.csv", index=False)
        report["bundles"].to_csv(f"{OUT_PATH}/product_bundles.csv", index=False)

        with LOCK:
            STATE.update({
                "status": "done", "progress": 100,
                "df": df, "basket": basket,
                "freq_items": freq_items, "rules": rules,
                "report": report,
            })
        log("🎉 Pipeline complete!", 100)

    except Exception as e:
        with LOCK:
            STATE["status"] = "error"
            STATE["log"].append(f"❌ Error: {e}")
        raise


# ══════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def api_run():
    if STATE["status"] == "running":
        return jsonify({"error": "Pipeline already running"}), 409
    body = request.json or {}
    t = threading.Thread(
        target=run_pipeline,
        kwargs={
            "algorithm":  body.get("algorithm", "fpgrowth"),
            "support":    float(body.get("support", 0.015)),
            "confidence": float(body.get("confidence", 0.15)),
            "n_txns":     int(body.get("n_txns", 1500)),
        },
        daemon=True
    )
    t.start()
    return jsonify({"started": True})


@app.route("/api/status")
def api_status():
    with LOCK:
        return jsonify({
            "status":   STATE["status"],
            "progress": STATE["progress"],
            "log":      STATE["log"][-20:],
        })


@app.route("/api/charts")
def api_charts():
    charts = {}
    names = [
        ("overview",   "01_overview_dashboard.png"),
        ("scatter",    "02_support_confidence_lift.png"),
        ("network",    "03_association_network.png"),
        ("heatmap",    "04_confidence_heatmap.png"),
        ("top_rules",  "05_top_rules.png"),
        ("itemsets",   "06_frequent_itemsets.png"),
    ]
    for key, fname in names:
        path = f"{OUT_PATH}/{fname}"
        if os.path.exists(path):
            charts[key] = img_to_b64(path)
    return jsonify(charts)


@app.route("/api/stats")
def api_stats():
    with LOCK:
        df    = STATE.get("df")
        rules = STATE.get("rules")
        freq  = STATE.get("freq_items")
        if df is None:
            return jsonify({"ready": False})
        top = top_rules_by_metric(rules, "lift", 15).to_dict(orient="records")
        pairs = product_pair_summary(rules).head(12).to_dict(orient="records")

        # Serialise frozensets
        def clean(lst):
            out = []
            for row in lst:
                r = {}
                for k, v in row.items():
                    r[k] = str(v) if hasattr(v, "__iter__") and not isinstance(v, str) else v
                out.append(r)
            return out

        return jsonify({
            "ready":       True,
            "n_txns":      int(df["TransactionID"].nunique()),
            "n_items":     int(df["Item"].nunique()),
            "n_rules":     int(len(rules)),
            "n_itemsets":  int(len(freq)),
            "top_rules":   clean(top),
            "pairs":       clean(pairs),
        })


@app.route("/api/bundles")
def api_bundles():
    with LOCK:
        report = STATE.get("report")
        if report is None:
            return jsonify([])
        return jsonify(report["bundles"].to_dict(orient="records"))


@app.route("/api/crosssell")
def api_crosssell():
    with LOCK:
        report = STATE.get("report")
        if report is None:
            return jsonify([])
        return jsonify(report["cross_sell"].head(15).to_dict(orient="records"))


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    with LOCK:
        rules = STATE.get("rules")
    if rules is None:
        return jsonify({"error": "Run the pipeline first"}), 400
    cart = request.json.get("cart", [])
    rec  = BasketRecommender(rules)
    recs = rec.recommend(cart, top_n=6)
    return jsonify(recs.to_dict(orient="records"))


@app.route("/api/items")
def api_items():
    with LOCK:
        df = STATE.get("df")
    if df is None:
        return jsonify([])
    return jsonify(sorted(df["Item"].unique().tolist()))


if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════════╗")
    print("║  🛒  Market Basket Analysis — Web UI         ║")
    print("║  Open → http://localhost:5000                ║")
    print("╚══════════════════════════════════════════════╝\n")
    app.run(debug=False, port=5000)
