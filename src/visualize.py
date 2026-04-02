"""
╔══════════════════════════════════════════════════════════════════╗
║        MARKET BASKET ANALYSIS — Visualizations                  ║
║        Support·Confidence·Lift · Network · Heatmap · More       ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")

# ── Brand palette ──────────────────────────────────────────────────
DARK_BG   = "#0D1117"
CARD_BG   = "#161B22"
ACCENT1   = "#58A6FF"
ACCENT2   = "#3FB950"
ACCENT3   = "#F78166"
ACCENT4   = "#D2A8FF"
ACCENT5   = "#FFA657"
TEXT_COL  = "#E6EDF3"
MUTED     = "#8B949E"

PALETTE   = [ACCENT1, ACCENT2, ACCENT3, ACCENT4, ACCENT5,
             "#79C0FF", "#56D364", "#FF7B72", "#BC8CFF", "#FFB86C"]

CUSTOM_CMAP = LinearSegmentedColormap.from_list(
    "mba", ["#0D1117", "#1B3A5E", "#58A6FF", "#D2A8FF", "#F78166"]
)

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    CARD_BG,
    "axes.edgecolor":    MUTED,
    "axes.labelcolor":   TEXT_COL,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT_COL,
    "grid.color":        "#21262D",
    "grid.linewidth":    0.5,
    "font.family":       "DejaVu Sans",
    "font.size":         10,
})


# ═══════════════════════════════════════════════════════════════════
#  1. OVERVIEW DASHBOARD
# ═══════════════════════════════════════════════════════════════════

def plot_overview_dashboard(df: pd.DataFrame, save_path: str = "outputs/01_overview_dashboard.png"):
    fig = plt.figure(figsize=(20, 12), facecolor=DARK_BG)
    fig.suptitle("🛒  Market Basket Analysis — Overview Dashboard",
                 fontsize=22, color=TEXT_COL, fontweight="bold", y=0.98)

    gs = GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # (A) Top 15 most purchased items
    ax1 = fig.add_subplot(gs[0, :2])
    top_items = df["Item"].value_counts().head(15)
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(top_items))]
    bars = ax1.barh(top_items.index[::-1], top_items.values[::-1], color=colors[::-1], height=0.7)
    for bar, val in zip(bars, top_items.values[::-1]):
        ax1.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                 f"{val:,}", va="center", fontsize=9, color=TEXT_COL)
    ax1.set_xlabel("Purchase Frequency", color=MUTED)
    ax1.set_title("🏆  Top 15 Most Purchased Products", color=ACCENT1, fontsize=13, pad=10)
    ax1.tick_params(axis="y", labelsize=9)
    ax1.grid(axis="x", alpha=0.4)
    ax1.set_facecolor(CARD_BG)

    # (B) Basket size distribution
    ax2 = fig.add_subplot(gs[0, 2])
    basket_sizes = df.groupby("TransactionID")["Item"].count()
    ax2.hist(basket_sizes, bins=range(1, basket_sizes.max()+2),
             color=ACCENT2, alpha=0.85, edgecolor=DARK_BG, linewidth=0.8)
    ax2.axvline(basket_sizes.mean(), color=ACCENT3, linewidth=2, linestyle="--",
                label=f"Mean: {basket_sizes.mean():.1f}")
    ax2.set_xlabel("Items per Transaction", color=MUTED)
    ax2.set_ylabel("Frequency", color=MUTED)
    ax2.set_title("🧺  Basket Size Distribution", color=ACCENT2, fontsize=13, pad=10)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.4)

    # (C) Sales by store section
    ax3 = fig.add_subplot(gs[1, 0])
    section_counts = df["StoreSection"].value_counts()
    wedge_colors = PALETTE[:len(section_counts)]
    wedges, texts, autotexts = ax3.pie(
        section_counts.values,
        labels=section_counts.index,
        autopct="%1.1f%%",
        colors=wedge_colors,
        startangle=140,
        pctdistance=0.82,
        wedgeprops=dict(edgecolor=DARK_BG, linewidth=1.5)
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color(DARK_BG)
        at.set_fontweight("bold")
    for t in texts:
        t.set_fontsize(8)
        t.set_color(TEXT_COL)
    ax3.set_title("🏪  Sales by Store Section", color=ACCENT4, fontsize=13, pad=10)
    ax3.set_facecolor(CARD_BG)

    # (D) Purchases by hour
    ax4 = fig.add_subplot(gs[1, 1])
    hourly = df.groupby("Hour")["TransactionID"].nunique()
    ax4.fill_between(hourly.index, hourly.values, color=ACCENT1, alpha=0.3)
    ax4.plot(hourly.index, hourly.values, color=ACCENT1, linewidth=2.5, marker="o", markersize=5)
    ax4.set_xlabel("Hour of Day", color=MUTED)
    ax4.set_ylabel("Transactions", color=MUTED)
    ax4.set_title("🕐  Shopping Activity by Hour", color=ACCENT1, fontsize=13, pad=10)
    ax4.grid(alpha=0.4)

    # (E) Customer segment breakdown
    ax5 = fig.add_subplot(gs[1, 2])
    seg_data = df.groupby("CustomerSegment")["TransactionID"].nunique().sort_values(ascending=True)
    ax5.barh(seg_data.index, seg_data.values,
             color=[PALETTE[i] for i in range(len(seg_data))], height=0.6)
    ax5.set_xlabel("Unique Transactions", color=MUTED)
    ax5.set_title("👥  Customer Segments", color=ACCENT5, fontsize=13, pad=10)
    ax5.grid(axis="x", alpha=0.4)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  2. SUPPORT · CONFIDENCE · LIFT SCATTER
# ═══════════════════════════════════════════════════════════════════

def plot_scl_scatter(rules: pd.DataFrame, save_path: str = "outputs/02_support_confidence_lift.png"):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=DARK_BG)
    fig.suptitle("📐  Support · Confidence · Lift — Association Rule Metrics",
                 fontsize=18, color=TEXT_COL, fontweight="bold", y=1.01)

    # Left: Support vs Confidence, colored by Lift
    ax = axes[0]
    sc = ax.scatter(
        rules["support"], rules["confidence"],
        c=rules["lift"], cmap=CUSTOM_CMAP,
        s=rules["lift"] * 18, alpha=0.75, edgecolors=MUTED, linewidths=0.3
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Lift", color=TEXT_COL, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=MUTED)
    ax.set_xlabel("Support", color=MUTED, fontsize=11)
    ax.set_ylabel("Confidence", color=MUTED, fontsize=11)
    ax.set_title("Support vs Confidence (size & color = Lift)", color=ACCENT1, fontsize=12)
    ax.grid(alpha=0.3)

    # Annotate top 5 lift rules
    top5 = rules.nlargest(5, "lift")
    for _, row in top5.iterrows():
        label = f"{row['antecedents_str']} → {row['consequents_str']}"
        if len(label) > 35:
            label = label[:35] + "…"
        ax.annotate(label, (row["support"], row["confidence"]),
                    fontsize=7.5, color=ACCENT3,
                    xytext=(8, 4), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))

    # Right: Lift distribution
    ax2 = axes[1]
    lift_vals = rules["lift"]
    ax2.hist(lift_vals, bins=30, color=ACCENT4, alpha=0.8, edgecolor=DARK_BG, linewidth=0.8)
    ax2.axvline(1.0, color=ACCENT3, linewidth=2, linestyle="--", label="Lift = 1 (independence)")
    ax2.axvline(lift_vals.mean(), color=ACCENT2, linewidth=2, linestyle="-.",
                label=f"Mean lift = {lift_vals.mean():.2f}")
    ax2.set_xlabel("Lift Value", color=MUTED, fontsize=11)
    ax2.set_ylabel("Rule Count", color=MUTED, fontsize=11)
    ax2.set_title("📈  Lift Distribution Across All Rules", color=ACCENT4, fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  3. ASSOCIATION RULE NETWORK GRAPH
# ═══════════════════════════════════════════════════════════════════

def plot_network_graph(rules: pd.DataFrame, top_n: int = 40,
                       save_path: str = "outputs/03_association_network.png"):
    top_rules = rules.nlargest(top_n, "lift")

    G = nx.DiGraph()
    for _, row in top_rules.iterrows():
        G.add_edge(
            row["antecedents_str"], row["consequents_str"],
            weight=row["lift"],
            confidence=row["confidence"],
            support=row["support"]
        )

    fig, ax = plt.subplots(figsize=(18, 14), facecolor=DARK_BG)
    ax.set_facecolor(DARK_BG)
    fig.suptitle(f"🕸️  Association Rule Network — Top {top_n} Rules by Lift",
                 fontsize=18, color=TEXT_COL, fontweight="bold")

    pos = nx.spring_layout(G, k=2.5, iterations=80, seed=42)

    # Node sizing by degree
    degrees = dict(G.degree())
    node_sizes = [300 + degrees[n] * 200 for n in G.nodes()]
    node_colors = [ACCENT1 if degrees[n] > 2 else ACCENT2 for n in G.nodes()]

    # Edge widths and colors by lift
    lifts = [G[u][v]["weight"] for u, v in G.edges()]
    max_lift = max(lifts) if lifts else 1
    edge_widths = [0.5 + (l / max_lift) * 3.5 for l in lifts]
    edge_colors = [plt.cm.plasma(l / max_lift) for l in lifts]

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                           alpha=0.9, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, edge_color=edge_colors,
                           arrows=True, arrowsize=15, alpha=0.75,
                           connectionstyle="arc3,rad=0.1", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_color=TEXT_COL,
                            font_weight="bold", ax=ax)

    # Legend
    legend_elements = [
        mpatches.Patch(color=ACCENT1, label="High-degree node (hub)"),
        mpatches.Patch(color=ACCENT2, label="Low-degree node"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10,
              facecolor=CARD_BG, edgecolor=MUTED, labelcolor=TEXT_COL)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  4. CONFIDENCE HEATMAP (TOP ITEMS)
# ═══════════════════════════════════════════════════════════════════

def plot_confidence_heatmap(rules: pd.DataFrame, top_n: int = 15,
                            save_path: str = "outputs/04_confidence_heatmap.png"):
    pair_rules = rules[
        (rules["antecedent_len"] == 1) & (rules["consequent_len"] == 1)
    ].copy()

    top_items = list(set(
        list(pair_rules.nlargest(top_n * 2, "support")["antecedents_str"]) +
        list(pair_rules.nlargest(top_n * 2, "support")["consequents_str"])
    ))[:top_n]

    matrix = pd.DataFrame(np.nan, index=top_items, columns=top_items)
    for _, row in pair_rules.iterrows():
        a, c = row["antecedents_str"], row["consequents_str"]
        if a in top_items and c in top_items:
            matrix.loc[a, c] = row["confidence"]

    fig, ax = plt.subplots(figsize=(14, 11), facecolor=DARK_BG)
    fig.suptitle("🔥  Product-to-Product Confidence Heatmap",
                 fontsize=17, color=TEXT_COL, fontweight="bold")

    mask = matrix.isna()
    sns.heatmap(
        matrix, annot=True, fmt=".2f", cmap="YlOrRd",
        mask=mask, ax=ax, linewidths=0.5,
        linecolor=DARK_BG, cbar_kws={"label": "Confidence"},
        annot_kws={"size": 8}
    )
    ax.set_xlabel("Consequent (What they also buy)", color=MUTED, fontsize=11)
    ax.set_ylabel("Antecedent (What they bought)", color=MUTED, fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=9, colors=TEXT_COL)
    ax.tick_params(axis="y", rotation=0, labelsize=9, colors=TEXT_COL)
    ax.set_facecolor(CARD_BG)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  5. TOP RULES BAR CHART
# ═══════════════════════════════════════════════════════════════════

def plot_top_rules(rules: pd.DataFrame, save_path: str = "outputs/05_top_rules.png"):
    fig, axes = plt.subplots(1, 3, figsize=(22, 9), facecolor=DARK_BG)
    fig.suptitle("🏅  Top 12 Association Rules by Key Metrics",
                 fontsize=18, color=TEXT_COL, fontweight="bold")

    metrics = [
        ("lift",       "🚀  Top Rules by Lift",       ACCENT1),
        ("confidence", "🎯  Top Rules by Confidence", ACCENT2),
        ("support",    "📦  Top Rules by Support",    ACCENT3),
    ]

    for ax, (metric, title, color) in zip(axes, metrics):
        top = rules.nlargest(12, metric)[["rule", metric]].reset_index(drop=True)
        short_rules = top["rule"].apply(lambda r: r if len(r) <= 40 else r[:40] + "…")
        bars = ax.barh(short_rules[::-1], top[metric][::-1], color=color, alpha=0.85, height=0.65)
        for bar, val in zip(bars, top[metric][::-1]):
            ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=8.5, color=TEXT_COL)
        ax.set_title(title, color=color, fontsize=12, pad=10)
        ax.set_xlabel(metric.capitalize(), color=MUTED)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.35)
        ax.set_facecolor(CARD_BG)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  6. FREQUENT ITEMSETS SUMMARY
# ═══════════════════════════════════════════════════════════════════

def plot_frequent_itemsets(freq_items: pd.DataFrame,
                           save_path: str = "outputs/06_frequent_itemsets.png"):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), facecolor=DARK_BG)
    fig.suptitle("📦  Frequent Itemsets Analysis",
                 fontsize=18, color=TEXT_COL, fontweight="bold")

    # Left: itemset length distribution
    ax1 = axes[0]
    length_dist = freq_items["length"].value_counts().sort_index()
    bars = ax1.bar(length_dist.index, length_dist.values,
                   color=[ACCENT1, ACCENT2, ACCENT3, ACCENT4][:len(length_dist)],
                   alpha=0.85, edgecolor=DARK_BG, linewidth=1.2, width=0.6)
    for bar, val in zip(bars, length_dist.values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(val), ha="center", fontsize=11, color=TEXT_COL, fontweight="bold")
    ax1.set_xlabel("Itemset Size (# of products)", color=MUTED, fontsize=11)
    ax1.set_ylabel("Count", color=MUTED, fontsize=11)
    ax1.set_title("Itemset Size Distribution", color=ACCENT1, fontsize=13)
    ax1.set_xticks(length_dist.index)
    ax1.set_xticklabels([f"{i}-item" for i in length_dist.index])
    ax1.grid(axis="y", alpha=0.35)

    # Right: Top 20 singletons by support
    ax2 = axes[1]
    singletons = freq_items[freq_items["length"] == 1].nlargest(20, "support")
    item_labels = singletons["itemsets"].apply(lambda x: list(x)[0])
    colors_g = [PALETTE[i % len(PALETTE)] for i in range(len(singletons))]
    bars2 = ax2.barh(item_labels[::-1], singletons["support"][::-1],
                     color=colors_g[::-1], alpha=0.85, height=0.65)
    for bar, val in zip(bars2, singletons["support"][::-1]):
        ax2.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9, color=TEXT_COL)
    ax2.set_xlabel("Support", color=MUTED, fontsize=11)
    ax2.set_title("Top 20 Single-Item Support", color=ACCENT2, fontsize=13)
    ax2.grid(axis="x", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"📊  Saved: {save_path}")


# ═══════════════════════════════════════════════════════════════════
#  MASTER RUNNER
# ═══════════════════════════════════════════════════════════════════

def generate_all_charts(df, freq_items, rules):
    print("\n🎨  Generating visualizations...\n")
    plot_overview_dashboard(df)
    plot_scl_scatter(rules)
    plot_network_graph(rules)
    plot_confidence_heatmap(rules)
    plot_top_rules(rules)
    plot_frequent_itemsets(freq_items)
    print("\n✅  All charts saved to outputs/")
