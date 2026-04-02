# 🛒 Market Basket Analysis — Web UI
### *Full-stack data mining dashboard with animated interface*

---

## ⚡ Quick Start (3 steps)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the web server
```bash
python app.py
```

### 3. Open in your browser
```
http://localhost:5000
```

That's it — no terminal commands, no scripts to understand. Everything runs through the browser UI.

---

## 🎛️ What the UI Lets You Do

| Section | Feature |
|---|---|
| **Dashboard** | Configure algorithm, support, confidence, transaction count |
| **📊 Charts** | 6 interactive dark-themed charts — click any to fullscreen |
| **📏 Rules** | Browse all association rules sorted by Lift |
| **💡 Insights** | Product bundles, cross-sell opportunities |
| **🤖 AI Recommender** | Build a cart → get AI-powered product suggestions |

---

## 🗂️ Project Structure

```
MarketBasketUI/
├── app.py                  ← Flask backend (run this)
├── requirements.txt
├── README.md
├── templates/
│   └── index.html          ← Full UI (animated canvas, dark theme)
├── src/
│   ├── generate_data.py    ← Synthetic transaction generator
│   ├── mba_engine.py       ← Apriori · FP-Growth · Rule mining
│   ├── visualize.py        ← 6 chart generators
│   └── insights.py         ← Recommender · Bundles · Cross-sell
├── data/
│   └── transactions.csv    ← Pre-generated on first run
└── outputs/                ← Charts & CSVs saved here
```

---

## 🔬 Algorithms

| | Apriori | FP-Growth |
|---|---|---|
| Speed | Moderate | Fast ✅ |
| Memory | Higher | Lower ✅ |
| Default | — | ✅ |

---

## 🛠️ Tech Stack

**Backend:** Python · Flask · mlxtend · pandas · matplotlib · networkx  
**Frontend:** Vanilla HTML/CSS/JS · Canvas API · Google Fonts (Syne + Space Mono)

---

*Built with Python + caffeine. Chips and Soda are not a coincidence.*
