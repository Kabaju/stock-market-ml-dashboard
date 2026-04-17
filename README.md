# 📈 Stock Market ML Dashboard

An end-to-end data science project that predicts next-day stock price direction for 5 major tech tickers (AAPL, MSFT, GOOGL, AMZN, TSLA) using 20+ years of historical data, engineered technical indicators, and two machine-learning models — all wrapped in an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56-red?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 🎯 Project Overview

Built as a portfolio piece to demonstrate the full data-science workflow:

| Phase | Deliverable |
|---|---|
| **1 — Data Collection** | 24,629 rows of split/dividend-adjusted OHLCV data pulled from Yahoo Finance |
| **2 — Feature Engineering & EDA** | 5 engineered features + 22 exploratory plots |
| **3 — ML Modeling** | Logistic Regression & Random Forest classifiers with time-ordered train/test split (no data leakage) |
| **4 — Streamlit Dashboard** | Interactive app with ticker/date picker, charts, and live model predictions |

---

## 🛠️ Tech Stack

- **Python 3.12**
- **Data**: `yfinance`, `pandas`, `numpy`
- **ML**: `scikit-learn` (LogisticRegression, RandomForestClassifier, StandardScaler)
- **Viz**: `matplotlib`, `seaborn`
- **App**: `streamlit`
- **Persistence**: `joblib`

---

## 🔬 Engineered Features

| Feature | Description | Why it matters |
|---|---|---|
| `Daily_Return` | % change in close price day-over-day | Stationary; comparable across tickers and eras |
| `MA20` | 20-day simple moving average | Captures short-term trend |
| `MA50` | 50-day simple moving average | Captures medium-term trend (Golden Cross signal) |
| `Volatility20` | 20-day rolling std of returns | Captures risk regime (volatility clustering) |
| `RSI14` | 14-day Relative Strength Index | Momentum oscillator; signals overbought/oversold |

---

## 📊 Model Results (test set, 20% most recent)

| Ticker | Best Model | Accuracy | ROC-AUC |
|---|---|---|---|
| AAPL  | Random Forest       | 53.6% | 0.479 |
| MSFT  | Logistic Regression | 52.0% | 0.514 |
| GOOGL | Logistic Regression | 53.8% | 0.525 |
| AMZN  | Logistic Regression | 51.2% | 0.506 |
| **TSLA**  | **Random Forest**       | **52.8%** | **0.545** |

**Why only 50–55%?** Consistent with the [Efficient Market Hypothesis](https://en.wikipedia.org/wiki/Efficient-market_hypothesis). Technical indicators alone extract only marginal alpha — results above 0.55 AUC on this setup typically indicate data leakage. **Honest evaluation is the skill being demonstrated here.**

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/Kabaju/stock-market-ml-dashboard.git
cd stock-market-ml-dashboard

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (one-time setup)
python src/phase1_data_collection.py   # Download 20 years of OHLCV
python src/phase2_features_eda.py      # Engineer features + generate EDA plots
python src/phase3_modeling.py          # Train & evaluate models

# Launch the dashboard
streamlit run dashboard/app.py
# Open http://localhost:8501
```

**Windows shortcut**: double-click `run_dashboard.bat` after the pipeline has been run once.

---

## 📁 Project Structure

```
stock-market-ml-dashboard/
├── src/
│   ├── phase1_data_collection.py     # yfinance → /data CSVs
│   ├── phase2_features_eda.py        # Feature engineering + 22 plots
│   └── phase3_modeling.py            # LogReg + Random Forest training
├── dashboard/
│   └── app.py                        # Streamlit interactive app
├── data/                             # OHLCV + engineered features (regenerated)
├── models/                           # Trained .pkl models + scalers
├── plots/                            # Exploratory and evaluation charts
├── requirements.txt
├── run_dashboard.bat                 # Windows launcher
└── README.md
```

---

## 🔑 Key Design Decisions

1. **Chronological train/test split (no shuffle)** — the cardinal rule of time-series ML. Shuffling would leak future information into training.
2. **Scaler fit on train only** — a subtle leakage source: fitting the StandardScaler on the full dataset would let test-period statistics influence training.
3. **Price levels excluded as features** — absolute prices are non-stationary. The model uses derived, stationary features (returns, RSI, volatility).
4. **Conservative Random Forest** (`max_depth=5`, `min_samples_leaf=50`) — prevents memorization; prioritizes generalization.
5. **Binary classification over regression** — direction is a cleaner, more interpretable signal than exact returns in a high-noise domain.

---

## 📸 Dashboard Screenshots

The dashboard has four tabs:
- **Price & MAs** — Close price with MA20 / MA50 overlays, daily returns, summary stats
- **Feature Analysis** — volatility, RSI, return distribution, correlation heatmap
- **Model Signal** — next-day probability callout, two-panel signal chart, last-10 predictions
- **About** — full project documentation

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is not investment advice. Stock price prediction is a genuinely hard problem and the models here do not provide reliable trading signals.

---

## 👤 Author

**Kabaju**
- 📧 harunakabaju8@gmail.com
- 🐙 [github.com/Kabaju](https://github.com/Kabaju)

---

## 📄 License

MIT
