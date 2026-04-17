"""
Phase 3 -- Machine Learning Modeling
=====================================
Goal: Train a binary classifier that predicts whether tomorrow's closing
price will be HIGHER (+1) or LOWER/FLAT (0) than today's.

This is called a 'direction prediction' problem -- one of the most common
framing choices in quantitative finance.

Why binary classification and not regression?
----------------------------------------------
We COULD try to predict the exact return (e.g. +1.3%). But:
  - Exact return prediction is extremely hard; noise dominates.
  - For a trading signal we often only need to know: "should I be long or
    short?" That's a binary decision -- and easier to evaluate.
  - Accuracy, precision, and recall are more interpretable than RMSE on
    noisy financial returns.

Models we will train
---------------------
1. Logistic Regression  -- simple, fast, interpretable. Great baseline.
2. Random Forest        -- ensemble of decision trees, handles non-linearity
                          and feature interactions automatically.

Key principle: NO DATA LEAKAGE
--------------------------------
In time-series ML, the cardinal sin is training on the future and testing
on the past. We enforce a strict chronological split:
  - Train: first 80% of days (earliest dates)
  - Test:  last  20% of days (most recent dates)
We NEVER shuffle the data before splitting. Standard train_test_split()
with shuffle=True would let the model 'see the future' during training.
"""

# ---------------------------------------------------------------------------
# IMPORTS
# ---------------------------------------------------------------------------

import os
import warnings
warnings.filterwarnings("ignore")   # Suppress convergence warnings during fitting.

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
# StandardScaler: rescales each feature to have mean=0 and std=1.
# WHY: Logistic Regression uses gradient descent, which converges much
# faster when all features are on the same scale. RSI ranges 0-100 while
# Volatility20 ranges 0.5-10 -- without scaling, the optimizer chases
# the larger-magnitude feature first and may never converge properly.
# Random Forest doesn't need scaling (it uses thresholds, not distances),
# but applying it anyway does no harm and keeps the pipeline consistent.

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay,
)
# Quick glossary of metrics we'll compute:
#   Accuracy  = (correct predictions) / (total predictions)
#               Simple, but misleading if classes are imbalanced.
#   Precision = (true positives) / (true positives + false positives)
#               "Of all the days we predicted 'up', how many actually went up?"
#               High precision = few false alarms.
#   Recall    = (true positives) / (true positives + false negatives)
#               "Of all the days that actually went up, how many did we catch?"
#               High recall = few missed opportunities.
#   F1        = harmonic mean of Precision and Recall. Balances both.
#   ROC-AUC   = area under the Receiver Operating Characteristic curve.
#               Measures how well the model separates the two classes.
#               0.5 = random guessing; 1.0 = perfect separation.

import joblib
# joblib saves trained model objects to disk so Phase 4 (Streamlit) can
# load and use them without retraining every time the app starts.

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

TICKERS   = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
DATA_DIR  = os.path.join(os.path.dirname(__file__), "..", "data")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# These are the input features our models will learn from.
# We deliberately EXCLUDE raw price columns (Open, High, Low, Close)
# because absolute price levels are non-stationary and would cause the
# model to learn "AAPL was cheap in 2004" rather than generalizable signals.
FEATURE_COLS = ["Daily_Return", "MA20", "MA50", "Volatility20", "RSI14"]

TRAIN_RATIO = 0.80   # 80% of rows for training, 20% for testing.
RANDOM_STATE = 42    # Fixed seed for reproducibility. Ensures Random Forest
                     # builds the same trees every run (important for a portfolio
                     # project so your README results match re-runs).

sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# STEP 1: BUILD THE TARGET VARIABLE
# ---------------------------------------------------------------------------

def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the binary label column 'Target'.

    Target = 1  if tomorrow's Close > today's Close  (price goes UP)
    Target = 0  otherwise                            (price goes DOWN or flat)

    HOW:
      df["Close"].shift(-1) shifts the Close column UP by one row, so
      row i contains tomorrow's closing price. We compare it to today's.

    CRITICAL DETAIL -- shift(-1) introduces a 'look-ahead' on the LAST row:
      The last row has no tomorrow, so shift(-1) gives NaN there.
      We drop that row immediately to avoid feeding NaN into the model.

    WHY THIS TARGET AND NOT NEXT-DAY RETURN?
      A classifier needs a discrete label (0 or 1), not a continuous number.
      The direction (up/down) is that discrete label. If we wanted regression
      we'd keep the raw return -- that's a different project framing.
    """
    df = df.copy()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df.dropna(subset=["Target"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# STEP 2: CHRONOLOGICAL TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------

def time_split(df: pd.DataFrame, train_ratio: float = TRAIN_RATIO):
    """
    Splits the DataFrame into train and test sets IN TIME ORDER.

    We NEVER shuffle. Shuffling would let training rows from 2023 sit
    next to test rows from 2005, meaning the model implicitly 'knows the
    future' -- a form of data leakage that produces optimistically fake results.

    Example for AAPL (5,234 rows after target creation):
      Train: rows 0..4186  (dates 2004-03-15 to ~2020-11)
      Test:  rows 4187..5233 (dates ~2020-11 to 2024-12)
    """
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]
    return train, test


# ---------------------------------------------------------------------------
# STEP 3: FEATURE SCALING
# ---------------------------------------------------------------------------

def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """
    Fit StandardScaler on training data ONLY, then transform both sets.

    WHY FIT ON TRAIN ONLY:
      If we computed the scaler's mean/std from the full dataset (including
      test), the test data would influence how we scale the training data.
      That's subtle data leakage. The scaler must be 'blind' to the test set,
      just as the model itself must be.

    StandardScaler formula:  z = (x - mean) / std
      After scaling: each feature has mean=0 and std=1 in the training set.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # Learn mean/std AND transform.
    X_test_scaled  = scaler.transform(X_test)         # Apply the SAME mean/std (no refit).
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# STEP 4: TRAIN MODELS
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """
    Logistic Regression is a linear model. Despite the name, it's a
    CLASSIFIER, not a regression model.

    HOW IT WORKS (intuitively):
      It learns a weighted sum of the features, then squashes the result
      through a sigmoid function to get a probability between 0 and 1.
      If P(up) > 0.5, predict 1; otherwise predict 0.

    WHY USE IT:
      - Very fast to train.
      - Coefficients are directly interpretable: a large positive coefficient
        on RSI14 means "high RSI makes the model lean toward predicting UP".
      - Great baseline. If Random Forest doesn't beat it by much, the
        non-linear interactions aren't very important for this data.

    Key hyperparameters:
      max_iter=1000  -- the default 100 iterations often isn't enough for
                        financial data; we give it more room to converge.
      C=1.0          -- regularization strength (default). Regularization
                        penalizes large coefficients, preventing overfitting.
                        Smaller C = stronger regularization.
    """
    model = LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Random Forest is an ensemble of many decision trees trained on random
    subsets of the data (bagging) and random subsets of features (feature
    randomness).

    HOW IT WORKS (intuitively):
      Each tree independently votes "up" or "down". The forest takes the
      majority vote. Because trees are trained on different data slices,
      their errors don't all point in the same direction -- the ensemble
      error is lower than any single tree.

    WHY USE IT:
      - Handles non-linear interactions automatically. For example:
        "RSI > 70 AND Volatility is low -> likely to pull back" is a
        non-linear rule that Logistic Regression cannot learn.
      - Very robust to outliers and doesn't need feature scaling.
      - Provides feature_importances_ so we can see which features matter.

    Key hyperparameters:
      n_estimators=200  -- number of trees. More trees = more stable
                           predictions, but slower. 200 is a good balance.
      max_depth=5       -- limits how deep each tree can grow. Deep trees
                           memorize training data (overfit); shallow trees
                           generalize better. 5 levels is conservative.
      min_samples_leaf=50 -- a leaf node must have at least 50 training
                             samples. Prevents the tree from making rules
                             for tiny data slices (another anti-overfit guard).
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=50,
        random_state=RANDOM_STATE,
        n_jobs=-1,   # Use all available CPU cores in parallel.
    )
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# STEP 5: EVALUATION
# ---------------------------------------------------------------------------

def evaluate_model(name: str, model, X_test, y_test, feature_cols: list) -> dict:
    """
    Computes and prints all evaluation metrics for one model.
    Returns a results dictionary so we can compare models side by side.
    """
    y_pred = model.predict(X_test)
    # predict() returns the hard class label (0 or 1).

    y_prob = model.predict_proba(X_test)[:, 1]
    # predict_proba() returns the probability for each class.
    # [:, 1] selects the probability of class 1 (price goes UP).
    # We need this for ROC-AUC and for the Streamlit signal display in Phase 4.

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)

    print(f"\n  --- {name} ---")
    print(f"  Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1 Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Down/Flat (0)", "Up (1)"]))

    # --- Logistic Regression: print feature coefficients ---
    if hasattr(model, "coef_"):
        coef_df = pd.DataFrame({
            "Feature": feature_cols,
            "Coefficient": model.coef_[0],
        }).sort_values("Coefficient", key=abs, ascending=False)
        print("  Feature Coefficients (larger |value| = more influence):")
        print(coef_df.to_string(index=False))

    # --- Random Forest: print feature importances ---
    if hasattr(model, "feature_importances_"):
        imp_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False)
        print("  Feature Importances (higher = more splits use this feature):")
        print(imp_df.to_string(index=False))

    return {
        "name": name,
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc,
        "y_pred": y_pred, "y_prob": y_prob,
    }


# ---------------------------------------------------------------------------
# STEP 6: PLOTS
# ---------------------------------------------------------------------------

def plot_confusion_matrix(ticker: str, results: list, y_test):
    """
    A confusion matrix shows the breakdown of predictions:

              Predicted DOWN  |  Predicted UP
    Actual DOWN   TN          |      FP      <- False alarm (we said UP but it went DOWN)
    Actual UP     FN          |      TP      <- We correctly called an up day

    TN = True Negative  (correctly predicted DOWN)
    TP = True Positive  (correctly predicted UP)
    FP = False Positive (said UP, actually DOWN)
    FN = False Negative (said DOWN, actually UP)

    For a trading strategy: FP costs you money (you bought but it fell).
    FN is a missed opportunity. The model's precision/recall balance
    reflects which type of error it makes more often.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{ticker} -- Confusion Matrices", fontsize=14)

    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Pred Down", "Pred Up"],
            yticklabels=["Actual Down", "Actual Up"],
        )
        ax.set_title(res["name"])

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{ticker}_confusion_matrices.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_roc_curves(ticker: str, results: list, y_test):
    """
    ROC curve: plots True Positive Rate vs. False Positive Rate at every
    possible decision threshold.

    A random classifier's curve is a diagonal line (AUC = 0.5).
    A perfect classifier's curve hugs the top-left corner (AUC = 1.0).
    The further our curve bulges above the diagonal, the better.

    WHY AUC > ACCURACY for finance:
      If the market goes UP 53% of days, a model that always predicts UP
      gets 53% accuracy without learning anything. AUC is immune to this
      class imbalance because it evaluates the ranking, not just the
      hard threshold.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for res in results:
        RocCurveDisplay.from_predictions(
            y_test, res["y_prob"],
            name=f"{res['name']} (AUC={res['auc']:.3f})",
            ax=ax,
        )
    ax.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.50)")
    ax.set_title(f"{ticker} -- ROC Curves")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{ticker}_roc_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_feature_importance(ticker: str, rf_model, feature_cols: list):
    """
    Bar chart of Random Forest feature importances.

    Importance = average reduction in impurity (Gini) from splits on
    that feature, aggregated across all 200 trees.

    High importance means the model found that feature useful for splitting
    the data into "up" and "down" groups. This tells us which features
    are actually doing the predictive work.
    """
    imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": rf_model.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp["Feature"], imp["Importance"], color="steelblue")
    ax.set_title(f"{ticker} -- Random Forest Feature Importances")
    ax.set_xlabel("Mean Decrease in Impurity")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{ticker}_feature_importance.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_prediction_signal(ticker: str, df_test: pd.DataFrame,
                           y_prob: np.ndarray, model_name: str):
    """
    Overlays the model's predicted UP-probability on the actual Close price
    for the test period.

    This is the most useful chart for a portfolio project -- it shows how
    the model's confidence signal relates to real price movements.
    High probability spikes before big up moves = the model is working.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    ax1.plot(df_test.index, df_test["Close"], color="steelblue", linewidth=1)
    ax1.set_title(f"{ticker} -- Test Period: Close Price vs. Model Signal ({model_name})")
    ax1.set_ylabel("Close Price")

    ax2.plot(df_test.index, y_prob, color="darkorange", linewidth=0.8, alpha=0.8)
    ax2.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Decision boundary (0.5)")
    ax2.fill_between(df_test.index, y_prob, 0.5,
                     where=(y_prob > 0.5), alpha=0.2, color="green", label="Predicted UP")
    ax2.fill_between(df_test.index, y_prob, 0.5,
                     where=(y_prob < 0.5), alpha=0.2, color="red",   label="Predicted DOWN")
    ax2.set_ylabel("P(next day UP)")
    ax2.set_ylim(0, 1)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{ticker}_prediction_signal.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


def plot_summary_comparison(all_results: dict):
    """
    Final summary bar chart: accuracy and AUC for every ticker × model combo.
    Great for the README / GitHub portfolio page.
    """
    rows = []
    for ticker, results in all_results.items():
        for res in results:
            rows.append({
                "Ticker": ticker,
                "Model": res["name"],
                "Accuracy": res["accuracy"],
                "ROC-AUC": res["auc"],
            })
    summary = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["Accuracy", "ROC-AUC"]):
        sns.barplot(data=summary, x="Ticker", y=metric, hue="Model", ax=ax)
        ax.set_title(f"{metric} by Ticker and Model")
        ax.set_ylim(0.4, 0.7)
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Random baseline")
        ax.legend(fontsize=8)

    fig.suptitle("Model Performance Summary -- All Tickers", fontsize=14)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_summary_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {path}")


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Phase 3 -- ML Modeling (Binary Direction Classifier)")
    print("=" * 60)

    os.makedirs(MODEL_DIR, exist_ok=True)

    all_results = {}   # { ticker: [lr_results, rf_results] }

    for ticker in TICKERS:
        print(f"\n{'='*60}")
        print(f"  Ticker: {ticker}")
        print(f"{'='*60}")

        # ---- Load data -------------------------------------------------------
        path = os.path.join(DATA_DIR, f"{ticker}_features.csv")
        df = pd.read_csv(path, index_col=0, parse_dates=True)

        # ---- Build target label ----------------------------------------------
        df = add_target(df)
        class_balance = df["Target"].value_counts(normalize=True)
        print(f"\n  Target balance:  UP={class_balance.get(1,0)*100:.1f}%  "
              f"DOWN/FLAT={class_balance.get(0,0)*100:.1f}%")
        # A roughly 50/50 split is ideal. If it's 70/30, accuracy becomes
        # misleading (a model that always predicts "UP" gets 70% for free).

        # ---- Train / Test split ----------------------------------------------
        train_df, test_df = time_split(df)
        print(f"  Train: {len(train_df):,} rows  ({train_df.index[0].date()} "
              f"to {train_df.index[-1].date()})")
        print(f"  Test:  {len(test_df):,}  rows  ({test_df.index[0].date()} "
              f"to {test_df.index[-1].date()})")

        X_train = train_df[FEATURE_COLS]
        y_train = train_df["Target"]
        X_test  = test_df[FEATURE_COLS]
        y_test  = test_df["Target"]

        # ---- Scale features --------------------------------------------------
        X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

        # ---- Train models ----------------------------------------------------
        print("\n  Training models...")
        lr = train_logistic_regression(X_train_s, y_train)
        rf = train_random_forest(X_train_s, y_train)

        # ---- Evaluate --------------------------------------------------------
        print("\n[Evaluation]")
        lr_res = evaluate_model("Logistic Regression", lr, X_test_s, y_test, FEATURE_COLS)
        rf_res = evaluate_model("Random Forest",       rf, X_test_s, y_test, FEATURE_COLS)
        all_results[ticker] = [lr_res, rf_res]

        # ---- Plots -----------------------------------------------------------
        print("\n  Generating plots...")
        plot_confusion_matrix(ticker, [lr_res, rf_res], y_test)
        plot_roc_curves(ticker, [lr_res, rf_res], y_test)
        plot_feature_importance(ticker, rf, FEATURE_COLS)
        # Use the better model for the signal plot (by AUC).
        best = lr_res if lr_res["auc"] >= rf_res["auc"] else rf_res
        plot_prediction_signal(ticker, test_df, best["y_prob"], best["name"])

        # ---- Save models to disk ---------------------------------------------
        joblib.dump(lr,     os.path.join(MODEL_DIR, f"{ticker}_logistic.pkl"))
        joblib.dump(rf,     os.path.join(MODEL_DIR, f"{ticker}_rf.pkl"))
        joblib.dump(scaler, os.path.join(MODEL_DIR, f"{ticker}_scaler.pkl"))
        print(f"\n  Models saved to /models/{ticker}_*.pkl")

    # ---- Cross-ticker summary ------------------------------------------------
    print(f"\n{'='*60}")
    print("Summary Comparison (all tickers)")
    print(f"{'='*60}")
    plot_summary_comparison(all_results)

    # Print a clean summary table
    print(f"\n{'Ticker':<8} {'Model':<22} {'Accuracy':>9} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>6} {'AUC':>7}")
    print("-" * 70)
    for ticker, results in all_results.items():
        for res in results:
            print(f"{ticker:<8} {res['name']:<22} {res['accuracy']:>9.4f} "
                  f"{res['precision']:>10.4f} {res['recall']:>8.4f} "
                  f"{res['f1']:>6.4f} {res['auc']:>7.4f}")

    print("\nPhase 3 complete. Models saved to /models. Ready for Phase 4 -- Streamlit.")


if __name__ == "__main__":
    main()
