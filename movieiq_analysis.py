"""Shared reproducible analysis for MovieIQ (notebook and Streamlit app)."""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_ind, chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, balanced_accuracy_score)

ROOT = Path(__file__).resolve().parent
NUMERIC = ["budget", "revenue", "popularity", "runtime", "vote_average"]
MODEL_NUMERIC = ["budget", "popularity", "runtime", "vote_average"]
FEATURES = MODEL_NUMERIC + ["primary_genre"]
NAMES = {"budget": "Budget", "revenue": "Revenue", "popularity": "Popularity",
         "runtime": "Runtime", "vote_average": "Average vote", "primary_genre": "Genre", "success": "Success"}
COLORS = {"Successful": "#0c877e", "Unsuccessful": "#d16a45"}
sns.set_theme(style="whitegrid", palette=["#0c877e", "#d16a45"], font_scale=1.0)

def parse_genres(value):
    """Parse the list of genre dictionaries safely, never using eval."""
    try:
        items = ast.literal_eval(value) if isinstance(value, str) else value
        names = [str(x["name"]).strip() for x in items if isinstance(x, dict) and x.get("name")] if isinstance(items, list) else []
    except (ValueError, SyntaxError, TypeError):
        names = []
    return list(dict.fromkeys(names)) or ["Unspecified"]

def prepare_data(raw):
    df = raw.copy()
    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df = df.dropna(subset=NUMERIC).drop_duplicates()
    df = df.loc[(df.budget > 0) & (df.revenue > 0)].copy()
    df["genre_list"] = df.genres.apply(parse_genres)
    df["primary_genre"] = df.genre_list.str[0]
    df["success"] = (df.revenue > df.budget).astype(int)
    df["outcome"] = df.success.map({1: "Successful", 0: "Unsuccessful"})
    return df

def load_data(path=ROOT / "movies.csv"):
    return prepare_data(pd.read_csv(path))

def genre_summary(df):
    # Each film contributes once per listed genre, not once per character.
    return (df.explode("genre_list").groupby("genre_list")["success"]
            .agg(movies="size", success_rate="mean").sort_values("movies", ascending=False))

def filter_data(df, genres, min_vote):
    return df.loc[df.genre_list.apply(lambda values: bool(set(values) & set(genres))) &
                  (df.vote_average >= min_vote)].copy()

def stats_tests(df):
    a, b = df.loc[df.success == 1, "popularity"], df.loc[df.success == 0, "popularity"]
    if len(a) >= 2 and len(b) >= 2:
        t = ttest_ind(a, b, equal_var=False)
        welch = {"t": float(t.statistic), "p": float(t.pvalue), "success_mean": a.mean(), "failure_mean": b.mean()}
    else:
        welch = None
    # One mutually exclusive primary genre per film avoids double-counting.
    table = pd.crosstab(df.primary_genre, df.success)
    if table.shape[0] >= 2 and table.shape[1] == 2:
        chi, p, dof, expected = chi2_contingency(table)
        chi_result = {"chi2": chi, "p": p, "dof": dof, "min_expected": expected.min(),
                      "small_expected_pct": (expected < 5).mean() * 100}
    else:
        chi_result = None
    return welch, chi_result, table

def train_model(df):
    X, y = df[FEATURES], df.success
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    preprocess = ColumnTransformer([
        ("numeric", "passthrough", MODEL_NUMERIC),
        ("genre", OneHotEncoder(handle_unknown="ignore"), ["primary_genre"])])
    model = Pipeline([
        ("preprocess", preprocess),
        ("forest", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)
    cm = confusion_matrix(y_test, prediction, labels=[0, 1])
    measures = {"accuracy": accuracy_score(y_test, prediction),
                "precision": precision_score(y_test, prediction, zero_division=0),
                "recall": recall_score(y_test, prediction, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                "baseline_accuracy": accuracy_score(y_test, baseline),
                "train_size": len(y_train), "test_size": len(y_test)}
    raw_importance = model.named_steps["forest"].feature_importances_
    importance = pd.Series([*raw_importance[:4], raw_importance[4:].sum()], index=FEATURES).sort_values(ascending=False)
    return model, measures, cm, importance

def _finish(fig):
    fig.tight_layout()
    return fig

def plot_budget(df):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for status, color in COLORS.items():
        subset = df[df.outcome == status]
        ax.scatter(subset.budget/1e6, subset.revenue/1e6, s=14, alpha=.48, label=status, color=color)
    if len(df):
        limit = df.budget.max() / 1e6
        ax.plot([0, limit], [0, limit], "--", color="#64748b", linewidth=1, label="Revenue = budget")
    ax.set(xlabel="Budget (millions, dataset units)", ylabel="Revenue (millions, dataset units)", title="Budget vs. revenue")
    ax.legend(frameon=True, fontsize=8)
    return _finish(fig)

def plot_genres(df):
    gs = genre_summary(df)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].barh(gs.index, gs.movies, color="#287a9e")
    axes[0].invert_yaxis(); axes[0].set(title="Genre frequency", xlabel="Movies")
    ordered = gs.sort_values("success_rate", ascending=False)
    axes[1].barh(ordered.index, ordered.success_rate*100, color="#0c877e")
    axes[1].invert_yaxis(); axes[1].set(title="Genre success rate", xlabel="Successful movies (%)", xlim=(0, 100))
    return _finish(fig)

def plot_features(df):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9))
    order = ["Unsuccessful", "Successful"]
    for ax, col in zip(axes, ["popularity", "runtime", "vote_average"]):
        sns.boxplot(data=df, x="outcome", y=col, hue="outcome", palette=COLORS,
                    order=order, hue_order=order, legend=False, ax=ax)
        ax.set(xlabel="", ylabel=NAMES[col], title=NAMES[col])
        ax.tick_params(axis="x", labelsize=8)
    return _finish(fig)

def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(7, 4.8))
    corr = df[NUMERIC+["success"]].corr().rename(index=NAMES, columns=NAMES)
    sns.heatmap(corr, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", ax=ax, square=True)
    ax.set_title("Pearson correlation")
    return _finish(fig)

def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Failure (0)", "Success (1)"], yticklabels=["Failure (0)", "Success (1)"])
    ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix | held-out test set")
    return _finish(fig)

def plot_importance(importance):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    s = importance.sort_values().rename(index=NAMES)
    ax.barh(s.index, s.values, color="#287a9e")
    ax.set(xlabel="Impurity-based importance", title="Random Forest feature importance")
    return _finish(fig)

def save_charts(df, cm, importance, folder=ROOT/"assets"):
    folder.mkdir(exist_ok=True)
    for name, fig in [("budget_revenue", plot_budget(df)), ("genre_trends", plot_genres(df)),
        ("feature_distributions", plot_features(df)), ("correlation", plot_correlation(df)),
        ("confusion_matrix", plot_confusion(cm)), ("feature_importance", plot_importance(importance))]:
        fig.savefig(folder/f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

if __name__ == "__main__":
    df = load_data()
    model, metrics, cm, importance = train_model(df)
    save_charts(df, cm, importance)
    print(metrics)
    print(cm)
    print(importance)
