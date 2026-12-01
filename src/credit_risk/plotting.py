"""Static report figures (matplotlib), one consistent visual system.

Palette: validated categorical order (blue, orange, aqua first - the three
slots that stay distinguishable for colour-vision deficiency even when every
pair is compared); single-hue blue for magnitude; blue<->red with a grey
midpoint for signed quantities. Thin marks, recessive grid, no dual axes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA = SERIES[0], SERIES[1], SERIES[2]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#1b64be", "#84b9f3", "#efefef", "#f08a8a", "#c42f30"])


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        }
    )


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ data / EDA


def plot_class_balance(y: pd.Series, issue_dates: pd.Series, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 2.2]})
    counts = y.value_counts().sort_index()
    ax = axes[0]
    bars = ax.bar(["Non-default", "Default"], counts.values, color=[BLUE, ORANGE], width=0.6)
    for b, v in zip(bars, counts.values):
        ax.annotate(f"{v:,}\n({v / counts.sum():.1%})", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_title("Resolved loans by outcome")
    ax.set_ylabel("Loans")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    yr = pd.to_datetime(issue_dates).dt.year
    rate = y.groupby(yr.to_numpy()).mean()
    n = y.groupby(yr.to_numpy()).size()
    ax.plot(rate.index, rate.values * 100, marker="o", ms=6, color=ORANGE)
    for x, r, k in zip(rate.index, rate.values, n.values):
        ax.annotate(f"n={k:,}", (x, r * 100), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=TEXT_2)
    ax.axhline(y.mean() * 100, color=NEUTRAL, lw=1, ls="--")
    ax.annotate(f"overall {y.mean():.1%}", (rate.index.min(), y.mean() * 100), xytext=(0, -12),
                textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_title("Default rate by issue year (resolved loans)")
    ax.set_ylabel("Default rate (%)")
    ax.set_xticks(rate.index)
    fig.tight_layout()
    return save(fig, path)


def plot_missingness(X: pd.DataFrame, path: Path, top: int = 15) -> Path:
    miss = X.isna().mean().sort_values(ascending=False).head(top)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(miss) + 1))
    ax.barh(miss.index[::-1], miss.values[::-1] * 100, color=BLUE, height=0.6)
    for i, v in enumerate(miss.values[::-1]):
        ax.annotate(f"{v:.1%}", (v * 100, i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("Share of resolved loans missing (%)")
    ax.set_title("Missing values in application-time features")
    ax.grid(axis="y", visible=False)
    return save(fig, path)


def plot_correlation(corr: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
    ax.set_title("Correlation among engineered numeric features")
    return save(fig, path)


# ---------------------------------------------------------- dot + interval rows


def plot_interval_rows(df: pd.DataFrame, est: str, lo: str, hi: str, title: str, xlabel: str,
                       path: Path, color: str = BLUE, ref: float | None = None) -> Path:
    df = df.sort_values(est)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(df) + 1.2))
    y = np.arange(len(df))
    ax.hlines(y, df[lo], df[hi], color=color, lw=2)
    ax.plot(df[est], y, "o", ms=8, color=color, mec="white", mew=1.5)
    ax.set_yticks(y, df.index)
    if ref is not None:
        ax.axvline(ref, color=NEUTRAL, lw=1, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return save(fig, path)


# ------------------------------------------------------------ feature selection


def plot_feature_selection(table: pd.DataFrame, lasso_path: pd.DataFrame, rfecv_curve: pd.DataFrame,
                           lasso_C: float, path: Path, top: int = 20) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    t = table.sort_values("mutual_info", ascending=False).head(top)[::-1]
    colors = [BLUE if s else NEUTRAL for s in t["selected"]]
    ax.barh(t.index, t["mutual_info"], color=colors, height=0.65)
    ax.set_title(f"Mutual information (top {top})")
    ax.set_xlabel("MI with default (nats)")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="selected (>=2 votes)"), Patch(color=NEUTRAL, label="not selected")],
              loc="lower right", fontsize=8)

    ax = axes[1]
    nz = (lasso_path != 0).sum(axis=0)
    keep = lasso_path.abs().max().sort_values(ascending=False).head(8).index
    for c in lasso_path.columns:
        if c not in keep:
            ax.plot(lasso_path.index, lasso_path[c], color=GRID, lw=1)
    for i, c in enumerate(keep):
        ax.plot(lasso_path.index, lasso_path[c], color=SERIES[i % len(SERIES)], lw=1.6, label=c)
    ax.axvline(lasso_C, color=TEXT_2, ls="--", lw=1)
    ax.annotate(f"CV-chosen C={lasso_C:.3g}", (lasso_C, ax.get_ylim()[1]), xytext=(4, -12),
                textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse L1 penalty)")
    ax.set_ylabel("Coefficient (standardised)")
    ax.set_title("LASSO coefficient path")
    ax.legend(fontsize=7, loc="lower left")

    ax = axes[2]
    c = rfecv_curve
    ax.fill_between(c["n_features"], c["mean_auc"] - c["std_auc"], c["mean_auc"] + c["std_auc"],
                    color=BLUE, alpha=0.15, lw=0)
    ax.plot(c["n_features"], c["mean_auc"], color=BLUE)
    best = c.loc[c["mean_auc"].idxmax()]
    ax.plot(best["n_features"], best["mean_auc"], "o", ms=8, color=ORANGE, mec="white", mew=1.5)
    ax.annotate(f"best: {int(best['n_features'])} features\nAUC {best['mean_auc']:.4f}",
                (best["n_features"], best["mean_auc"]), xytext=(8, -28), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Number of features kept")
    ax.set_ylabel("5-fold CV ROC-AUC (mean +/- SD)")
    ax.set_title("Recursive feature elimination (RFECV)")
    fig.tight_layout()
    return save(fig, path)


# ------------------------------------------------------------- cross-validation


def plot_cv_folds(fold_tables: dict[str, pd.DataFrame], metric: str, path: Path, title: str) -> Path:
    names = list(fold_tables)
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(names) + 1.4))
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        v = fold_tables[n][metric].dropna().to_numpy()
        ax.plot(v, i + rng.uniform(-0.12, 0.12, len(v)), "o", ms=6, color=BLUE, alpha=0.75, mec="white", mew=0.8)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=ORANGE, lw=2.5)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(metric.replace("_", " ").upper() + " per fold (orange bar = mean)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    return save(fig, path)


def plot_estimator_variance(summary: pd.DataFrame, path: Path) -> Path:
    s = summary.sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for ax, col, title in [
        (axes[0], "roc_auc_estimate_sd_across_seeds", "SD of the CV estimate across re-shuffles"),
        (axes[1], "roc_auc_mean_fold_sd", "Average fold-to-fold SD within one run"),
    ]:
        ax.barh(s.index, s[col], color=BLUE, height=0.55)
        for i, v in enumerate(s[col]):
            ax.annotate(f"{v:.4f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("ROC-AUC standard deviation")
        ax.grid(axis="y", visible=False)
        ax.invert_yaxis()
    axes[1].set_yticklabels([])
    fig.tight_layout()
    return save(fig, path)


def plot_loocv_study(study: pd.DataFrame, path: Path) -> Path:
    order = ["LOOCV", "KFold (k=5)", "KFold (k=10)", "Stratified KFold (k=5)", "Stratified KFold (k=10)"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    reps = sorted(study["replicate"].unique())
    for j, r in enumerate(reps):
        s = study[study["replicate"] == r].set_index("scheme").reindex(order)
        ax.plot(range(len(order)), s["err_roc_auc"], "-o", ms=6, lw=1, color=SERIES[j % 8], alpha=0.85,
                label=f"sample {r + 1}")
    ax.axhline(0, color=NEUTRAL, lw=1, ls="--")
    ax.set_xticks(range(len(order)), order, rotation=12)
    ax.set_ylabel("Estimated - true ROC-AUC")
    ax.set_title("Small-sample CV estimates vs. true performance (each line = one sample)")
    ax.legend(fontsize=8, ncol=len(reps), loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return save(fig, path)


def plot_time_series_folds(folds: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    x = np.arange(len(folds))
    labels = folds["test_period"].tolist()
    axes[0].plot(x, folds["roc_auc"], "-o", ms=7, color=BLUE)
    axes[0].set_title("Forward-chaining CV: ROC-AUC by test period")
    axes[0].set_ylabel("ROC-AUC")
    axes[1].plot(x, folds["test_pos_rate"] * 100, "-o", ms=7, color=ORANGE)
    axes[1].set_title("Default rate of each test period")
    axes[1].set_ylabel("Default rate (%)")
    for ax in axes:
        ax.set_xticks(x, labels, rotation=25, fontsize=8, ha="right")
    fig.tight_layout()
    return save(fig, path)


# ------------------------------------------------------------------ resampling


LOWER_IS_BETTER = {"brier", "log_loss"}


def plot_resampling_heatmap(summary: pd.DataFrame, metrics: list[str], path: Path, title: str) -> Path:
    """Cells show raw values; colour shows how good each value is relative to the
    other methods in that column (blue = better, red = worse; for Brier and
    log-loss lower is better, so the colour is flipped)."""
    data = summary[metrics]
    z = (data - data.mean()) / data.std(ddof=0).replace(0, 1)
    for m in metrics:
        if m in LOWER_IS_BETTER:
            z[m] = -z[m]
    fig, ax = plt.subplots(figsize=(1.2 * len(metrics) + 3, 0.45 * len(data) + 1.8))
    ax.imshow(-z.values, cmap=DIV, vmin=-2.2, vmax=2.2, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(metrics)), [m.replace("_", " ") for m in metrics], rotation=30, ha="right")
    ax.set_yticks(range(len(data)), data.index)
    ax.grid(False)
    ax.set_title(title)
    ax.set_xlabel("Colour: blue = better than the other methods in that column, red = worse "
                  "(Brier and log-loss: lower is better)", fontsize=8, color=TEXT_2)
    return save(fig, path)


def plot_precision_recall_tradeoff(summary: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for i, (name, r) in enumerate(summary.iterrows()):
        ax.plot(r["recall"], r["precision"], "o", ms=9, color=BLUE, mec="white", mew=1.5)
        ax.annotate(name, (r["recall"], r["precision"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Recall (share of defaults caught) at threshold 0.5")
    ax.set_ylabel("Precision at threshold 0.5")
    ax.set_title(title)
    return save(fig, path)


def plot_rank_cd(mean_ranks: pd.Series, cd: float, path: Path, title: str) -> Path:
    r = mean_ranks.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(r) + 1.4))
    y = np.arange(len(r))
    ax.plot(r.values, y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
    best = r.values[0]
    ax.axvspan(best, best + cd, color=BLUE, alpha=0.10, lw=0)
    ax.annotate(f"Nemenyi CD = {cd:.2f} (methods inside the band are not\nsignificantly worse than the best-ranked)",
                (best + cd, len(r) - 0.6), fontsize=8, color=TEXT_2, ha="left", va="top", xytext=(4, 0),
                textcoords="offset points")
    ax.set_yticks(y, r.index)
    ax.invert_yaxis()
    ax.set_xlabel("Mean rank across folds (1 = best)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return save(fig, path)


# -------------------------------------------------------------------- bootstrap


def plot_bootstrap_distributions(studies: dict, path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for i, (name, st) in enumerate(studies.items()):
        c = SERIES[i]
        axes[0].hist(st.per_model["roc_auc"], bins=25, color=c, alpha=0.55, label=name)
        axes[1].hist(st.per_model["pr_auc"], bins=25, color=c, alpha=0.55, label=name)
        sd = st.proba.std(axis=0)
        axes[2].hist(sd, bins=40, color=c, alpha=0.55, label=name)
    axes[0].set_title("OOB ROC-AUC across bootstrap models")
    axes[1].set_title("OOB PR-AUC across bootstrap models")
    axes[2].set_title("Per-applicant SD of predicted PD")
    axes[0].set_xlabel("ROC-AUC")
    axes[1].set_xlabel("PR-AUC")
    axes[2].set_xlabel("SD of predicted probability across bootstrap models")
    for ax in axes:
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return save(fig, path)


def plot_coefficient_forest(coef: pd.DataFrame, path: Path, top: int = 20) -> Path:
    c = coef.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(c) + 1.4))
    y = np.arange(len(c))
    colors = [BLUE if e else NEUTRAL for e in c["ci_excludes_zero"]]
    ax.hlines(y, c["ci_low"], c["ci_high"], color=colors, lw=2)
    ax.scatter(c["mean"], y, s=40, color=colors, edgecolor="white", zorder=3)
    ax.axvline(0, color=NEUTRAL, lw=1, ls="--")
    ax.set_yticks(y, c.index, fontsize=8)
    ax.set_xlabel("Standardised log-odds coefficient (bootstrap mean, 95% percentile interval)")
    ax.set_title(f"Logistic-regression coefficient stability (top {top} by |coef|; grey = CI spans 0)")
    ax.grid(axis="y", visible=False)
    return save(fig, path)


def plot_ci_comparison(ci: pd.DataFrame, path: Path, title: str) -> Path:
    c = ci.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(c) + 1.4))
    y = np.arange(len(c))
    ax.hlines(y + 0.12, c["pct_low"], c["pct_high"], color=BLUE, lw=2.2, label="Percentile")
    ax.hlines(y - 0.12, c["bca_low"], c["bca_high"], color=ORANGE, lw=2.2, label="BCa")
    ax.plot(c["estimate"], y, "o", ms=6, color=TEXT, label="Point estimate")
    ax.set_yticks(y, c.index)
    ax.set_xlabel("Metric value (95% bootstrap interval)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    return save(fig, path)


# -------------------------------------------------------------- error analysis


def plot_roc_pr(curves: dict[str, tuple], prevalence: float, path: Path) -> Path:
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, (name, (y, p)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, color=SERIES[i], lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        axes[1].plot(rec, prec, color=SERIES[i], lw=2, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1)
    axes[1].axhline(prevalence, color=NEUTRAL, ls="--", lw=1)
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate (recall)", title="ROC curve - test set")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve - test set")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
    fig.tight_layout()
    return save(fig, path)


def plot_threshold_sweep(sweep: dict, marks: dict[str, float], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    t = sweep["threshold"]
    axes[0].plot(t, sweep["precision"], color=BLUE, label="Precision")
    axes[0].plot(t, sweep["recall"], color=ORANGE, label="Recall")
    axes[0].plot(t, sweep["f1"], color=AQUA, label="F1")
    axes[0].set(xlabel="Decision threshold on predicted PD", ylabel="Value", title="Precision / recall / F1 vs threshold")
    axes[1].plot(t, sweep["cost_per_loan"], color=BLUE)
    axes[1].set(xlabel="Decision threshold on predicted PD", ylabel="Expected cost per application (USD)",
                title="Expected misclassification cost vs threshold")
    styles = [":", "--", "-."]
    for ax in axes:
        for k, (label, v) in enumerate(marks.items()):
            ax.axvline(v, color=TEXT_2, lw=1.2, ls=styles[k % 3], label=f"threshold: {label}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    return save(fig, path)


def plot_confusion(cm: pd.DataFrame, path: Path, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    v = cm.values.astype(float)
    ax.imshow(v / v.sum(axis=1, keepdims=True), cmap=SEQ, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            share = v[i, j] / v[i].sum()
            ax.text(j, i, f"{int(v[i, j]):,}\n{share:.1%} of row", ha="center", va="center", fontsize=10,
                    color="white" if share > 0.6 else TEXT)
    ax.set_xticks([0, 1], ["Predicted\nnon-default", "Predicted\ndefault"])
    ax.set_yticks([0, 1], ["Actual\nnon-default", "Actual\ndefault"])
    ax.grid(False)
    ax.set_title(title)
    return save(fig, path)


def plot_calibration(tables: dict[str, pd.DataFrame], path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1, label="Perfect calibration")
    for i, (name, t) in enumerate(tables.items()):
        ax.plot(t["mean_predicted_pd"], t["observed_default_rate"], "-o", ms=6, color=SERIES[i], label=name)
    lim = max(max(t["mean_predicted_pd"].max(), t["observed_default_rate"].max()) for t in tables.values()) * 1.05
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted PD (decile bins)", ylabel="Observed default rate",
           title="Calibration - test set")
    ax.legend(fontsize=8, loc="upper left")
    return save(fig, path)


def plot_segment_errors(seg: pd.DataFrame, path: Path, title: str) -> Path:
    s = seg.copy()
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(s) + 1.4))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["fnr (missed defaults)"], height=0.38, color=ORANGE, label="FNR - defaults approved")
    ax.barh(y - 0.2, s["fpr (good declined)"], height=0.38, color=BLUE, label="FPR - good loans declined")
    ax.set_yticks(y, [f"{i}  (n={n:,}, DR {d:.0%})" for i, n, d in zip(s.index, s["n"], s["default_rate"])], fontsize=8)
    ax.set_xlabel("Error rate within segment")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    return save(fig, path)
