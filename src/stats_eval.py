"""Diagnostic test evaluation metrics with Wilson 95% CIs, bootstrap ROC-AUC,
Cohen's Kappa, and prevalence-adjusted PPV/NPV table.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, cohen_kappa_score


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Calculate proportion and Wilson 95% confidence interval."""
    if total == 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    denom = 1 + (z ** 2) / total
    center = (p + (z ** 2) / (2 * total)) / denom
    margin = (z * np.sqrt((p * (1 - p) + (z ** 2) / (4 * total)) / total)) / denom
    return (p, max(0.0, center - margin), min(1.0, center + margin))


def bootstrap_roc_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    """Compute ROC-AUC and 95% bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    base_auc = roc_auc_score(y_true, y_score)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_score[idx]))
    return (base_auc, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


def diagnostic_report(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    """Return full diagnostic test evaluation dictionary."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens, sens_l, sens_u = wilson_ci(tp, tp + fn)
    spec, spec_l, spec_u = wilson_ci(tn, tn + fp)
    ppv, ppv_l, ppv_u = wilson_ci(tp, tp + fp)
    npv, npv_l, npv_u = wilson_ci(tn, tn + fn)
    auc, auc_l, auc_u = bootstrap_roc_auc_ci(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    kappa = cohen_kappa_score(y_true, y_pred)

    # McNemar / Chi-square hypothesis test of association
    chi2, p_val, _, _ = stats.chi2_contingency([[tp, fp], [fn, tn]])

    return {
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "Sensitivity": (sens, sens_l, sens_u),
        "Specificity": (spec, spec_l, spec_u),
        "PPV": (ppv, ppv_l, ppv_u),
        "NPV": (npv, npv_l, npv_u),
        "ROC_AUC": (auc, auc_l, auc_u),
        "PR_AUC": float(pr_auc),
        "Cohen_Kappa": float(kappa),
        "Chi2": float(chi2),
        "p_value": float(p_val),
    }


def prevalence_table(sensitivity: float, specificity: float, prevalences=(0.01, 0.05, 0.10, 0.25, 0.50)) -> pd.DataFrame:
    """Calculate Bayes-adjusted PPV and NPV across different fraud prevalences."""
    rows = []
    for prev in prevalences:
        ppv = (sensitivity * prev) / ((sensitivity * prev) + ((1 - specificity) * (1 - prev)) + 1e-12)
        npv = (specificity * (1 - prev)) / ((specificity * (1 - prev)) + ((1 - sensitivity) * prev) + 1e-12)
        rows.append({
            "Prevalence": f"{int(prev * 100)}%",
            "PPV (Precision)": round(ppv, 4),
            "NPV": round(npv, 4),
        })
    return pd.DataFrame(rows)
