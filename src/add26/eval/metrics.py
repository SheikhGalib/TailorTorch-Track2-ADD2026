"""EER as defined by ADD 2026 Track 1: high score = genuine (target=1), low = impersonation (target=0)."""
import numpy as np
from sklearn.metrics import roc_curve


def compute_eer(targets, scores):
    """Return (eer_percent, threshold). targets: 1 genuine / 0 impersonation."""
    targets, scores = np.asarray(targets), np.asarray(scores, dtype=np.float64)
    fpr, tpr, thr = roc_curve(targets, scores, pos_label=1)  # fpr = fake accepted, 1-tpr = genuine rejected
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100.0 * (fpr[i] + fnr[i]) / 2, float(thr[i])


def shortcut_report(df, score_col="score"):
    """Correlation of scores with duration / loudness - flags shortcut learning."""
    out = {}
    for col in ("duration", "rms_db"):
        if col in df:
            out[f"spearman_{col}"] = float(df[score_col].corr(df[col], method="spearman"))
    return out
