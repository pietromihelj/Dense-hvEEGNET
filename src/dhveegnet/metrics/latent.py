"""Latent-space diagnostics: used dimensions, mixture modes, probes, correlations, stability."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score, balanced_accuracy_score,
                             normalized_mutual_info_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACTIVE_THRESHOLD = 0.01


def active_units(mu: np.ndarray, kl_per_dim: np.ndarray) -> dict:
    """mu: (N, D) posterior means; kl_per_dim: (D,) mean KL.

    A dimension is active if its posterior mean varies across inputs (Burda et al.).
    """
    variance = mu.var(axis=0)
    return {"dimensions": int(mu.shape[1]), "active_units": int((variance > ACTIVE_THRESHOLD).sum()),
            "kl_units": int((kl_per_dim > ACTIVE_THRESHOLD).sum()), "kl_total": float(kl_per_dim.sum()),
            "posterior_collapse": bool((variance > ACTIVE_THRESHOLD).sum() == 0)}


def mixture_report(resp: np.ndarray, labels: dict) -> dict:
    """resp: (N, K) responsibilities; labels: {name: array of known labels}."""
    assigned = resp.argmax(1)
    occupancy = np.bincount(assigned, minlength=resp.shape[1]) / len(assigned)
    out = {"components": int(resp.shape[1]), "occupancy": occupancy.tolist(),
           "occupied_components": int((occupancy > 0.01).sum()),
           "assignment_entropy": float(-(resp * np.log(resp + 1e-12)).sum(1).mean()), "labels": {}}
    for name, values in labels.items():
        values = np.asarray(values).astype(str)
        if len(set(values)) < 2:
            continue
        purity = sum(np.unique(values[assigned == k], return_counts=True)[1].max()
                     for k in np.unique(assigned)) / len(values)
        majority = np.unique(values, return_counts=True)[1].max() / len(values)
        out["labels"][name] = {"purity": float(purity), "majority_baseline": float(majority),
                               "nmi": float(normalized_mutual_info_score(values, assigned))}
    return out


def linear_probe(train_x, train_y, test_x, test_y, specificity: float = 0.95) -> dict | None:
    """Logistic regression on latents, as a diagnostic only. None if not possible."""
    train_y, test_y = np.asarray(train_y).astype(str), np.asarray(test_y).astype(str)
    classes = np.unique(train_y)
    if len(classes) < 2 or not set(test_y) <= set(classes):
        return None
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    model.fit(train_x, train_y)
    out = {"balanced_accuracy": float(balanced_accuracy_score(test_y, model.predict(test_x))),
           "classes": classes.tolist()}
    if len(classes) == 2 and len(set(test_y)) == 2:
        score = model.predict_proba(test_x)[:, 1]
        positive = (test_y == classes[1]).astype(int)
        fpr, tpr, _ = roc_curve(positive, score)
        out.update(auroc=float(roc_auc_score(positive, score)),
                   auprc=float(average_precision_score(positive, score)),
                   sensitivity_at_specificity=float(tpr[fpr <= 1 - specificity + 1e-12].max()),
                   specificity=specificity, positive_class=str(classes[1]))
    return out


def correlations(z: np.ndarray, variables: dict, top: int = 5) -> dict:
    """Largest absolute Pearson correlations between latent dimensions and known variables."""
    zc = z - z.mean(0)
    zn = zc / (np.sqrt((zc ** 2).sum(0)) + 1e-12)
    out = {}
    for name, values in variables.items():
        v = np.asarray(values, float)
        ok = np.isfinite(v)
        if ok.sum() < 3 or np.nanstd(v) == 0:
            continue
        vc = v[ok] - v[ok].mean()
        zz = zn[ok] - zn[ok].mean(0)
        r = zz.T @ vc / (np.sqrt((zz ** 2).sum(0) * (vc ** 2).sum()) + 1e-12)
        order = np.argsort(-np.abs(r))[:top]
        out[name] = [{"dimension": int(i), "r": float(r[i])} for i in order]
    return out


def mode_stability(assign_a, assign_b) -> float:
    """Adjusted Rand index between two assignments of the same segments."""
    return float(adjusted_rand_score(assign_a, assign_b))
