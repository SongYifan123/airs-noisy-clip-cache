"""Cache methods; clean support labels are deliberately absent from this API."""
from __future__ import annotations

import numpy as np
from scipy.special import expit


def reliability(features, observed_labels, text, temperature=0.05):
    similarity = features @ text.T
    assigned = similarity[np.arange(len(observed_labels)), observed_labels].copy()
    similarity[np.arange(len(observed_labels)), observed_labels] = -np.inf
    margin = assigned - similarity.max(axis=1)
    return expit(margin / temperature).astype(np.float32)


def cache_weights(method, features, labels, text, temperature=0.05, seed=0):
    if method in {"tip_adapter", "zero_shot"}:
        return np.ones(len(labels), dtype=np.float32)
    weights = reliability(features, labels, text, temperature)
    if method == "confidence":
        return weights
    if method == "global_normalized":
        return weights / max(float(weights.mean()), np.finfo(np.float32).tiny)
    if method not in {"class_normalized", "shuffled_class_normalized"}:
        raise ValueError(f"Unknown method: {method}")
    for label in np.unique(labels):
        mask = labels == label
        weights[mask] /= max(float(weights[mask].mean()), np.finfo(np.float32).tiny)
    if method == "shuffled_class_normalized":
        rng = np.random.default_rng(seed)
        for label in np.unique(labels):
            idx = np.flatnonzero(labels == label)
            weights[idx] = rng.permutation(weights[idx])
    return weights


def corrupt_labels(clean_labels, rate, kind, seed, text):
    """Synthetic generator only. The downstream methods never receive clean labels.

    Exactly round(rate*n) entries are changed. Semantic flips target the most
    similar *other* class text vector, so corruption is not selected using queries.
    Support sampling is class-balanced before corruption, not afterwards.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(clean_labels, dtype=np.int64).copy()
    idx = rng.permutation(len(labels))[:round(rate * len(labels))]
    classes = len(text)
    if kind == "symmetric":
        labels[idx] = (labels[idx] + rng.integers(1, classes, len(idx))) % classes
    elif kind == "semantic":
        sim = text @ text.T
        np.fill_diagonal(sim, -np.inf)
        labels[idx] = sim.argmax(axis=1)[labels[idx]]
    else:
        raise ValueError(kind)
    return labels


def mass_diagnostics(features, observed_labels, clean_labels, text, temperature=0.05):
    """Post-hoc generator-truth diagnostics; never used in weights or selection."""
    r = reliability(features, observed_labels, text, temperature).astype(np.float64)
    error = observed_labels != clean_labels
    p, means, fractions = [], [], []
    for c in np.unique(observed_labels):
        mask = observed_labels == c
        p.append(float(mask.mean()))
        means.append(float(r[mask].mean()))
        fractions.append(float(r[mask & error].sum() / r[mask].sum()))
    p, means, fractions = np.asarray(p), np.asarray(means), np.asarray(fractions)
    mean_r = np.sum(p * means)
    mean_q = np.sum(p * fractions)
    covariance = np.sum(p * (means - mean_r) * (fractions - mean_q))
    global_error = float(r[error].sum() / r.sum())
    class_error = float(mean_q)
    identity_gap = float(-covariance / mean_r)
    np.testing.assert_allclose(class_error - global_error, identity_gap, atol=1e-12)
    return {"global_weighted_error_mass": global_error, "class_weighted_error_mass": class_error,
            "class_minus_global_error_mass": class_error - global_error,
            "class_reliability_error_covariance": float(covariance),
            "error_mass_identity_rhs": identity_gap}


def choose_hyperparameters(zero_logits, affinity, labels, weights, val_labels,
                           alphas, betas, classes):
    values = np.eye(classes, dtype=np.float32)[labels] * weights[:, None]
    best = None
    for beta in sorted(betas):
        cache_logits = np.exp(-beta * (1 - affinity)) @ values
        for alpha in sorted(alphas):
            logits = zero_logits + alpha * cache_logits
            correct = int(np.sum(logits.argmax(axis=1) == val_labels))
            if best is None or (correct, -alpha, -beta) > (best[0], -best[1], -best[2]):
                best = (correct, float(alpha), float(beta))
    return {"val_accuracy": best[0] / len(val_labels), "alpha": best[1], "beta": best[2]}


def predict(zero_logits, affinity, labels, weights, alpha, beta, classes):
    values = np.eye(classes, dtype=np.float32)[labels] * weights[:, None]
    return zero_logits + alpha * (np.exp(-beta * (1 - affinity)) @ values)
