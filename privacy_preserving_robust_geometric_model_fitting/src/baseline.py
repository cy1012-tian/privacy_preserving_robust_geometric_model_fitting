import numpy as np

from .geometry import (
    model_sample_size,
    refit_function,
    residual_function,
    residual_matrix,
    sample_candidate_models,
)
from .preference import build_preference_matrix, euclidean_distance_matrix


def _k_medoids(distance, k, rng, max_iter=60):
    n = distance.shape[0]
    medoids = rng.choice(n, size=k, replace=False)
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        labels = np.argmin(distance[:, medoids], axis=1)
        new_medoids = medoids.copy()
        for cluster in range(k):
            idx = np.where(labels == cluster)[0]
            if len(idx) == 0:
                new_medoids[cluster] = rng.integers(0, n)
                continue
            intra = distance[np.ix_(idx, idx)].sum(axis=1)
            new_medoids[cluster] = idx[np.argmin(intra)]
        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids
    labels = np.argmin(distance[:, medoids], axis=1)
    return labels, medoids


def _refit_models(points, labels, k, model_type):
    models = []
    residual_fn = residual_function(model_type)
    fit_fn = refit_function(model_type)
    min_points = model_sample_size(model_type)
    for cluster in range(k):
        pts = points[labels == cluster]
        if len(pts) < min_points:
            models.append(None)
            continue
        model = fit_fn(pts)
        if model is None:
            models.append(None)
            continue
        residuals = residual_fn(pts, model)
        finite = np.isfinite(residuals)
        if finite.sum() < min_points:
            models.append(model)
            continue
        threshold = np.quantile(residuals[finite], 0.80)
        keep = residuals <= threshold
        if keep.sum() >= min_points:
            model = fit_fn(pts[keep])
        models.append(model)
    return models


def _assign_by_refit(points, models, model_type):
    residual_fn = residual_function(model_type)
    valid = [m for m in models if m is not None]
    if not valid:
        return np.zeros(len(points), dtype=int), np.full(len(points), np.inf)
    res = np.column_stack([residual_fn(points, m) for m in valid])
    return np.argmin(res, axis=1), np.min(res, axis=1)


def preference_multistructure_fit(
    points,
    n_structures,
    model_type='line',
    n_models=160,
    sigma=0.08,
    seed=0,
    preference_matrix=None,
):
    rng = np.random.default_rng(seed)
    if preference_matrix is None:
        candidates = sample_candidate_models(points, model_type, n_models, rng)
        residuals = residual_matrix(points, candidates, model_type)
        preference_matrix = build_preference_matrix(residuals, sigma=sigma)
    distance = euclidean_distance_matrix(preference_matrix)
    labels, medoids = _k_medoids(distance, n_structures, rng)
    models = _refit_models(points, labels, n_structures, model_type)
    labels, residuals = _assign_by_refit(points, models, model_type)
    models = _refit_models(points, labels, n_structures, model_type)
    labels, residuals = _assign_by_refit(points, models, model_type)
    return {
        'labels': labels,
        'models': models,
        'residuals': residuals,
        'preference_matrix': preference_matrix,
        'medoids': medoids,
    }
