import numpy as np


def build_preference_matrix(residuals, sigma=0.08, threshold=None):
    residuals = np.asarray(residuals, dtype=float)
    if threshold is None:
        return np.exp(-residuals / max(sigma, 1e-12))
    return (residuals <= threshold).astype(float)


def add_laplace_noise(values, epsilon, sensitivity=1.0, rng=None, clip=(0.0, 1.0)):
    if epsilon is None or np.isinf(epsilon):
        return np.asarray(values, dtype=float).copy()
    if rng is None:
        rng = np.random.default_rng()
    scale = sensitivity / max(float(epsilon), 1e-12)
    noisy = np.asarray(values, dtype=float) + rng.laplace(0.0, scale, size=np.shape(values))
    if clip is not None:
        noisy = np.clip(noisy, clip[0], clip[1])
    return noisy


def jaccard_distance_matrix(preferences):
    pref = np.asarray(preferences, dtype=float)
    bin_pref = pref > 0.5
    n = bin_pref.shape[0]
    dist = np.zeros((n, n), dtype=float)
    for i in range(n):
        inter = np.logical_and(bin_pref[i], bin_pref).sum(axis=1)
        union = np.logical_or(bin_pref[i], bin_pref).sum(axis=1)
        dist[i] = 1.0 - inter / np.maximum(union, 1)
    return dist


def euclidean_distance_matrix(features):
    features = np.asarray(features, dtype=float)
    diff = features[:, None, :] - features[None, :, :]
    return np.linalg.norm(diff, axis=2)
