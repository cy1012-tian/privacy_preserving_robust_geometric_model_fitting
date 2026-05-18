import numpy as np
from scipy.io import loadmat


def generate_multiline_dataset(
    n_per_structure=80,
    n_outliers=60,
    noise_std=0.04,
    structures=2,
    seed=0,
):
    rng = np.random.default_rng(seed)
    params = [
        (0.55, -0.65),
        (-0.75, 0.85),
        (0.08, 0.10),
    ][:structures]

    points = []
    labels = []
    for label, (slope, intercept) in enumerate(params):
        x = rng.uniform(-2.5, 2.5, size=n_per_structure)
        y = slope * x + intercept
        pts = np.column_stack([x, y])
        pts += rng.normal(0.0, noise_std, size=pts.shape)
        points.append(pts)
        labels.extend([label] * n_per_structure)

    outliers = rng.uniform(-3.0, 3.0, size=(n_outliers, 2))
    points.append(outliers)
    labels.extend([-1] * n_outliers)

    points = np.vstack(points)
    labels = np.asarray(labels, dtype=int)
    order = rng.permutation(len(points))
    return points[order], labels[order], params


def generate_multiplane_dataset(
    n_per_structure=100,
    n_outliers=80,
    noise_std=0.04,
    structures=2,
    seed=0,
):
    rng = np.random.default_rng(seed)
    planes = [
        np.array([0.40, -0.35, -1.0, 1.20], dtype=float),
        np.array([-0.30, 0.50, -1.0, -0.80], dtype=float),
    ][:structures]

    points = []
    labels = []
    for label, plane in enumerate(planes):
        a, b, c, d = plane
        x = rng.uniform(-2.2, 2.2, size=n_per_structure)
        y = rng.uniform(-2.2, 2.2, size=n_per_structure)
        z = (-a * x - b * y - d) / c
        pts = np.column_stack([x, y, z])
        pts += rng.normal(0.0, noise_std, size=pts.shape)
        points.append(pts)
        labels.extend([label] * n_per_structure)

    outliers = rng.uniform(-3.5, 3.5, size=(n_outliers, 3))
    points.append(outliers)
    labels.extend([-1] * n_outliers)

    points = np.vstack(points)
    labels = np.asarray(labels, dtype=int)
    order = rng.permutation(len(points))
    return points[order], labels[order], planes


def load_adelaidermf_homography(mat_path):
    mat = loadmat(mat_path)
    data = np.asarray(mat['data'], dtype=float)
    if data.shape[0] == 6:
        data = data.T
    matches = np.column_stack([data[:, 0], data[:, 1], data[:, 3], data[:, 4]])
    raw_labels = np.asarray(mat['label']).reshape(-1).astype(int)
    labels = np.full(len(raw_labels), -1, dtype=int)
    structure_ids = sorted(label for label in set(raw_labels.tolist()) if label > 0)
    for new_label, old_label in enumerate(structure_ids):
        labels[raw_labels == old_label] = new_label
    return matches, labels, structure_ids
