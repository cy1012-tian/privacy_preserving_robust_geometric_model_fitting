import numpy as np


def fit_line_from_two(points):
    p1, p2 = np.asarray(points, dtype=float)
    direction = p2 - p1
    norm = np.linalg.norm(direction)
    if norm < 1e-10:
        return None
    a, b = direction[1], -direction[0]
    c = -(a * p1[0] + b * p1[1])
    line = np.array([a, b, c], dtype=float)
    return normalize_line(line)


def fit_line_least_squares(points):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return None
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    a, b = direction[1], -direction[0]
    c = -(a * centroid[0] + b * centroid[1])
    return normalize_line(np.array([a, b, c], dtype=float))


def normalize_line(line):
    line = np.asarray(line, dtype=float)
    norm = np.linalg.norm(line[:2])
    if norm < 1e-12:
        return line
    return line / norm


def point_line_distance(points, line):
    line = normalize_line(line)
    return np.abs(points @ line[:2] + line[2])


def fit_plane_from_three(points):
    p1, p2, p3 = np.asarray(points, dtype=float)
    normal = np.cross(p2 - p1, p3 - p1)
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        return None
    normal = normal / norm
    d = -np.dot(normal, p1)
    return np.array([normal[0], normal[1], normal[2], d], dtype=float)


def fit_plane_least_squares(points):
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        return None
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    normal = vh[-1]
    norm = np.linalg.norm(normal)
    if norm < 1e-10:
        return None
    normal = normal / norm
    d = -np.dot(normal, centroid)
    return np.array([normal[0], normal[1], normal[2], d], dtype=float)


def normalize_plane(plane):
    plane = np.asarray(plane, dtype=float)
    norm = np.linalg.norm(plane[:3])
    if norm < 1e-12:
        return plane
    return plane / norm


def point_plane_distance(points, plane):
    plane = normalize_plane(plane)
    return np.abs(points @ plane[:3] + plane[3])


def _normalize_points_2d(points):
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_dist = np.mean(np.linalg.norm(centered, axis=1))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    transform = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ])
    homogeneous = np.column_stack([points, np.ones(len(points))])
    normalized = (transform @ homogeneous.T).T[:, :2]
    return normalized, transform


def fit_homography_from_four(matches):
    return fit_homography_least_squares(matches)


def fit_homography_least_squares(matches):
    matches = np.asarray(matches, dtype=float)
    if len(matches) < 4:
        return None
    src = matches[:, :2]
    dst = matches[:, 2:4]
    src_norm, t_src = _normalize_points_2d(src)
    dst_norm, t_dst = _normalize_points_2d(dst)
    rows = []
    for (x, y), (u, v) in zip(src_norm, dst_norm):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    a = np.asarray(rows, dtype=float)
    try:
        _, _, vh = np.linalg.svd(a)
    except np.linalg.LinAlgError:
        return None
    h_norm = vh[-1].reshape(3, 3)
    try:
        h = np.linalg.inv(t_dst) @ h_norm @ t_src
    except np.linalg.LinAlgError:
        return None
    if abs(h[2, 2]) > 1e-12:
        h = h / h[2, 2]
    norm = np.linalg.norm(h)
    if norm < 1e-12 or not np.all(np.isfinite(h)):
        return None
    return h


def homography_transfer_error(matches, homography):
    matches = np.asarray(matches, dtype=float)
    h = np.asarray(homography, dtype=float)
    src = np.column_stack([matches[:, :2], np.ones(len(matches))])
    dst = matches[:, 2:4]
    projected = (h @ src.T).T
    denom = projected[:, 2]
    valid = np.abs(denom) > 1e-12
    errors = np.full(len(matches), np.inf)
    projected_xy = np.zeros((len(matches), 2), dtype=float)
    projected_xy[valid] = projected[valid, :2] / denom[valid, None]
    errors[valid] = np.linalg.norm(projected_xy[valid] - dst[valid], axis=1)
    return errors


def model_sample_size(model_type):
    if model_type == 'line':
        return 2
    if model_type == 'plane':
        return 3
    if model_type == 'homography':
        return 4
    raise ValueError(f'Unknown model type: {model_type}')


def minimal_fit_function(model_type):
    if model_type == 'line':
        return fit_line_from_two
    if model_type == 'plane':
        return fit_plane_from_three
    if model_type == 'homography':
        return fit_homography_from_four
    raise ValueError(f'Unknown model type: {model_type}')


def refit_function(model_type):
    if model_type == 'line':
        return fit_line_least_squares
    if model_type == 'plane':
        return fit_plane_least_squares
    if model_type == 'homography':
        return fit_homography_least_squares
    raise ValueError(f'Unknown model type: {model_type}')


def residual_function(model_type):
    if model_type == 'line':
        return point_line_distance
    if model_type == 'plane':
        return point_plane_distance
    if model_type == 'homography':
        return homography_transfer_error
    raise ValueError(f'Unknown model type: {model_type}')


def sample_candidate_models(points, model_type, n_models, rng):
    points = np.asarray(points, dtype=float)
    models = []
    sample_size = model_sample_size(model_type)
    fit_fn = minimal_fit_function(model_type)
    max_trials = n_models * 40
    trials = 0
    while len(models) < n_models and trials < max_trials:
        trials += 1
        idx = rng.choice(len(points), size=sample_size, replace=False)
        model = fit_fn(points[idx])
        if model is not None and np.all(np.isfinite(model)):
            models.append(model)
    return models


def residual_matrix(points, models, model_type):
    dist_fn = residual_function(model_type)
    return np.column_stack([dist_fn(points, model) for model in models])
