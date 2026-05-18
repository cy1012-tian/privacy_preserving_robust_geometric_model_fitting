import itertools
import numpy as np

from .geometry import normalize_plane


def clustering_accuracy(pred, truth):
    pred = np.asarray(pred, dtype=int)
    truth = np.asarray(truth, dtype=int)
    mask = truth >= 0
    pred = pred[mask]
    truth = truth[mask]
    if len(truth) == 0:
        return 0.0
    pred_ids = sorted(set(pred.tolist()))
    truth_ids = sorted(set(truth.tolist()))
    k = max(len(pred_ids), len(truth_ids))
    best = 0
    for perm in itertools.permutations(range(k)):
        mapping = {pred_ids[i]: perm[i] for i in range(len(pred_ids))}
        mapped = np.array([mapping[p] for p in pred])
        score = sum(mapped == truth)
        best = max(best, score)
    return float(best / len(truth))


def mean_inlier_residual(residuals, truth):
    residuals = np.asarray(residuals, dtype=float)
    truth = np.asarray(truth, dtype=int)
    mask = truth >= 0
    if mask.sum() == 0:
        return float('inf')
    return float(np.mean(residuals[mask]))


def line_angle(line):
    line = np.asarray(line, dtype=float)
    normal = line[:2] / max(np.linalg.norm(line[:2]), 1e-12)
    direction = np.array([-normal[1], normal[0]])
    return np.arctan2(direction[1], direction[0])


def line_angle_error_deg(est_lines, gt_params):
    errors = []
    gt_angles = [np.arctan(slope) for slope, _ in gt_params]
    for est in est_lines:
        if est is None:
            continue
        ea = line_angle(est)
        best = min(_undirected_angle_error(ea, ga) for ga in gt_angles)
        errors.append(np.degrees(best))
    return float(np.mean(errors)) if errors else float('inf')


def _undirected_angle_error(a, b):
    diff = abs(np.arctan2(np.sin(a - b), np.cos(a - b)))
    return min(diff, np.pi - diff)


def plane_angle_error_deg(est_planes, gt_planes):
    errors = []
    gt_normals = [normalize_plane(p)[:3] for p in gt_planes]
    for est in est_planes:
        if est is None:
            continue
        en = normalize_plane(est)[:3]
        best = min(np.degrees(np.arccos(np.clip(abs(np.dot(en, gn)), -1.0, 1.0))) for gn in gt_normals)
        errors.append(best)
    return float(np.mean(errors)) if errors else float('inf')
