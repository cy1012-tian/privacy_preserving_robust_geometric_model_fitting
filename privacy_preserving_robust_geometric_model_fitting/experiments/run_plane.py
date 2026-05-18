import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import preference_multistructure_fit
from src.data import generate_multiplane_dataset
from src.metrics import clustering_accuracy, mean_inlier_residual, plane_angle_error_deg
from src.plots import ensure_dirs, plot_privacy_curve, save_csv, save_json
from src.private_method import private_preference_fit


def average(rows, keys):
    return {key + '_mean': sum(row[key] for row in rows) / len(rows) for key in keys}


def run_plane_baseline(results_dir):
    seeds = [11, 22, 33, 44, 55]
    rows = []
    for seed in seeds:
        points, labels, gt = generate_multiplane_dataset(
            seed=seed,
            structures=2,
            n_per_structure=100,
            n_outliers=80,
            noise_std=0.04,
        )
        start = time.time()
        result = preference_multistructure_fit(
            points,
            2,
            model_type='plane',
            n_models=220,
            sigma=0.08,
            seed=seed,
        )
        elapsed = time.time() - start
        rows.append({
            'seed': seed,
            'cluster_acc': clustering_accuracy(result['labels'], labels),
            'mean_residual': mean_inlier_residual(result['residuals'], labels),
            'angle_error_deg': plane_angle_error_deg(result['models'], gt),
            'time_sec': elapsed,
        })
    summary = average(rows, ['cluster_acc', 'mean_residual', 'angle_error_deg', 'time_sec'])
    save_csv(rows, results_dir / 'tables' / 'baseline_multiplane.csv')
    save_json({'runs': rows, 'summary': summary}, results_dir / 'logs' / 'baseline_multiplane.json')
    return rows, summary


def run_plane_privacy_curve(results_dir):
    seeds = [11, 22, 33, 44, 55]
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
    raw = []
    summary_rows = []
    for epsilon in epsilons:
        eps_rows = []
        for seed in seeds:
            points, labels, gt = generate_multiplane_dataset(
                seed=seed,
                structures=2,
                n_per_structure=100,
                n_outliers=80,
                noise_std=0.04,
            )
            start = time.time()
            result = private_preference_fit(
                points,
                2,
                model_type='plane',
                n_models=220,
                sigma=0.08,
                epsilon=epsilon,
                mechanism='DP-P',
                seed=seed,
            )
            elapsed = time.time() - start
            row = {
                'epsilon': epsilon,
                'seed': seed,
                'cluster_acc': clustering_accuracy(result['labels'], labels),
                'mean_residual': mean_inlier_residual(result['residuals'], labels),
                'angle_error_deg': plane_angle_error_deg(result['models'], gt),
                'time_sec': elapsed,
            }
            raw.append(row)
            eps_rows.append(row)
        summary = {'epsilon': epsilon}
        summary.update(average(eps_rows, ['cluster_acc', 'mean_residual', 'angle_error_deg', 'time_sec']))
        summary_rows.append(summary)
    save_csv(raw, results_dir / 'tables' / 'plane_privacy_curve_raw.csv')
    save_csv(summary_rows, results_dir / 'tables' / 'plane_privacy_curve_summary.csv')
    plot_privacy_curve(summary_rows, results_dir / 'figures' / 'plane_privacy_budget_curve.png')
    return raw, summary_rows


def main():
    results_dir = ROOT / 'results'
    ensure_dirs(results_dir)
    baseline_rows, baseline_summary = run_plane_baseline(results_dir)
    privacy_raw, privacy_curve = run_plane_privacy_curve(results_dir)
    output = {
        'baseline': baseline_summary,
        'privacy_curve': privacy_curve,
    }
    save_json(output, results_dir / 'logs' / 'plane_experiments.json')
    print(output)


if __name__ == '__main__':
    main()
