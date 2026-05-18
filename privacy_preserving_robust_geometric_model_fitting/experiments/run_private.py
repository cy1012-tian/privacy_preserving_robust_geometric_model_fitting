import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import preference_multistructure_fit
from src.data import generate_multiline_dataset
from src.metrics import clustering_accuracy, line_angle_error_deg, mean_inlier_residual
from src.plots import ensure_dirs, plot_outlier_robustness, plot_privacy_curve, save_csv, save_json
from src.private_method import private_preference_fit


def average(rows, keys):
    return {key + '_mean': sum(r[key] for r in rows) / len(rows) for key in keys}


def run_privacy_curve(results_dir):
    seeds = [11, 22, 33, 44, 55]
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0]
    raw = []
    summary_rows = []
    for epsilon in epsilons:
        eps_rows = []
        for seed in seeds:
            points, labels, gt = generate_multiline_dataset(seed=seed, structures=2, n_per_structure=90, n_outliers=60, noise_std=0.04)
            start = time.time()
            result = private_preference_fit(points, 2, model_type='line', n_models=180, sigma=0.08, epsilon=epsilon, mechanism='DP-P', seed=seed)
            elapsed = time.time() - start
            row = {
                'epsilon': epsilon,
                'seed': seed,
                'cluster_acc': clustering_accuracy(result['labels'], labels),
                'mean_residual': mean_inlier_residual(result['residuals'], labels),
                'angle_error_deg': line_angle_error_deg(result['models'], gt),
                'time_sec': elapsed,
            }
            raw.append(row)
            eps_rows.append(row)
        summary = {'epsilon': epsilon}
        summary.update(average(eps_rows, ['cluster_acc', 'mean_residual', 'angle_error_deg', 'time_sec']))
        summary_rows.append(summary)
    save_csv(raw, results_dir / 'tables' / 'privacy_curve_raw.csv')
    save_csv(summary_rows, results_dir / 'tables' / 'privacy_curve_summary.csv')
    plot_privacy_curve(summary_rows, results_dir / 'figures' / 'privacy_budget_curve.png')
    return raw, summary_rows


def run_outlier_robustness(results_dir):
    seeds = [11, 22, 33, 44, 55]
    ratios = [0.1, 0.3, 0.5]
    summary = []
    for ratio in ratios:
        base_acc = []
        private_acc = []
        n_inlier = 180
        n_outliers = int(n_inlier * ratio / max(1.0 - ratio, 1e-12))
        for seed in seeds:
            points, labels, _ = generate_multiline_dataset(seed=seed, structures=2, n_per_structure=90, n_outliers=n_outliers, noise_std=0.04)
            base = preference_multistructure_fit(points, 2, model_type='line', n_models=180, sigma=0.08, seed=seed)
            priv = private_preference_fit(points, 2, model_type='line', n_models=180, sigma=0.08, epsilon=1.0, mechanism='DP-P', seed=seed)
            base_acc.append(clustering_accuracy(base['labels'], labels))
            private_acc.append(clustering_accuracy(priv['labels'], labels))
        summary.append({
            'outlier_ratio': ratio,
            'baseline_acc': sum(base_acc) / len(base_acc),
            'private_acc': sum(private_acc) / len(private_acc),
        })
    save_csv(summary, results_dir / 'tables' / 'outlier_robustness.csv')
    plot_outlier_robustness(summary, results_dir / 'figures' / 'outlier_robustness.png')
    return summary


def main():
    results_dir = ROOT / 'results'
    ensure_dirs(results_dir)
    raw, curve = run_privacy_curve(results_dir)
    robustness = run_outlier_robustness(results_dir)
    save_json({'privacy_raw': raw, 'privacy_curve': curve, 'robustness': robustness}, results_dir / 'logs' / 'private_experiments.json')
    print({'privacy_curve': curve, 'robustness': robustness})


if __name__ == '__main__':
    main()
