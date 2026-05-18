import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import preference_multistructure_fit
from src.data import generate_multiline_dataset
from src.metrics import clustering_accuracy, line_angle_error_deg, mean_inlier_residual
from src.plots import ensure_dirs, save_csv, save_json


def main():
    results_dir = ROOT / 'results'
    ensure_dirs(results_dir)
    seeds = [11, 22, 33, 44, 55]
    rows = []
    for seed in seeds:
        points, labels, gt = generate_multiline_dataset(seed=seed, structures=2, n_per_structure=90, n_outliers=60, noise_std=0.04)
        start = time.time()
        result = preference_multistructure_fit(points, 2, model_type='line', n_models=180, sigma=0.08, seed=seed)
        elapsed = time.time() - start
        rows.append({
            'seed': seed,
            'cluster_acc': clustering_accuracy(result['labels'], labels),
            'mean_residual': mean_inlier_residual(result['residuals'], labels),
            'angle_error_deg': line_angle_error_deg(result['models'], gt),
            'time_sec': elapsed,
        })
    summary = {
        key + '_mean': sum(r[key] for r in rows) / len(rows)
        for key in ['cluster_acc', 'mean_residual', 'angle_error_deg', 'time_sec']
    }
    save_csv(rows, results_dir / 'tables' / 'baseline_multiline.csv')
    save_json({'runs': rows, 'summary': summary}, results_dir / 'logs' / 'baseline_multiline.json')
    print(summary)


if __name__ == '__main__':
    main()
