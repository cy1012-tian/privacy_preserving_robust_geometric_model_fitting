import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import preference_multistructure_fit
from src.data import generate_multiline_dataset
from src.metrics import clustering_accuracy, mean_inlier_residual
from src.plots import ensure_dirs, save_csv, save_json
from src.private_method import private_preference_fit


def main():
    results_dir = ROOT / 'results'
    ensure_dirs(results_dir)
    mechanisms = ['DP-P', 'DP-S', 'DP-M']
    seeds = [11, 22, 33, 44, 55]
    rows = []
    for mechanism in mechanisms:
        accs = []
        residuals = []
        for seed in seeds:
            points, labels, _ = generate_multiline_dataset(seed=seed, structures=2, n_per_structure=90, n_outliers=60, noise_std=0.04)
            result = private_preference_fit(points, 2, model_type='line', n_models=180, sigma=0.08, epsilon=1.0, mechanism=mechanism, seed=seed)
            accs.append(clustering_accuracy(result['labels'], labels))
            residuals.append(mean_inlier_residual(result['residuals'], labels))
        rows.append({
            'mechanism': mechanism,
            'cluster_acc_mean': sum(accs) / len(accs),
            'mean_residual_mean': sum(residuals) / len(residuals),
        })
    save_csv(rows, results_dir / 'tables' / 'ablation_mechanism.csv')
    save_json({'mechanisms': rows}, results_dir / 'logs' / 'ablation_mechanism.json')
    print(rows)


if __name__ == '__main__':
    main()
