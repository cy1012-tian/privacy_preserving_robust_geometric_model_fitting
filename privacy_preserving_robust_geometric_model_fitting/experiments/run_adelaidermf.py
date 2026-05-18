import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import preference_multistructure_fit
from src.data import load_adelaidermf_homography
from src.metrics import clustering_accuracy, mean_inlier_residual
from src.plots import ensure_dirs, save_csv, save_json
from src.private_method import private_preference_fit

DATASETS = [
    'barrsmith',
    'elderhalla',
    'hartley',
    'ladysymon',
    'library',
    'napiera',
    'nese',
    'oldclassicswing',
    'sene',
]


def run_dataset(name, data_root):
    points, labels, structures = load_adelaidermf_homography(data_root / f'{name}.mat')
    k = len(structures)
    rows = []
    for method in ['Base-H', 'DP-P-H']:
        start = time.time()
        if method == 'Base-H':
            result = preference_multistructure_fit(
                points,
                k,
                model_type='homography',
                n_models=200,
                sigma=5.0,
                seed=11,
            )
        else:
            result = private_preference_fit(
                points,
                k,
                model_type='homography',
                n_models=200,
                sigma=5.0,
                epsilon=1.0,
                mechanism='DP-P',
                seed=11,
            )
        rows.append({
            'dataset': name,
            'method': method,
            'n_matches': len(points),
            'n_structures': k,
            'cluster_acc': clustering_accuracy(result['labels'], labels),
            'mean_residual': mean_inlier_residual(result['residuals'], labels),
            'time_sec': time.time() - start,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description='Run AdelaideRMF homography experiments.')
    parser.add_argument('--data-root', default=os.environ.get('ADELAIDERMF_H_DIR'), help='Path to AdelaideRMF/H .mat files.')
    args = parser.parse_args()
    if not args.data_root:
        raise SystemExit('Please pass --data-root or set ADELAIDERMF_H_DIR to the AdelaideRMF/H directory.')
    data_root = Path(args.data_root)

    results_dir = ROOT / 'results'
    ensure_dirs(results_dir)
    rows = []
    for name in DATASETS:
        rows.extend(run_dataset(name, data_root))

    summary = []
    for method in ['Base-H', 'DP-P-H']:
        selected = [row for row in rows if row['method'] == method]
        summary.append({
            'method': method,
            'dataset_count': len(selected),
            'cluster_acc_mean': sum(row['cluster_acc'] for row in selected) / len(selected),
            'mean_residual_mean': sum(row['mean_residual'] for row in selected) / len(selected),
            'time_sec_mean': sum(row['time_sec'] for row in selected) / len(selected),
        })

    save_csv(rows, results_dir / 'tables' / 'adelaidermf_homography_raw.csv')
    save_csv(summary, results_dir / 'tables' / 'adelaidermf_homography_summary.csv')
    save_json({'runs': rows, 'summary': summary}, results_dir / 'logs' / 'adelaidermf_homography.json')
    print({'summary': summary})


if __name__ == '__main__':
    main()
