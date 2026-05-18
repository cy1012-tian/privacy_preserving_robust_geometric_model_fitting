# Privacy-Preserving Robust Geometric Model Fitting Design and Implementation

This repository contains the experimental code for the undergraduate thesis **面向隐私保护的鲁棒几何模型拟合方法设计与实现**.

## Contents

- `src/`: core implementation, including data generation/loading, geometry fitting, preference matrix construction, perturbation mechanisms, metrics, and plotting helpers.
- `experiments/`: scripts for baseline experiments, perturbation experiments, ablation study, plane experiments, and AdelaideRMF homography experiments.
- `config.yaml`: experiment parameter configuration.
- `requirements.txt`: Python dependencies.

## Notes

Generated figures, tables, logs, thesis drafts, and cache files are intentionally excluded from this code-only upload.

## Run examples

```bash
pip install -r requirements.txt
python experiments/run_baseline.py
python experiments/run_private.py
python experiments/run_ablation.py
python experiments/run_plane.py
python experiments/run_adelaidermf.py --data-root /path/to/AdelaideRMF/H
```

For the AdelaideRMF experiment, either pass `--data-root` or set the `ADELAIDERMF_H_DIR` environment variable to the directory containing the `.mat` files.
