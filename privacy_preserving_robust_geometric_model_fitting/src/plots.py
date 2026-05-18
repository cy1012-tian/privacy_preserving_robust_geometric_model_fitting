import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def ensure_dirs(base):
    base = Path(base)
    (base / 'logs').mkdir(parents=True, exist_ok=True)
    (base / 'figures').mkdir(parents=True, exist_ok=True)
    (base / 'tables').mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_privacy_curve(rows, out_path):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    eps = [r['epsilon'] for r in rows]
    acc = [r['cluster_acc_mean'] for r in rows]
    residual = [r['mean_residual_mean'] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.0, 4.5))
    line1, = ax1.plot(eps, acc, marker='o', linewidth=2, label='结构识别准确率')
    ax1.set_xlabel('隐私预算 ε')
    ax1.set_ylabel('结构识别准确率')
    ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3, linestyle='--')

    ax2 = ax1.twinx()
    line2, = ax2.plot(eps, residual, marker='s', linewidth=2, color='#d62728', label='平均残差')
    ax2.set_ylabel('平均残差')

    fig.legend([line1, line2], ['结构识别准确率', '平均残差'], loc='upper center', ncol=2, frameon=False)
    ax1.set_title('隐私预算对多结构拟合结果的影响', pad=24)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_outlier_robustness(rows, out_path):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    ratios = [r['outlier_ratio'] for r in rows]
    base = [r['baseline_acc'] for r in rows]
    private = [r['private_acc'] for r in rows]
    x = np.arange(len(ratios))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.bar(x - width / 2, base, width, label='基础算法')
    ax.bar(x + width / 2, private, width, label='隐私算法 ε=1.0')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{int(r * 100)}%' for r in ratios])
    ax.set_xlabel('离群点比例')
    ax.set_ylabel('结构识别准确率')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
