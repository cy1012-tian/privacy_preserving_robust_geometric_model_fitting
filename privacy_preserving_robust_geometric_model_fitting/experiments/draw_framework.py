import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'figures' / 'method_framework.png'

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.2)
ax.axis('off')

nodes = [
    (0.35, 3.0, 1.45, 0.8, '观测数据\n含多结构与离群点'),
    (2.1, 3.0, 1.45, 0.8, '候选模型\n随机采样生成'),
    (3.85, 3.0, 1.45, 0.8, '残差矩阵\n点-模型响应'),
    (5.6, 3.0, 1.45, 0.8, '偏好矩阵\n结构关系表达'),
    (7.35, 3.0, 1.45, 0.8, '结构分组\n偏好向量聚类'),
    (9.1, 3.0, 1.45, 0.8, '模型重拟合\n输出结构参数'),
]

for x, y, w, h, text in nodes:
    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.08',
                         linewidth=1.5, edgecolor='#2f5597', facecolor='#d9eaf7')
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=11)

for i in range(len(nodes) - 1):
    x1, y1, w1, h1, _ = nodes[i]
    x2, y2, w2, h2, _ = nodes[i + 1]
    arrow = FancyArrowPatch((x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2),
                            arrowstyle='->', mutation_scale=14, linewidth=1.4, color='#333333')
    ax.add_patch(arrow)

privacy_nodes = [
    (4.45, 1.55, 1.7, 0.62, 'DP-S\n残差/评分加噪'),
    (5.95, 0.55, 1.7, 0.62, 'DP-P\n偏好矩阵加噪'),
    (7.55, 1.55, 1.7, 0.62, 'DP-M\n预算分配'),
]
for x, y, w, h, text in privacy_nodes:
    box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.08',
                         linewidth=1.3, edgecolor='#c55a11', facecolor='#fce4d6')
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=10.5)

for start, end in [((5.3, 2.17), (4.55, 3.0)), ((6.8, 1.17), (6.35, 3.0)), ((8.4, 2.17), (8.05, 3.0))]:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='->', mutation_scale=12, linewidth=1.2,
                                 linestyle='--', color='#c55a11'))

ax.text(5.5, 4.55, '隐私保护多结构几何模型拟合总体框架', ha='center', va='center', fontsize=15, weight='bold')
ax.text(5.5, 0.1, '主流程体现采样、拟合、偏好关系表达与结构恢复；隐私机制作用于残差评分、偏好矩阵和预算分配环节。',
        ha='center', va='bottom', fontsize=10.5, color='#555555')

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches='tight')
plt.close(fig)
print(OUT)
