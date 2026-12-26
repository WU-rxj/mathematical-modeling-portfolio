import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# 读取Excel文件
df = pd.read_excel('女胎数据.xlsx', sheet_name='Sheet1')

# 创建图形和子图
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('GC含量和染色体Z值分析', fontsize=16, fontweight='bold')

# 提取需要的数据列
x = df['序号']
gc_content = df['GC含量']
z_13 = df['13号染色体的Z值']
z_18 = df['18号染色体的Z值']
z_21 = df['21号染色体的Z值']
z_x = df['X染色体的Z值']
x_concentration = df['X染色体浓度']

# 拟合函数
def fit_and_plot(ax, x, y, color):
    # 一次多项式拟合
    coeffs = np.polyfit(x, y, 1)
    fit_y = np.polyval(coeffs, x)
    ax.plot(x, fit_y, color=color, linewidth=2, alpha=0.8, label='拟合曲线')

# 绘制GC含量
axes[0, 0].scatter(x, gc_content, color='blue', alpha=0.7, label='GC含量')
fit_and_plot(axes[0, 0], x, gc_content, 'red')
axes[0, 0].set_title('GC含量')
axes[0, 0].set_xlabel('序号')
axes[0, 0].set_ylabel('GC含量')
axes[0, 0].grid(True, linestyle='--', alpha=0.7)

# 绘制13号染色体Z值
axes[0, 1].scatter(x, z_13, color='green', alpha=0.7, label='13号染色体Z值')
fit_and_plot(axes[0, 1], x, z_13, 'red')
axes[0, 1].set_title('13号染色体Z值')
axes[0, 1].set_xlabel('序号')
axes[0, 1].set_ylabel('Z值')
axes[0, 1].grid(True, linestyle='--', alpha=0.7)

# 绘制18号染色体Z值
axes[0, 2].scatter(x, z_18, color='black', alpha=0.7, label='18号染色体Z值')
fit_and_plot(axes[0, 2], x, z_18, 'red')
axes[0, 2].set_title('18号染色体Z值')
axes[0, 2].set_xlabel('序号')
axes[0, 2].set_ylabel('Z值')
axes[0, 2].grid(True, linestyle='--', alpha=0.7)

# 绘制21号染色体Z值
axes[1, 0].scatter(x, z_21, color='purple', alpha=0.7, label='21号染色体Z值')
fit_and_plot(axes[1, 0], x, z_21, 'red')
axes[1, 0].set_title('21号染色体Z值')
axes[1, 0].set_xlabel('序号')
axes[1, 0].set_ylabel('Z值')
axes[1, 0].grid(True, linestyle='--', alpha=0.7)

# 绘制X染色体Z值
axes[1, 1].scatter(x, z_x, color='orange', alpha=0.7, label='X染色体Z值')
fit_and_plot(axes[1, 1], x, z_x, 'red')
axes[1, 1].set_title('X染色体Z值')
axes[1, 1].set_xlabel('序号')
axes[1, 1].set_ylabel('Z值')
axes[1, 1].grid(True, linestyle='--', alpha=0.7)

# 绘制X染色体浓度
axes[1, 2].scatter(x, x_concentration, color='brown', alpha=0.7, label='X染色体浓度')
fit_and_plot(axes[1, 2], x, x_concentration, 'red')
axes[1, 2].set_title('X染色体浓度')
axes[1, 2].set_xlabel('序号')
axes[1, 2].set_ylabel('浓度')
axes[1, 2].grid(True, linestyle='--', alpha=0.7)

# 调整布局
plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留出空间

# 显示图形
plt.savefig('预处理结果.png', dpi=300, bbox_inches='tight')
plt.show()