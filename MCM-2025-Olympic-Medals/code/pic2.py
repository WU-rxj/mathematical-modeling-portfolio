import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# ==========================================
# 1. 准备数据 (2024 Paris Olympics Top 10)
# ==========================================
# 为了底部标签不拥挤，我们将长名称手动换行 (使用 \n)
data_2024 = {
    'Country': ['United\nStates', 'China', 'Great\nBritain', 'France', 'Australia', 
                'Japan', 'Italy', 'Netherlands', 'Germany', 'Korea'],
    'Gold': [40, 40, 14, 16, 18, 20, 12, 15, 12, 13],
    'Silver': [44, 27, 22, 26, 19, 12, 13, 7, 13, 9],
    'Bronze': [42, 24, 29, 22, 16, 13, 15, 12, 8, 10]
}

df = pd.DataFrame(data_2024)
df['Total'] = df['Gold'] + df['Silver'] + df['Bronze']

# 确保按照总数排序 (从高到低，即左边最高)
df = df.sort_values('Total', ascending=False).reset_index(drop=True)

# ==========================================
# 2. 绘图设置 (White Theme)
# ==========================================
sns.set_theme(style="white")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

# 高级配色 (Gold, Silver, Bronze)
colors = ['#D4AF37', '#A8A9AD', '#AD8A56'] 

# 创建画布
fig, ax = plt.subplots(figsize=(14, 8))

# ==========================================
# 3. 绘制垂直堆叠柱状图 (Vertical Stacked Bar)
# ==========================================
x = np.arange(len(df['Country']))
width = 0.65  # 柱子的宽度

# 堆叠顺序：建议金牌在最下方(基座)，便于直接对比金牌数量，然后是银、铜
# 1. 绘制金牌 (底部)
p1 = ax.bar(x, df['Gold'], width, label='Gold', color=colors[0], edgecolor='white', linewidth=1)

# 2. 绘制银牌 (在金牌之上)
p2 = ax.bar(x, df['Silver'], width, bottom=df['Gold'], label='Silver', color=colors[1], edgecolor='white', linewidth=1)

# 3. 绘制铜牌 (在金牌+银牌之上)
p3 = ax.bar(x, df['Bronze'], width, bottom=df['Gold']+df['Silver'], label='Bronze', color=colors[2], edgecolor='white', linewidth=1)

# ==========================================
# 4. 添加数值标签 (Annotations)
# ==========================================

# A. 内部数值 (居中显示)
def add_inner_labels(rects, min_val=5, color='white'):
    for rect in rects:
        height = rect.get_height()
        if height >= min_val: # 数值太小就不显示，避免重叠
            ax.annotate(f'{int(height)}',
                        xy=(rect.get_x() + rect.get_width() / 2, rect.get_y() + height / 2),
                        xytext=(0, 0),
                        textcoords="offset points",
                        ha='center', va='center',
                        color=color, fontweight='bold', fontsize=10)

add_inner_labels(p1, color='white')   # 金牌数字
add_inner_labels(p2, color='black')   # 银牌背景浅，用黑色字
add_inner_labels(p3, color='white')   # 铜牌数字

# B. 顶部总数 (Total)
for i in range(len(df)):
    total_val = df['Total'][i]
    ax.annotate(f"{total_val}",
                xy=(x[i], total_val),
                xytext=(0, 5), # 向上偏移5个点
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=11, fontweight='bold', color='#333333')

# ==========================================
# 5. 美化细节
# ==========================================

# 标题
ax.set_title("Paris 2024 Olympic Medal Count (Top 10)", 
             fontsize=18, fontweight='bold', color='#333333', pad=25)

# X轴设置 (横向排列的国家名)
ax.set_xticks(x)
ax.set_xticklabels(df['Country'], fontsize=11, color='#333333', fontweight='medium')
# 移除X轴刻度线，保留文字
ax.tick_params(axis='x', length=0, pad=10)

# Y轴设置
ax.set_ylabel("Number of Medals", fontsize=12, color='#666666')
ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#cccccc') # 保留水平网格
sns.despine(left=True, bottom=False, right=True, top=True) # 去除左、右、上边框，保留底边线

# 图例设置 (放在右上角或顶部)
ax.legend(loc='upper right', ncol=1, frameon=False, fontsize=11, bbox_to_anchor=(1, 1))

plt.tight_layout()
plt.show()
plt.savefig('olympic_medals.png', dpi=300, bbox_inches='tight')