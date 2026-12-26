import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# ==========================================
# 1. 准备数据 (2021 Tokyo Olympics)
# ==========================================
# 数据基于东京奥运会最终奖牌榜 (Top 10 by Total Count)
# 注意：俄罗斯当时以 ROC (Russian Olympic Committee) 名义参赛
data_2021 = {
    'Country': ['United\nStates', 'China', 'ROC', 'Great\nBritain', 'Japan', 
                'Australia', 'Italy', 'Germany', 'Netherlands', 'France'],
    'Gold':   [39, 38, 20, 22, 27, 17, 10, 10, 10, 10],
    'Silver': [41, 32, 28, 21, 14, 7,  10, 11, 12, 12],
    'Bronze': [33, 18, 23, 22, 17, 22, 20, 16, 14, 11]
}

df = pd.DataFrame(data_2021)
df['Total'] = df['Gold'] + df['Silver'] + df['Bronze']

# 确保按照总数排序 (从高到低)
df = df.sort_values('Total', ascending=False).reset_index(drop=True)

# ==========================================
# 2. 绘图设置 (保持原风格)
# ==========================================
sns.set_theme(style="white")
plt.rcParams['font.family'] = 'sans-serif'
# 尝试使用 Arial，如果系统没有则回退到 DejaVu Sans
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

# 高级配色 (Gold, Silver, Bronze) - 保持一致
colors = ['#D4AF37', '#A8A9AD', '#AD8A56'] 

# 创建画布
fig, ax = plt.subplots(figsize=(14, 8))
x = np.arange(len(df['Country']))
width = 0.65 

# ==========================================
# 3. 绘制堆叠柱状图
# ==========================================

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

# 标题 (更新为 2020/2021 东京奥运会)
ax.set_title("Tokyo 2020 Olympic Medal Count (Top 10)", 
             fontsize=18, fontweight='bold', color='#333333', pad=25)

# X轴设置
ax.set_xticks(x)
ax.set_xticklabels(df['Country'], fontsize=11, color='#333333', fontweight='medium')
ax.tick_params(axis='x', length=0, pad=10)

# Y轴设置
ax.set_ylabel("Number of Medals", fontsize=12, color='#666666')
ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#cccccc') 
sns.despine(left=True, bottom=False, right=True, top=True) 

# 图例设置 (保持一致)
ax.legend(loc='upper right', ncol=1, frameon=False, fontsize=11, bbox_to_anchor=(1, 1))

plt.tight_layout()
# 保存并展示
plt.savefig('tokyo_2020_medals.png', dpi=300, bbox_inches='tight')
plt.show()