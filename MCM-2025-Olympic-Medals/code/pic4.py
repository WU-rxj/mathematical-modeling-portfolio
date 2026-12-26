import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# ==========================================
# 1. 数据准备 (保持不变)
# ==========================================
# --- 2021 Tokyo Data ---
data_2021 = {
    'Country': ['United\nStates', 'China', 'ROC', 'Great\nBritain', 'Japan',
                'Australia', 'Italy', 'Germany', 'Netherlands', 'France'],
    'Gold':   [39, 38, 20, 22, 27, 17, 10, 10, 10, 10],
    'Silver': [41, 32, 28, 21, 14, 7,  10, 11, 12, 12],
    'Bronze': [33, 18, 23, 22, 17, 22, 20, 16, 14, 11]
}
df_2021 = pd.DataFrame(data_2021)
df_2021['Total'] = df_2021['Gold'] + df_2021['Silver'] + df_2021['Bronze']
df_2021 = df_2021.sort_values('Total', ascending=False).reset_index(drop=True)

# --- 2024 Paris Data ---
data_2024 = {
    'Country': ['United\nStates', 'China', 'Great\nBritain', 'France', 'Australia',
                'Japan', 'Italy', 'Netherlands', 'Germany', 'Korea'],
    'Gold': [40, 40, 14, 16, 18, 20, 12, 15, 12, 13],
    'Silver': [44, 27, 22, 26, 19, 12, 13, 7, 13, 9],
    'Bronze': [42, 24, 29, 22, 16, 13, 15, 12, 8, 10]
}
df_2024 = pd.DataFrame(data_2024)
df_2024['Total'] = df_2024['Gold'] + df_2024['Silver'] + df_2024['Bronze']
df_2024 = df_2024.sort_values('Total', ascending=False).reset_index(drop=True)

# ==========================================
# 2. 全局风格设置 (Times New Roman)
# ==========================================
sns.set_theme(style="white")
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
COLORS = ['#D4AF37', '#A8A9AD', '#AD8A56']

# ==========================================
# 3. 核心绘图函数
# ==========================================
def draw_olympic_chart(ax, df, chart_title, show_ylabel=True, show_legend=False):
    x = np.arange(len(df['Country']))
    width = 0.65

    # 绘制堆叠柱状图
    p1 = ax.bar(x, df['Gold'], width, label='Gold', color=COLORS[0], edgecolor='white', linewidth=1)
    p2 = ax.bar(x, df['Silver'], width, bottom=df['Gold'], label='Silver', color=COLORS[1], edgecolor='white', linewidth=1)
    p3 = ax.bar(x, df['Bronze'], width, bottom=df['Gold']+df['Silver'], label='Bronze', color=COLORS[2], edgecolor='white', linewidth=1)

    # 数值标签
    def add_inner_labels(rects, min_val=5, color='white'):
        for rect in rects:
            height = rect.get_height()
            if height >= min_val:
                ax.annotate(f'{int(height)}',
                            xy=(rect.get_x() + rect.get_width() / 2, rect.get_y() + height / 2),
                            xytext=(0, 0), textcoords="offset points",
                            ha='center', va='center',
                            color=color, fontweight='bold', fontsize=11)

    add_inner_labels(p1, color='white')
    add_inner_labels(p2, color='black')
    add_inner_labels(p3, color='white')

    # 总数标签
    for i in range(len(df)):
        total_val = df['Total'][i]
        ax.annotate(f"{total_val}",
                    xy=(x[i], total_val),
                    xytext=(0, 5), textcoords="offset points",
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold', color='#333333')

    # 标题与坐标轴
    ax.set_title(chart_title, fontsize=18, fontweight='bold', color='#333333', pad=15)
    ax.set_xticks(x)
    
    # 底部国家名字号 (保持较小)
    ax.set_xticklabels(df['Country'], fontsize=10.5, color='#333333', fontweight='normal')
    
    ax.tick_params(axis='x', length=0, pad=12)

    if show_ylabel:
        ax.set_ylabel("Number of Medals", fontsize=14, color='#333333')
    else:
        ax.set_ylabel("") 

    ax.yaxis.grid(True, linestyle='--', alpha=0.3, color='#cccccc')
    ax.tick_params(axis='y', labelsize=12)
    sns.despine(ax=ax, left=True, bottom=False, right=True, top=True)

    # 图例设置 (恢复到标准右上角，因为只要压缩主标题)
    if show_legend:
        ax.legend(
            loc='upper right', 
            ncol=1, 
            frameon=False, 
            fontsize=12, 
            # 移除了之前的 bbox_to_anchor，恢复默认右上
            prop={'family': 'Times New Roman', 'size': 12}
        )

# ==========================================
# 4. 主绘图流程
# ==========================================

# 保持较紧凑的宽度 (18, 8)
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(18, 8))

max_medals = max(df_2021['Total'].max(), df_2024['Total'].max())
ylim_top = max_medals * 1.1

# 左图
draw_olympic_chart(axes[0], df_2021, "Tokyo 2020 (Held 2021)", show_ylabel=True, show_legend=False)
axes[0].set_ylim(0, ylim_top)

# 右图
draw_olympic_chart(axes[1], df_2024, "Paris 2024", show_ylabel=False, show_legend=True)
axes[1].set_ylim(0, ylim_top)

# --- 关键修改：总标题位置 ---
# y=1.02 改为 y=0.96，使标题显著向下移动
fig.suptitle("Summer Olympics Medal Count Comparison (Top 10 by Total)",
             fontsize=24, fontweight='bold', y=0.96, color='#000000')

# --- 布局调整 ---
# top 从 0.88 改为 0.85，为下移的标题腾出空间，避免重叠
plt.subplots_adjust(wspace=0.25, top=0.85, bottom=0.15, left=0.08, right=0.95)

plt.savefig('olympic_comparison_title_compressed.png', dpi=300, bbox_inches='tight')
plt.show()