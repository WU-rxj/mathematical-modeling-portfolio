import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set styling
sns.set_theme(style="white")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. 模拟数据生成 (Data Simulation)
# ==========================================

# 奥运年份列表 (跳过战争年份: 1916, 1940, 1944)
years = [1896, 1900, 1904, 1908, 1912, 1920, 1924, 1928, 1932, 1936, 1948, 1952, 
         1956, 1960, 1964, 1968, 1972, 1976, 1980, 1984, 1988, 1992, 1996, 2000, 
         2004, 2008, 2012, 2016, 2020, 2024]

# 模拟五个主要国家的奖牌数据
data = {
    'Year': years,
    'United States': [20, 48, 231, 47, 63, 95, 99, 56, 109, 56, 84, 76, 74, 71, 90, 107, 94, 94, 0, 174, 94, 108, 101, 93, 101, 112, 104, 121, 113, 126],
    'China': [np.nan]*19 + [32, 28, 54, 50, 58, 63, 100, 92, 70, 89, 91], 
    'France': [11, 103, 0, 19, 14, 41, 38, 21, 19, 19, 29, 18, 14, 5, 15, 15, 13, 9, 14, 28, 16, 29, 37, 38, 33, 43, 35, 42, 33, 64],
    'Great Britain': [7, 31, 2, 146, 41, 42, 34, 20, 16, 14, 23, 11, 24, 20, 18, 13, 18, 13, 21, 37, 24, 20, 15, 28, 30, 47, 65, 67, 64, 65],
    'Australia': [2, 5, 0, 5, 0, 3, 10, 4, 5, 1, 13, 11, 35, 22, 18, 17, 17, 5, 9, 24, 14, 27, 41, 58, 50, 46, 35, 29, 46, 53]
}

df_lines = pd.DataFrame(data)

# 模拟背景箱线图数据
box_data_list = []
np.random.seed(42)
for y in years:
    base_dist = np.random.exponential(scale=10, size=40) 
    outliers = np.random.uniform(30, 130, size=3)
    combined = np.concatenate([base_dist, outliers])
    for val in combined:
        box_data_list.append({'Year': str(y), 'Medals': val})

df_box = pd.DataFrame(box_data_list)

# ==========================================
# 2. 绘图代码 (Plotting)
# ==========================================

# 创建画布
fig, ax = plt.subplots(figsize=(20, 10))

# --- A. 绘制背景箱线图 (Box Plots) ---
# 修改点：添加 showfliers=False
sns.boxplot(
    data=df_box, 
    x='Year', 
    y='Medals', 
    hue='Year',
    ax=ax, 
    palette="Spectral", 
    width=0.6, 
    linewidth=1.2,
    showfliers=False,  # <--- 关键修改：隐藏异常值（菱形点）
    legend=False
)

# --- B. 绘制主要国家的折线图 (Line Charts) ---
styles = [
    {'country': 'United States', 'color': '#2b5797', 'marker': 's', 'dash': (4, 2), 'lw': 2.5}, 
    {'country': 'China',        'color': '#d62728', 'marker': '^', 'dash': (5, 2, 1, 2), 'lw': 2.5},
    {'country': 'France',       'color': '#ff7f0e', 'marker': 'o', 'dash': (1, 1), 'lw': 2.5},
    {'country': 'Great Britain','color': '#9467bd', 'marker': 'D', 'dash': '', 'lw': 2.5},
    {'country': 'Australia',    'color': '#8c564b', 'marker': '*', 'dash': (3, 1), 'lw': 2.5}
]

# 找出每一年排名第一的国家及其奖牌数
first_place_by_year = {}
for i, year in enumerate(years):
    medal_counts = []
    for country in ['United States', 'China', 'France', 'Great Britain', 'Australia']:
        val = df_lines.loc[i, country]
        if pd.notna(val):
            medal_counts.append((country, val))
    if medal_counts:
        first_place_country, first_place_medals = max(medal_counts, key=lambda x: x[1])
        first_place_by_year[i] = (first_place_country, first_place_medals)

for style in styles:
    country = style['country']
    y_values = df_lines[country].values
    
    ax.plot(
        range(len(years)), 
        y_values,
        label=country,
        color=style['color'],
        marker=style['marker'],
        linestyle='--', 
        dashes=style['dash'] if style['dash'] else [], 
        linewidth=style['lw'],
        markersize=6
    )
    
    # 添加数据标签
    for i, val in enumerate(y_values):
        if pd.isna(val): continue
        
        should_annotate = False
        if country == 'United States' and (val > 100 or i in [2, 19]): should_annotate = True
        if country == 'Great Britain' and val > 140: should_annotate = True
        if country == 'France' and val > 100: should_annotate = True
        if country == 'China' and val > 50 and i > 20: should_annotate = True
        
        # 检查当前数据点是否是该年的第一名
        is_first_place = i in first_place_by_year and first_place_by_year[i][0] == country and first_place_by_year[i][1] == val
        
        offset = 8
        if country == 'United States': offset = 10
        if country == 'China': offset = 5
        
        if should_annotate or is_first_place:
            ax.text(
                i, val + offset, 
                f"{int(val)}", 
                ha='center', 
                va='bottom' if offset > 0 else 'top',
                fontsize=10, 
                fontweight='bold', 
                color=style['color']
            )

# ==========================================
# 3. 美化与布局 (Styling)
# ==========================================

plt.title("Olympic Medal Trends Analysis", fontsize=24, fontweight='bold', color='#2F4F4F', pad=20)
ax.set_xlabel("Olympic Year", fontsize=14, fontweight='bold', labelpad=15)
ax.set_ylabel("Total Medals Won", fontsize=16, fontweight='bold', labelpad=15)
ax.set_xticklabels([str(y) for y in years], rotation=45, ha='right', fontsize=12)

ax.yaxis.grid(True, linestyle='--', which='major', color='lightgrey', alpha=0.7)
ax.xaxis.grid(False)
sns.despine(left=False, bottom=False)

handles, labels = ax.get_legend_handles_labels()
legend = ax.legend(
    handles, labels,
    loc='upper right', 
    title='National Teams',
    title_fontsize=14,
    fontsize=12,
    frameon=False
)
plt.setp(legend.get_title(), fontweight='bold')

plt.tight_layout()
plt.savefig('olympic_medals.png', dpi=300, bbox_inches='tight')
plt.show()