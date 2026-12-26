import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

file_path = "第四问/处理后的女胎数据.xlsx"
data = pd.read_excel(file_path, sheet_name="Sheet1")

data['T13'] = data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T13' in x else 0)
data['T18'] = data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T18' in x else 0)
data['T21'] = data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T21' in x else 0)

exclude_cols = ['序号', '孕妇代码', 'IVF妊娠', '染色体的非整倍体', 'T13', 'T18', 'T21']
feature_cols = [col for col in data.columns if col not in exclude_cols and data[col].dtype in ['int64', 'float64']]

data[feature_cols] = data[feature_cols].fillna(data[feature_cols].median())

X = data[feature_cols]
feature_names = X.columns.tolist()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

abnormal_types = ['T13', 'T18', 'T21']
results = {}

for abnormal_type in abnormal_types:
    y = data[abnormal_type]

    correlations = {}
    for feature in feature_names:
        corr, _ = spearmanr(X_scaled[feature], y)
        correlations[feature] = abs(corr)

    selector_f = SelectKBest(score_func=f_classif, k='all')
    selector_f.fit(X_scaled, y)
    f_scores = selector_f.scores_

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_scaled, y)
    rf_importances = rf.feature_importances_

    xgb_model = xgb.XGBClassifier(random_state=42)
    xgb_model.fit(X_scaled, y)
    xgb_importances = xgb_model.feature_importances_

    results[abnormal_type] = {
        'correlations': correlations,
        'f_scores': f_scores,
        'rf_importances': rf_importances,
        'xgb_importances': xgb_importances
    }

result_dfs = {}
for abnormal_type in abnormal_types:
    df = pd.DataFrame({
        '特征': feature_names,
        '相关系数': [results[abnormal_type]['correlations'][f] for f in feature_names],
        'F值': results[abnormal_type]['f_scores'],
        '随机森林重要性': results[abnormal_type]['rf_importances'],
        'XGBoost重要性': results[abnormal_type]['xgb_importances']
    })

    df['相关系数排名'] = df['相关系数'].rank(ascending=False)
    df['F值排名'] = df['F值'].rank(ascending=False)
    df['随机森林排名'] = df['随机森林重要性'].rank(ascending=False)
    df['XGBoost排名'] = df['XGBoost重要性'].rank(ascending=False)

    df['综合排名'] = df[['相关系数排名', '随机森林排名', 'XGBoost排名']].mean(axis=1)
    df = df.sort_values('综合排名')
    
    result_dfs[abnormal_type] = df

with pd.ExcelWriter('染色体异常影响因素分析.xlsx') as writer:
    for abnormal_type, df in result_dfs.items():
        df.to_excel(writer, sheet_name=abnormal_type, index=False)


fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('染色体异常影响因素(相对)热图', fontsize=16)

for i, abnormal_type in enumerate(abnormal_types):
    df = result_dfs[abnormal_type].head(10) 
    heatmap_data = df[['相关系数', 'F值',  '随机森林重要性', 'XGBoost重要性']]
    heatmap_data = heatmap_data.T
    heatmap_data.columns = df['特征']
    heatmap_data = heatmap_data.apply(lambda x: (x - x.min()) / (x.max() - x.min()), axis=1)
    sns.heatmap(heatmap_data, ax=axes[i], cmap='Blues', annot=True, fmt='.2f')
    axes[i].set_title(f'{abnormal_type}影响因素')
    axes[i].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('染色体异常影响因素(相对)热图.png', dpi=300, bbox_inches='tight')

fig, axes = plt.subplots(3, 1, figsize=(12, 15))
fig.suptitle('染色体异常影响因素综合排名', fontsize=16)

palette = sns.color_palette('Blues_r', n_colors=10)

for i, abnormal_type in enumerate(abnormal_types):
    df = result_dfs[abnormal_type].head(10)
    df = df.sort_values('综合排名', ascending=True)
    sns.barplot(
        x='综合排名', y='特征', data=df,
        ax=axes[i], palette=palette, orient='h'
    )
    axes[i].set_xlabel('综合排名')
    axes[i].set_title(f'{abnormal_type} - 前10个最重要特征')
    axes[i].grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('染色体异常影响因素条形图.png', dpi=300, bbox_inches='tight')