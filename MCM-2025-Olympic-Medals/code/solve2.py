import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# ==========================================
# 1. 数据加载与特征构建 (保持不变)
# ==========================================
input_file = '../data/processed_panel_data_all.csv'  

if not os.path.exists(input_file):
    print(f"错误：找不到文件 {input_file}。请先运行数据清洗步骤。")
    # 模拟数据防止报错
    data = {'Year': [2000]*10, 'NOC': ['CHN']*10, 'Sport': ['Shooting']*10, 'Total_Points': [10]*10, 'Athlete_Count': [5]*10}
    df = pd.DataFrame(data)
else:
    df = pd.read_csv(input_file)

df = df.sort_values(['NOC', 'Sport', 'Year'])

# --- 变量构建 ---
# 1. 历史积淀 (History, K)
df['Score_Lag1'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(1)
df['Score_Lag2'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(2)
df['Historical_Stock'] = df[['Score_Lag1', 'Score_Lag2']].mean(axis=1)

# 2. 国家综合国力 (Power, P)
df_national = df.groupby(['Year', 'NOC'])['Total_Points'].sum().reset_index()
df_national.rename(columns={'Total_Points': 'National_Points'}, inplace=True)
df_national = df_national.sort_values(['NOC', 'Year'])
df_national['National_Power_Lag1'] = df_national.groupby('NOC')['National_Points'].shift(1)
df = pd.merge(df, df_national[['Year', 'NOC', 'National_Power_Lag1']], on=['Year', 'NOC'], how='left')

# 3. 竞争烈度 (Competition, C)
df_comp = df.groupby(['Year', 'Sport'])['NOC'].nunique().reset_index()
df_comp.rename(columns={'NOC': 'Num_Countries'}, inplace=True)
df = pd.merge(df, df_comp, on=['Year', 'Sport'], how='left')

# 4. 东道主
if 'Is_Host' not in df.columns: df['Is_Host'] = 0

# 清洗 (去掉因滞后产生的空值前两年数据)
df_model = df.dropna(subset=['Historical_Stock', 'National_Power_Lag1', 'Num_Countries']).copy()

# ==========================================
# 2. 全历史模型训练 (All History Regression)
# ==========================================
print("正在对全历史数据进行回归分析...")

features = ['Athlete_Count', 'Historical_Stock', 'National_Power_Lag1', 'Num_Countries']
target = 'Total_Points'

# 对数变换
for col in features:
    df_model[f'Ln_{col}'] = np.log1p(df_model[col])
df_model['Ln_Y'] = np.log1p(df_model[target])

X = df_model[[f'Ln_{f}' for f in features] + ['Is_Host']]
y = df_model['Ln_Y']

model = LinearRegression()
model.fit(X, y)

# 输出统计量供论文表格使用
print(f"Model Intercept: {model.intercept_:.4f}")
coef_dict = dict(zip(features + ['Is_Host'], model.coef_))
for k, v in coef_dict.items():
    print(f"  {k}: {v:.4f}")

# ==========================================
# 3. 计算全历史残差 (Coach Effect Calculation)
# ==========================================
LAMBDA = 0.6  # 激活系数

# 计算衰减后的预期值
beta_labor = coef_dict['Athlete_Count']
beta_hist = coef_dict['Historical_Stock']
beta_power = coef_dict['National_Power_Lag1']
beta_comp = coef_dict['Num_Countries']
beta_host = coef_dict['Is_Host']

df_model['Dampened_Pred'] = (
    model.intercept_ + 
    beta_labor * df_model['Ln_Athlete_Count'] + 
    beta_comp * df_model['Ln_Num_Countries'] + 
    beta_host * df_model['Is_Host'] +
    LAMBDA * (beta_hist * df_model['Ln_Historical_Stock'] + beta_power * df_model['Ln_National_Power_Lag1'])
)

df_model['Coach_Effect'] = df_model['Ln_Y'] - df_model['Dampened_Pred']

# ==========================================
# 4. 历史扫描：寻找“名教头”与“投资洼地”
# ==========================================
# 这里不再过滤 Year，而是对所有年份排序

# 4.1 历史上的"名教头"时刻 (Top Performers / System Breakers)
# 筛选标准：残差极高，且有一定得分基础(排除偶然)
history_greats = df_model[
    (df_model['Coach_Effect'] > 0.5) & 
    (df_model['Total_Points'] >= 10)
].sort_values('Coach_Effect', ascending=False)

print("\n=== 历史上最显著的'名教头'时刻 (History's Greatest Coach Effects) ===")
# 这些数据用于验证模型：看看是否包含了大家熟知的传奇时刻
cols_show = ['Year', 'NOC', 'Sport', 'Total_Points', 'Athlete_Count', 'Coach_Effect']
print(history_greats[cols_show].head(15))

# 4.2 历史上的"系统性失效" (System Failures / Investment Targets)
# 筛选标准：残差极低，投入极高 (资源浪费严重)
history_failures = df_model[
    (df_model['Coach_Effect'] < -0.5) & 
    (df_model['Athlete_Count'] >= 10) # 只有大投入的失败才值得关注
].sort_values('Coach_Effect', ascending=True)

print("\n=== 历史上最严重的'资源闲置'案例 (Top Investment Candidates) ===")
# 这些数据用于寻找那些"一直投入很大但一直没出成绩"的国家项目
print(history_failures[cols_show].head(15))

# ==========================================
# 5. 保存全量结果
# ==========================================
output_path = 'coach_effect_all_history.csv'
df_model.to_csv(output_path, index=False)
print(f"\n全历史分析结果已保存至: {output_path}")