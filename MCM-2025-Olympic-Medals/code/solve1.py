import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# ==========================================
# 1. 数据加载与预处理 (Data Preparation)
# ==========================================
# 假设您已经有了 processed_panel_data_all.csv
# 如果没有，请先运行之前的数据清洗代码
input_file = '../data/processed_panel_data_all.csv' 

if not os.path.exists(input_file):
    print(f"错误：找不到文件 {input_file}。请先运行数据清洗步骤。")
else:
    df = pd.read_csv(input_file)

print("正在构建模型变量...")
df = df.sort_values(['NOC', 'Sport', 'Year'])

# --- 变量构建 ---

# 1. 历史积淀 (History, K): 过去两届移动平均
df['Score_Lag1'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(1)
df['Score_Lag2'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(2)
df['Historical_Stock'] = df[['Score_Lag1', 'Score_Lag2']].mean(axis=1)

# 2. 国家综合国力 (Power, P): 上一届该国所有项目总分
# 先计算每年的国家总分
df_national = df.groupby(['Year', 'NOC'])['Total_Points'].sum().reset_index()
df_national.rename(columns={'Total_Points': 'National_Points'}, inplace=True)
# 计算滞后项
df_national = df_national.sort_values(['NOC', 'Year'])
df_national['National_Power_Lag1'] = df_national.groupby('NOC')['National_Points'].shift(1)
# 合并回主表
df = pd.merge(df, df_national[['Year', 'NOC', 'National_Power_Lag1']], on=['Year', 'NOC'], how='left')

# 3. 竞争烈度 (Competition, C): 当年该项目参赛国家数
df_comp = df.groupby(['Year', 'Sport'])['NOC'].nunique().reset_index()
df_comp.rename(columns={'NOC': 'Num_Countries'}, inplace=True)
df = pd.merge(df, df_comp, on=['Year', 'Sport'], how='left')

# 4. 其它控制变量
# 假设已有 Host 数据，若没有则设为0
if 'Is_Host' not in df.columns:
    df['Is_Host'] = 0

# 清洗缺失值 (因滞后产生的NaN)
df_model = df.dropna(subset=['Historical_Stock', 'National_Power_Lag1', 'Num_Countries']).copy()

# ==========================================
# 2. 模型训练与统计检验 (Table 5.1 Generation)
# ==========================================
print("\n=== Running Baseline Regression (OLS) ===")

# 对数变换 (Log-Log Model)
# 使用 log1p (log(x+1)) 处理零值
features = ['Athlete_Count', 'Historical_Stock', 'National_Power_Lag1', 'Num_Countries']
target = 'Total_Points'

for col in features:
    df_model[f'Ln_{col}'] = np.log1p(df_model[col])
df_model['Ln_Y'] = np.log1p(df_model[target])

# 准备 X 和 Y
X = df_model[[f'Ln_{f}' for f in features] + ['Is_Host']]
y = df_model['Ln_Y']

# 拟合模型
model = LinearRegression()
model.fit(X, y)

# 计算统计量
y_pred_baseline = model.predict(X)
r2 = r2_score(y, y_pred_baseline)
n = len(df_model)
p = len(features) + 1 # +1 for Host
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f"Model Adjusted R-squared: {adj_r2:.4f}")
print("Coefficients (Elasticities):")
coef_dict = dict(zip(features + ['Is_Host'], model.coef_))
for k, v in coef_dict.items():
    print(f"  {k}: {v:.4f}")

# (此处对应论文 Table 5.1 的数据来源)

# ==========================================
# 3. 计算“带衰减的名教头效应” (Step 2: Dampened Effect)
# ==========================================
LAMBDA = 0.6  # 激活系数 (Activation Coefficient)

print(f"\n=== Calculating Coach Effect (Lambda = {LAMBDA}) ===")

# 获取回归系数
beta_labor = coef_dict['Athlete_Count']
beta_hist = coef_dict['Historical_Stock']
beta_power = coef_dict['National_Power_Lag1']
beta_comp = coef_dict['Num_Countries']
beta_host = coef_dict['Is_Host']
intercept = model.intercept_

# 计算衰减后的基准预测 (Dampened Baseline)
# 公式：Prediction = Intercept + Labor + Comp + Host + Lambda * (History + Power)
df_model['Dampened_Pred'] = (
    intercept + 
    beta_labor * df_model['Ln_Athlete_Count'] + 
    beta_comp * df_model['Ln_Num_Countries'] + 
    beta_host * df_model['Is_Host'] +
    LAMBDA * (beta_hist * df_model['Ln_Historical_Stock'] + beta_power * df_model['Ln_National_Power_Lag1'])
)

# 计算最终效应 (Residual)
df_model['Coach_Effect'] = df_model['Ln_Y'] - df_model['Dampened_Pred']

# ==========================================
# 4. 筛选投资目标 (Table 5.2 Generation)
# ==========================================
# 筛选逻辑：最近一届(2024或2020) + 负残差 + 高投入

recent_year = df_model['Year'].max()
df_recent = df_model[df_model['Year'] == recent_year].copy()

# 标准化投入指标 (用于评估是否值得投资)
df_recent['Input_Level'] = df_recent['Athlete_Count']  # 简单起见用人数

investment_candidates = df_recent[
    (df_recent['Coach_Effect'] < -0.2) &      # 效率低 (负残差)
    (df_recent['Input_Level'] >= 5)           # 投入大 (至少5人参赛)
].sort_values('Coach_Effect', ascending=True) # 越负越好 (提升空间大)

print(f"\n=== Top Investment Recommendations (System Failure Cases) ===")
cols_show = ['NOC', 'Sport', 'Year', 'Athlete_Count', 'Total_Points', 'Coach_Effect']
print(investment_candidates[cols_show].head(10))

# 同时找出表现最好的 (用于验证模型有效性，如 "System Breakers")
top_performers = df_recent.sort_values('Coach_Effect', ascending=False)
print(f"\n=== Top Performers (System Breakers) ===")
print(top_performers[cols_show].head(5))

# ==========================================
# 5. 保存结果用于绘图
# ==========================================
output_path = 'coach_effect_final_results.csv'
df_model.to_csv(output_path, index=False)
print(f"\n完整结果已保存至: {output_path}")
print("您可以利用此文件制作论文中的可视化图表 (如残差时序图、四象限图)。")