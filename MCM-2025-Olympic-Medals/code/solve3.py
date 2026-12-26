import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# ==========================================
# 1. 数据准备 (Data Loading)
# ==========================================
input_file = '../data/processed_panel_data_all.csv'

if not os.path.exists(input_file):
    print(f"错误：找不到文件 {input_file}")
    # 生成模拟数据以供演示
    df = pd.DataFrame({
        'Year': [2000, 2004]*50, 'NOC': ['CHN', 'USA']*50, 'Sport': ['Shooting']*100,
        'Total_Points': np.random.randint(0, 50, 100), 'Athlete_Count': np.random.randint(1, 20, 100)
    })
else:
    df = pd.read_csv(input_file)

df = df.sort_values(['NOC', 'Sport', 'Year'])

# --- 变量构建 (与之前相同) ---
df['Score_Lag1'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(1)
df['Score_Lag2'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(2)
df['Historical_Stock'] = df[['Score_Lag1', 'Score_Lag2']].mean(axis=1)

df_national = df.groupby(['Year', 'NOC'])['Total_Points'].sum().reset_index().rename(columns={'Total_Points': 'National_Points'})
df = pd.merge(df, df_national, on=['Year', 'NOC'], how='left')
df['National_Power_Lag1'] = df.groupby('NOC')['National_Points'].shift(1)

df_comp = df.groupby(['Year', 'Sport'])['NOC'].nunique().reset_index().rename(columns={'NOC': 'Num_Countries'})
df = pd.merge(df, df_comp, on=['Year', 'Sport'], how='left')

if 'Is_Host' not in df.columns: df['Is_Host'] = 0

df_model = df.dropna(subset=['Historical_Stock', 'National_Power_Lag1', 'Num_Countries']).copy()

# ==========================================
# 2. 线性模型回归 (Linear Regression - No Log)
# ==========================================
print("\n=== Running Linear Model (No Log Transformation) ===")

# 直接使用原始变量
features = ['Athlete_Count', 'Historical_Stock', 'National_Power_Lag1', 'Num_Countries']
target = 'Total_Points'

X = df_model[features + ['Is_Host']]
y = df_model[target]

model = LinearRegression()
model.fit(X, y)

# 计算统计量
y_pred = model.predict(X)
r2 = r2_score(y, y_pred)
n, p = X.shape
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

print(f"Model Adjusted R-squared (Linear): {adj_r2:.4f}")
print("Coefficients:")
coef_dict = dict(zip(features + ['Is_Host'], model.coef_))
for k, v in coef_dict.items():
    print(f"  {k}: {v:.4f}")

# ==========================================
# 3. 计算衰减后的线性效应 (Linear Dampened Effect)
# ==========================================
LAMBDA = 0.6 

# 线性预测公式：Intercept + Beta*X ...
# 注意：这里直接相乘，不需要指数还原
baseline_pred = (
    model.intercept_ + 
    coef_dict['Athlete_Count'] * df_model['Athlete_Count'] +
    coef_dict['Num_Countries'] * df_model['Num_Countries'] +
    coef_dict['Is_Host'] * df_model['Is_Host'] +
    LAMBDA * (coef_dict['Historical_Stock'] * df_model['Historical_Stock'] + 
              coef_dict['National_Power_Lag1'] * df_model['National_Power_Lag1'])
)

df_model['Coach_Effect'] = df_model['Total_Points'] - baseline_pred

# ==========================================
# 4. 结果筛选
# ==========================================
# 线性模型下，残差是"分数"，所以阈值要调整
# 比如 -5 表示比预期少拿了 5 分（约等于 1 枚金牌 + 1 枚铜牌）

recent_year = df_model['Year'].max()
df_recent = df_model[df_model['Year'] == recent_year].copy()

top_investments = df_recent[
    (df_recent['Coach_Effect'] < -5) &      # 资源闲置严重 (少拿5分以上)
    (df_recent['Athlete_Count'] >= 5)       # 有一定投入
].sort_values('Coach_Effect', ascending=True)

print(f"\n=== Top Investment Recommendations (Linear Scale) ===")
cols = ['NOC', 'Sport', 'Total_Points', 'Historical_Stock', 'Coach_Effect']
print(top_investments[cols].head(10))