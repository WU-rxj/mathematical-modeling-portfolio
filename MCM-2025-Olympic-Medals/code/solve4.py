import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# ==========================================
# 1. 数据准备
# ==========================================
input_file = '../data/processed_panel_data_all.csv' 

# 模拟数据生成逻辑 (仅当文件不存在时使用)
if not os.path.exists(input_file):
    print(f"Warning: {input_file} not found. Using dummy data for demonstration.")
    data = {
        'Year': [2000, 2004, 2008, 2012, 2016, 2020]*20,
        'NOC': ['CHN']*60 + ['USA']*60,
        'Sport': ['Shooting']*120,
        'Total_Points': np.random.randint(0, 50, 120),
        'Athlete_Count': np.random.randint(2, 20, 120)
    }
    df = pd.DataFrame(data)
else:
    df = pd.read_csv(input_file)

df = df.sort_values(['NOC', 'Sport', 'Year'])

# --- 变量构建 ---
# 1. History (K)
df['Score_Lag1'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(1)
df['Score_Lag2'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(2)
df['K'] = df[['Score_Lag1', 'Score_Lag2']].mean(axis=1)

# 2. National Power (P)
df_nat = df.groupby(['Year', 'NOC'])['Total_Points'].sum().reset_index().rename(columns={'Total_Points': 'Nat_Pts'})
df = pd.merge(df, df_nat, on=['Year', 'NOC'], how='left')
df['P'] = df.groupby('NOC')['Nat_Pts'].shift(1)

# 3. Competition (C)
df_comp = df.groupby(['Year', 'Sport'])['NOC'].nunique().reset_index().rename(columns={'NOC': 'C'})
df = pd.merge(df, df_comp, on=['Year', 'Sport'], how='left')

# 4. Host (H)
if 'Is_Host' not in df.columns: df['Is_Host'] = 0

# 清洗
df_model = df.dropna(subset=['K', 'P', 'C']).copy()
# 确保数值非负
for col in ['Total_Points', 'Athlete_Count', 'K', 'P', 'C']:
    df_model[col] = df_model[col].clip(lower=0)

# ==========================================
# 2. 模型训练与比较 (Model Comparison)
# ==========================================
print("\n=== 5.3 Model Selection & Diagnostics ===")

# --- Model A: Log-Log ---
features_raw = ['Athlete_Count', 'K', 'P', 'C']
features_log = [f'Ln_{f}' for f in features_raw]

# Log transform (log1p to handle zeros)
for f in features_raw:
    df_model[f'Ln_{f}'] = np.log1p(df_model[f])
df_model['Ln_Y'] = np.log1p(df_model['Total_Points'])

X_log = df_model[features_log + ['Is_Host']]
y_log = df_model['Ln_Y']

model_log = LinearRegression()
model_log.fit(X_log, y_log)
r2_log = r2_score(y_log, model_log.predict(X_log))
n, p = X_log.shape
adj_r2_log = 1 - (1 - r2_log) * (n - 1) / (n - p - 1)

# --- Model B: Linear ---
X_lin = df_model[features_raw + ['Is_Host']]
y_lin = df_model['Total_Points']

model_lin = LinearRegression()
model_lin.fit(X_lin, y_lin)
r2_lin = r2_score(y_lin, model_lin.predict(X_lin))
adj_r2_lin = 1 - (1 - r2_lin) * (n - 1) / (n - p - 1)

# --- Comparison Output ---
print(f"{'Metric':<20} | {'Model A (Log-Log)':<20} | {'Model B (Linear)':<20}")
print("-" * 66)
print(f"{'Adj. R-squared':<20} | {adj_r2_log:.4f}{' (Winner)' if adj_r2_log > adj_r2_lin else '' :<11} | {adj_r2_lin:.4f}{' (Winner)' if adj_r2_lin >= adj_r2_log else ''}")

# ==========================================
# 3. 效应计算 (基于优选模型)
# ==========================================
LAMBDA = 0.4 # 激活系数

if adj_r2_log > adj_r2_lin:
    print("\n[Decision] Selecting Model A (Log-Log) for final analysis.")
    best_model = "Log"
    
    # 获取系数
    coefs = dict(zip(features_log + ['Is_Host'], model_log.coef_))
    intercept = model_log.intercept_
    
    # 计算衰减预期
    # Baseline = Intercept + Beta*Labor + Beta*Comp + Beta*Host + LAMBDA*(Beta*Hist + Beta*Power)
    dampened_pred = (
        intercept + 
        coefs['Ln_Athlete_Count'] * df_model['Ln_Athlete_Count'] +
        coefs['Ln_C'] * df_model['Ln_C'] +
        coefs['Is_Host'] * df_model['Is_Host'] + 
        LAMBDA * (coefs['Ln_K'] * df_model['Ln_K'] + coefs['Ln_P'] * df_model['Ln_P'])
    )
    # 计算残差
    df_model['Coach_Effect'] = df_model['Ln_Y'] - dampened_pred

else:
    print("\n[Decision] Selecting Model B (Linear) for final analysis.")
    best_model = "Linear"
    
    coefs = dict(zip(features_raw + ['Is_Host'], model_lin.coef_))
    intercept = model_lin.intercept_
    
    # 线性模型的衰减预期
    dampened_pred = (
        intercept + 
        coefs['Athlete_Count'] * df_model['Athlete_Count'] +
        coefs['C'] * df_model['C'] +
        coefs['Is_Host'] * df_model['Is_Host'] + 
        LAMBDA * (coefs['K'] * df_model['K'] + coefs['P'] * df_model['P'])
    )
    df_model['Coach_Effect'] = df_model['Total_Points'] - dampened_pred

# ==========================================
# 4. 投资建议生成 (Table 5.2)
# ==========================================
# 筛选逻辑：高投入(N>=5) 且 低效能(Effect为负)
# 对所有历史年份扫描，按 Coach_Effect 升序排列（越负越好）

investment_pool = df_model[
    (df_model['Athlete_Count'] >= 5) & 
    (df_model['Coach_Effect'] < 0)
].copy()

top_investments = investment_pool.sort_values('Coach_Effect', ascending=True).head(10)

print(f"\n=== 5.5 Top Investment Recommendations ({best_model} Model) ===")
cols = ['NOC', 'Sport', 'Year', 'Athlete_Count', 'Total_Points', 'Coach_Effect']
print(top_investments[cols])

# 保存结果
df_model.to_csv('coach_effect_comparison_result.csv', index=False)
print("\nResults saved to 'coach_effect_comparison_result.csv'.")