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
    print(f"Warning: {input_file} not found. Creating dummy data.")
    # 模拟数据 (仅做演示，确保列名正确)
    data = {'Year': [2000, 2024]*50, 'NOC': ['CHN', 'USA']*50, 'Sport': ['Shooting']*100, 
            'Total_Points': np.random.randint(0, 50, 100), 'Athlete_Count': np.random.randint(5, 20, 100)}
    df = pd.DataFrame(data)
else:
    df = pd.read_csv(input_file)

df = df.sort_values(['NOC', 'Sport', 'Year'])

# --- 变量构建 ---
df['Score_Lag1'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(1)
df['Score_Lag2'] = df.groupby(['NOC', 'Sport'])['Total_Points'].shift(2)
df['K'] = df[['Score_Lag1', 'Score_Lag2']].mean(axis=1)

df_nat = df.groupby(['Year', 'NOC'])['Total_Points'].sum().reset_index().rename(columns={'Total_Points': 'Nat_Pts'})
df = pd.merge(df, df_nat, on=['Year', 'NOC'], how='left')
df['P'] = df.groupby('NOC')['Nat_Pts'].shift(1)

df_comp = df.groupby(['Year', 'Sport'])['NOC'].nunique().reset_index().rename(columns={'NOC': 'C'})
df = pd.merge(df, df_comp, on=['Year', 'Sport'], how='left')

if 'Is_Host' not in df.columns: df['Is_Host'] = 0

# 清洗
df_model = df.dropna(subset=['K', 'P', 'C']).copy()
# 确保非负
for col in ['Total_Points', 'Athlete_Count', 'K', 'P', 'C']:
    df_model[col] = df_model[col].clip(lower=0)

# ==========================================
# 2. 模型优选 (Model Selection)
# ==========================================
print("\n=== Model Comparison ===")

# --- Model A: Log-Log ---
feat_raw = ['Athlete_Count', 'K', 'P', 'C']
feat_log = [f'Ln_{f}' for f in feat_raw]
for f in feat_raw: df_model[f'Ln_{f}'] = np.log1p(df_model[f])
df_model['Ln_Y'] = np.log1p(df_model['Total_Points'])

X_log = df_model[feat_log + ['Is_Host']]
y_log = df_model['Ln_Y']
model_log = LinearRegression().fit(X_log, y_log)
r2_log = r2_score(y_log, model_log.predict(X_log))
adj_r2_log = 1 - (1-r2_log)*(len(y_log)-1)/(len(y_log)-X_log.shape[1]-1)

# --- Model B: Linear ---
X_lin = df_model[feat_raw + ['Is_Host']]
y_lin = df_model['Total_Points']
model_lin = LinearRegression().fit(X_lin, y_lin)
r2_lin = r2_score(y_lin, model_lin.predict(X_lin))
adj_r2_lin = 1 - (1-r2_lin)*(len(y_lin)-1)/(len(y_lin)-X_lin.shape[1]-1)

print(f"Adj R2 Log: {adj_r2_log:.4f} | Adj R2 Lin: {adj_r2_lin:.4f}")

# ==========================================
# 3. 效应计算 (Attribution)
# ==========================================
LAMBDA = 0.4  # 激活系数

if adj_r2_log > adj_r2_lin:
    print("Decision: Using Log-Log Model.")
    coefs = dict(zip(feat_log + ['Is_Host'], model_log.coef_))
    intercept = model_log.intercept_
    
    dampened_pred = (
        intercept + 
        coefs['Ln_Athlete_Count'] * df_model['Ln_Athlete_Count'] + 
        coefs['Ln_C'] * df_model['Ln_C'] + 
        coefs['Is_Host'] * df_model['Is_Host'] + 
        LAMBDA * (coefs['Ln_K'] * df_model['Ln_K'] + coefs['Ln_P'] * df_model['Ln_P'])
    )
    df_model['Coach_Effect'] = df_model['Ln_Y'] - dampened_pred
else:
    print("Decision: Using Linear Model.")
    coefs = dict(zip(feat_raw + ['Is_Host'], model_lin.coef_))
    intercept = model_lin.intercept_
    
    dampened_pred = (
        intercept + 
        coefs['Athlete_Count'] * df_model['Athlete_Count'] + 
        coefs['C'] * df_model['C'] + 
        coefs['Is_Host'] * df_model['Is_Host'] + 
        LAMBDA * (coefs['K'] * df_model['K'] + coefs['P'] * df_model['P'])
    )
    df_model['Coach_Effect'] = df_model['Total_Points'] - dampened_pred

# ==========================================
# 4. 榜单生成 (List Generation)
# ==========================================
cols = ['Year', 'NOC', 'Sport', 'Total_Points', 'Athlete_Count', 'Coach_Effect']

# List 1: Top 10 All-Time Great Coach Moments (历史正向榜)
top_10_history = df_model.sort_values('Coach_Effect', ascending=False).head(10)
print(f"\n=== [List 1] Top 10 All-Time Great Coach Effects (历史最佳名教头时刻) ===")
print(top_10_history[cols])

# List 2: Top 5 Investment Targets in 2024 (2024年投资建议榜)
# 逻辑：2024年，负残差最大（效率最低），且投入不算太小（N>=3）
target_2024 = df_model[
    (df_model['Year'] == 2024) & 
    (df_model['Athlete_Count'] >= 3) &
    (df_model['Coach_Effect'] < 0)
].sort_values('Coach_Effect', ascending=True).head(5)

print(f"\n=== [List 2] Top 5 Investment Targets in 2024 (2024年急需名教头) ===")
if target_2024.empty:
    print("(数据集中可能没有2024年数据，尝试显示最近一年的...)")
    recent_year = df_model['Year'].max()
    target_recent = df_model[(df_model['Year'] == recent_year) & (df_model['Athlete_Count']>=3) & (df_model['Coach_Effect']<0)].sort_values('Coach_Effect').head(5)
    print(target_recent[cols])
else:
    print(target_2024[cols])

# List 3: Top 10 All-Time Failures (历史反面教材)
# 逻辑：历史上负残差最大
failure_10_history = df_model.sort_values('Coach_Effect', ascending=True).head(10)
print(f"\n=== [List 3] Top 10 All-Time 'System Failures' (历史最严重资源闲置) ===")
print(failure_10_history[cols])

# 保存
df_model.to_csv('coach_effect_final_lists.csv', index=False)