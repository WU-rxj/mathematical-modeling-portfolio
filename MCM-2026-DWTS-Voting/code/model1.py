import pandas as pd
import numpy as np
import warnings
from scipy.stats import rankdata

# 忽略干扰警告
warnings.filterwarnings('ignore', category=FutureWarning)

# 1. 数据加载
# 注意：在本地运行时请确保文件名正确
df_processed = pd.read_csv('../data/processed_data_avg.csv')
# 为了获取更准确的评委人数，可以结合原始数据，这里我们先从处理后的数据中推断
# 假设 Judge_Score_Total 是 3 或 4 名评委的总分

def get_judge_metrics(group, season):
    """根据赛季规则计算评委指标"""
    n = len(group)
    # 计算评委平均分和占比
    # 历史上 DWTS 通常有 3 名评委，部分周有 4 名
    group['Judge_Count'] = group['Judge_Score_Total'].apply(lambda x: 4 if x > 30 else 3)
    group['Judge_Avg'] = group['Judge_Score_Total'] / group['Judge_Count']
    
    total_j = group['Judge_Score_Total'].sum()
    if total_j > 0:
        group['Judge_Share'] = group['Judge_Score_Total'] / total_j
    else:
        group['Judge_Share'] = 1.0 / n
    
    # 针对 S1-2 计算评委排名 (1为最高分，即最好排名)
    # rankdata 默认从小到大，我们取负值实现从大到小
    group['Judge_Rank'] = rankdata(-group['Judge_Score_Total'], method='min')
    return group

def mcmc_latent_fan_logic(judge_vals, elim_idx, season, num_samples=2000):
    """
    带区间截尾的 MCMC 采样逻辑
    S1-2: 基于排名约束 (Rank_J + Rank_F)
    S3+: 基于百分比约束 (Share_J + Share_F)
    """
    n = len(judge_vals)
    valid_samples = []
    max_iter = 15000
    
    # 获取评委排名 (仅用于 S1-2)
    j_ranks = rankdata(-judge_vals, method='min') if season <= 2 else None
    
    for _ in range(max_iter):
        # 从 Dirichlet 分布生成潜在粉丝比例
        f_cand = np.random.dirichlet([1.2] * n)
        
        if season <= 2:
            # 赛季 1-2 逻辑：排名相加
            # 粉丝排名：比例越高排名越前 (1st, 2nd...)
            f_ranks = rankdata(-f_cand, method='min')
            total_rank_sum = j_ranks + f_ranks
            # 淘汰者应该是总分最高（即排名数字之和最大）的人
            if np.argmax(total_rank_sum) == elim_idx:
                valid_samples.append(f_cand)
        else:
            # 赛季 3+ 逻辑：百分比相加
            total_shares = judge_vals + f_cand
            # 淘汰者应该是总分比例最低的人
            if np.argmin(total_shares) == elim_idx:
                valid_samples.append(f_cand)
        
        if len(valid_samples) >= num_samples:
            break
            
    if not valid_samples:
        return np.full(n, 1.0/n), 0.0
    
    return np.mean(valid_samples, axis=0), np.std(valid_samples, axis=0).mean()

def apply_model_to_week(group):
    """处理每周数据的核心函数"""
    # 提取分组信息（由于 include_groups=False，我们需要从 index 或外部获取，
    # 这里我们采用在 apply 外部处理或确保 group 包含这些列）
    season = group['Season'].iloc[0]
    group = get_judge_metrics(group, season)
    
    n = len(group)
    elim_mask = group['Is_Eliminated']
    
    if elim_mask.any():
        elim_idx = np.where(elim_mask)[0][0]
        # 根据赛季选择约束类型
        judge_input = group['Judge_Share'].values if season > 2 else group['Judge_Score_Total'].values
        est_f, uncertainty = mcmc_latent_fan_logic(judge_input, elim_idx, season)
    else:
        # 决赛周：假设粉丝倾向与评委分正相关但有波动
        est_f = np.full(n, 1.0/n)
        uncertainty = 0.05
        
    group['Est_Fan_Share'] = est_f
    group['Certainty_Score'] = 1.0 - np.clip(uncertainty * 4, 0, 1)
    
    # 计算最终得分用于预测
    if season <= 2:
        f_ranks = rankdata(-est_f, method='min')
        group['Final_Score'] = group['Judge_Rank'] + f_ranks # 注意：S1-2总分越低越好
    else:
        group['Final_Score'] = group['Judge_Share'] + group['Est_Fan_Share'] # S3+总分越高越好
        
    return group

# --- 主流程 ---

# 1. 预处理：计算评委指标，保留 Season 和 Week
df_work = df_processed.copy()

# 2. 执行每周模型计算
# 为了避免 include_groups 导致的 Season 丢失，我们直接在 groupby 循环中处理
all_weeks = []
for (s, w), group in df_work.groupby(['Season', 'Week']):
    processed_week = apply_model_to_week(group.copy())
    all_weeks.append(processed_week)

df_results = pd.concat(all_weeks).reset_index(drop=True)

# 3. 计算预测结果与评估指标
def calculate_accuracy(group):
    season = group['Season'].iloc[0]
    # S1-2: 预测淘汰者是 Final_Score (排名和) 最大的人
    # S3+: 预测淘汰者是 Final_Score (比例和) 最小的人
    if season <= 2:
        pred_idx = group['Final_Score'].idxmax()
    else:
        pred_idx = group['Final_Score'].idxmin()
        
    pred_name = group.loc[pred_idx, 'Contestant']
    group['Model_Prediction'] = pred_name
    
    actual_elim = group[group['Is_Eliminated']]['Contestant'].values
    group['Is_Hit'] = (pred_name == actual_elim[0]) if len(actual_elim) > 0 else False
    return group

df_final = df_results.groupby(['Season', 'Week'], group_keys=False).apply(calculate_accuracy)

# 4. 衍生指标补充 (FII, PL_Prior, Accuracy)
df_final['FII'] = df_final['Est_Fan_Share'] / (df_final['Judge_Share'] + 1e-6)
df_final['PL_Prior'] = 1.0 / (df_final['Placement'] + 1)
df_final['Season_Accuracy'] = df_final.groupby('Season')['Is_Hit'].transform('mean')
df_final['Cumulative_Accuracy'] = df_final['Is_Hit'].expanding().mean()

# 5. 排序并保存，确保与模板列顺序一致
cols_order = [
    'Season', 'Week', 'Contestant', 'Judge_Score_Total', 'Judge_Count', 'Judge_Avg',
    'Is_Eliminated', 'Raw_Status', 'Est_Fan_Share', 'Certainty_Score', 'Judge_Share',
    'Final_Score', 'FII', 'PL_Prior', 'Model_Prediction', 'Is_Hit', 
    'Season_Accuracy', 'Cumulative_Accuracy'
]
df_final = df_final[cols_order]

output_path = 'Bayesian_MCMC_Latent_Fan_Optimized.csv'
df_final.to_csv(output_path, index=False)

print(f"模型优化完成！处理了 {df_final['Season'].nunique()} 个赛季的数据。")
print(df_final.head())