import pandas as pd
import numpy as np
from scipy.stats import rankdata
import warnings

# 忽略不必要的警告
warnings.filterwarnings('ignore')

# 1. 数据加载 (请确保路径正确)
df_processed = pd.read_csv('../data/processed_data_avg.csv')

# 2. 向量化加速的 MCMC 采样核心函数
def mcmc_latent_fan_vectorized(judge_vals, elim_idx, season, num_samples=10000):
    """
    使用向量化操作批量生成样本，大幅提升速度
    """
    n = len(judge_vals)
    valid_samples = []
    
    # 针对 S1-2 的评委排名预计算
    j_ranks = rankdata(-judge_vals, method='min') if season <= 2 else None
    
    # 每次批量生成的样本数（越大越快，但吃内存，50000是个好平衡点）
    batch_size = 50000
    target_samples = num_samples
    
    # 防止死循环的安全阈值
    max_batches = 200 
    
    for _ in range(max_batches):
        # 一次性生成 50,000 组 Dirichlet 分布样本
        # alpha=1.2 表示稍微集中的先验
        batch_f = np.random.dirichlet([1.2]*n, batch_size)
        
        if season <= 2:
            # S1-2: 排名法逻辑 (Rank Logic)
            # 计算粉丝排名：份额越大，rank值越小(1为第一)
            # 使用 argsort 的技巧来向量化计算排名
            temp_argsort = np.argsort(batch_f, axis=1)
            f_ranks = n - np.argsort(temp_argsort, axis=1) 
            
            total_rank_sum = j_ranks + f_ranks
            # 淘汰者必须是总排名分最大（最差）的
            condition = (np.argmax(total_rank_sum, axis=1) == elim_idx)
            
        else:
            # S3+: 百分比法逻辑 (Percent Logic)
            total_shares = judge_vals + batch_f
            # 淘汰者必须是总分占比最小的
            condition = (np.argmin(total_shares, axis=1) == elim_idx)
            
        # 筛选出符合条件的样本
        valid_batch = batch_f[condition]
        
        if len(valid_batch) > 0:
            valid_samples.append(valid_batch)
            current_count = sum(len(x) for x in valid_samples)
            if current_count >= target_samples:
                break
    
    if not valid_samples:
        return np.full(n, 1.0/n), 0.0
        
    # 合并所有批次
    all_valid = np.vstack(valid_samples)
    
    # 截取所需数量
    if len(all_valid) > target_samples:
        all_valid = all_valid[:target_samples]
        
    return np.mean(all_valid, axis=0), np.std(all_valid, axis=0).mean()

# 3. 单周处理逻辑
def process_week_optimized(group, num_samples):
    group = group.copy().reset_index(drop=True)
    season = group['Season'].iloc[0]
    n = len(group)
    
    # 计算评委指标
    group['Judge_Count'] = group['Judge_Score_Total'].apply(lambda x: 4 if x > 30 else 3)
    group['Judge_Avg'] = group['Judge_Score_Total'] / group['Judge_Count']
    total_j = group['Judge_Score_Total'].sum()
    group['Judge_Share'] = group['Judge_Score_Total'] / total_j if total_j > 0 else 1.0/n
    group['Judge_Rank'] = rankdata(-group['Judge_Score_Total'], method='min')

    # MCMC 估算
    elim_mask = group['Is_Eliminated']
    if elim_mask.any():
        elim_idx = np.where(elim_mask)[0][0]
        judge_input = group['Judge_Share'].values if season > 2 else group['Judge_Score_Total'].values
        
        # 调用加速版函数
        est_f, uncertainty = mcmc_latent_fan_vectorized(judge_input, elim_idx, season, num_samples)
    else:
        # 决赛周无淘汰信息，使用均匀分布
        est_f = np.full(n, 1.0/n)
        uncertainty = 0.0
        
    group['Est_Fan_Share'] = est_f
    group['Certainty_Score'] = 1.0 - np.clip(uncertainty * 5, 0, 1)
    
    # 计算最终得分 (S1-2 越低越好, S3+ 越高越好)
    if season <= 2:
        f_ranks = rankdata(-est_f, method='min')
        group['Final_Score'] = group['Judge_Rank'] + f_ranks
    else:
        group['Final_Score'] = group['Judge_Share'] + group['Est_Fan_Share']
        
    return group

# 4. 主运行循环
# 本地运行时，将此值设为 10000 或 20000 以获得极高精度
LOCAL_NUM_SAMPLES = 50000 

print(f"开始运行高精度模型，采样数: {LOCAL_NUM_SAMPLES}...")

results = []
# 使用 group_keys=False 避免索引层级问题
for (s, w), group in df_processed.groupby(['Season', 'Week']):
    try:
        res = process_week_optimized(group, num_samples=LOCAL_NUM_SAMPLES)
        results.append(res)
    except Exception as e:
        print(f"Error S{s}W{w}: {e}")
        continue
    
    # 简单的进度提示
    if w == 1: print(f"正在处理第 {s} 赛季...")

df_final = pd.concat(results).reset_index(drop=True)

# 5. 后处理：计算准确率与指标
def calc_metrics(group):
    s = group['Season'].iloc[0]
    # S1-2 预测最大分(排名和)为淘汰，S3+ 预测最小分(比例和)为淘汰
    if s <= 2:
        pred_idx = group['Final_Score'].idxmax()
    else:
        pred_idx = group['Final_Score'].idxmin()
        
    pred_name = group.loc[pred_idx, 'Contestant']
    actual = group[group['Is_Eliminated']]['Contestant'].values
    
    group['Model_Prediction'] = pred_name
    group['Is_Hit'] = (pred_name == actual[0]) if len(actual) > 0 else False
    
    # 衍生指标
    group['FII'] = group['Est_Fan_Share'] / (group['Judge_Share'] + 1e-6)
    group['PL_Prior'] = 1.0 / (group['Placement'] + 1)
    return group

df_final = df_final.groupby(['Season', 'Week'], group_keys=False).apply(calc_metrics)

# 赛季准确率
df_final['Season_Accuracy'] = df_final.groupby('Season')['Is_Hit'].transform('mean')
df_final['Cumulative_Accuracy'] = df_final['Is_Hit'].expanding().mean()

# 整理列顺序
cols = [
    'Season', 'Week', 'Contestant', 'Judge_Score_Total', 'Judge_Count', 'Judge_Avg',
    'Is_Eliminated', 'Raw_Status', 'Est_Fan_Share', 'Certainty_Score', 'Judge_Share',
    'Final_Score', 'FII', 'PL_Prior', 'Model_Prediction', 'Is_Hit', 
    'Season_Accuracy', 'Cumulative_Accuracy'
]
df_final = df_final[cols]

# 保存
out_path = '../data/Bayesian_Inversion_HighPrecision.csv'
df_final.to_csv(out_path, index=False)
print(f"完成！高精度结果已保存至: {out_path}")