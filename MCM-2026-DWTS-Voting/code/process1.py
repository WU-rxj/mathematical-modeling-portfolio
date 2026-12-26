import pandas as pd
import numpy as np
import re

def process_normalized_scores_wide(file_path, output_path='normalized_scores_wide.csv'):
    """
    读取原始数据，生成宽表 (Wide Format) 的标准化评分矩阵。
    处理逻辑:
    1. 每一周 (Week X): 计算所有裁判打分的均值。
    2. 如果有 N/A 或 0，自动忽略并基于剩余裁判计算均值 (归一化)。
    3. 如果该选手在该周没有任何有效分数（即已淘汰或未参赛），则分数为 -1。
    """
    
    # 1. 读取数据
    print(f"Reading file from: {file_path}")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print("错误：找不到文件。请检查路径是否正确。")
        return None

    # 2. 自动检测最大周数 (Max Weeks)
    week_nums = []
    for col in df.columns:
        match = re.search(r'week(\d+)_', col)
        if match:
            week_nums.append(int(match.group(1)))
    max_weeks = max(week_nums) if week_nums else 11
    print(f"Detected max weeks in dataset: {max_weeks}")

    # 3. 准备输出数据框，保留元数据
    meta_cols = ['season', 'celebrity_name', 'results']
    # 确保列名存在于原数据中
    meta_cols = [c for c in meta_cols if c in df.columns]
    output_df = df[meta_cols].copy()

    # 4. 逐周处理数据
    for w in range(1, max_weeks + 1):
        col_name = f'Week_{w}_Score'
        
        # 构建当前周的评委列名 (weekX_judge1_score ... weekX_judge4_score)
        judge_cols = [f'week{w}_judge{j}_score' for j in range(1, 5)]
        existing_cols = [c for c in judge_cols if c in df.columns]
        
        if not existing_cols:
            # 如果该周在数据集中完全不存在列，则填充 -1
            output_df[col_name] = -1.0
            continue
            
        # 提取数据
        week_data = df[existing_cols].copy()
        
        # --- 数据清洗 ---
        # 替换 'N/A' 为 NaN
        week_data = week_data.replace('N/A', np.nan)
        # 转换为数值，非数字变为 NaN
        week_data = week_data.apply(pd.to_numeric, errors='coerce')
        # 将 0 视为无效分数/淘汰 (视为 NaN)
        week_data = week_data.replace(0, np.nan)
        
        # --- 计算逻辑 ---
        # mean(axis=1, skipna=True):
        # - 如果是 [8, 8, 8, NaN] -> 均值 8.0 (自动除以3)
        # - 如果是 [NaN, NaN, NaN, NaN] -> 结果 NaN
        weekly_means = week_data.mean(axis=1, skipna=True)
        
        # 将 NaN (即完全无分) 填充为 -1
        output_df[col_name] = weekly_means.fillna(-1)

    # 5. 保存结果
    output_df.to_csv(output_path, index=False)
    print(f"处理完成！文件已保存至: {output_path}")
    print("前5行数据预览：")
    print(output_df.head())
    
    return output_df

# --- 主程序执行 ---
if __name__ == "__main__":
    # 请确保将下面的路径替换为你本地的真实路径
    local_file_path = '../data/2026_MCM_Problem_C_Data.csv'
    
    # 运行函数
    process_normalized_scores_wide(local_file_path)