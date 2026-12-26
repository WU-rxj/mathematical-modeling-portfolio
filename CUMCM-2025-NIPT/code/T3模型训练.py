import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns

def find_optimal_nipt_time_enhanced_visualization(z_score_threshold=-1.0):

    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    df = pd.read_excel("cleaned_data.xlsx", sheet_name="Sheet1")


    relevant_columns = ['年龄', '身高', '体重', '孕妇BMI', 'Y染色体浓度', 'Y染色体的Z值', '检测孕周_数值']
    df_clean = df[relevant_columns].copy().dropna()
    df_male = df_clean[df_clean['Y染色体的Z值'] > z_score_threshold].copy()
    df_male['达标'] = (df_male['Y染色体浓度'] >= 0.04).astype(int)
    print(f"--- 成功加载并预处理数据，共筛选出 {len(df_male)} 个样本进行分析 ---")

    features_pca = ['年龄', '身高', '体重', '孕妇BMI']
    X_pca_raw = df_male[features_pca]

    scaler = StandardScaler()
    X_pca_scaled = scaler.fit_transform(X_pca_raw)
    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(X_pca_scaled)
    
    print(f"\n第一主成分解释的方差比例: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"第二主成分解释的方差比例: {pca.explained_variance_ratio_[1]:.2%}")
    print(f"前两个主成分累计解释方差: {np.sum(pca.explained_variance_ratio_):.2%}")

    
    # 4. 基于分位数定义BMI分组
    bmi_quantiles = df_male['孕妇BMI'].quantile([0.25, 0.5, 0.75]).to_dict()
    q1, q2, q3 = bmi_quantiles[0.25], bmi_quantiles[0.5], bmi_quantiles[0.75]
    bmi_groups = {
        f'第一组 (BMI < {q1:.2f})': (df_male['孕妇BMI'] < q1),
        f'第二组 ({q1:.2f} <= BMI < {q2:.2f})': (df_male['孕妇BMI'] >= q1) & (df_male['孕妇BMI'] < q2),
        f'第三组 ({q2:.2f} <= BMI < {q3:.2f})': (df_male['孕妇BMI'] >= q2) & (df_male['孕妇BMI'] < q3),
        f'第四组 (BMI >= {q3:.2f})': (df_male['孕妇BMI'] >= q3)
    }

    features_model = ['年龄', '身高', '体重', '孕妇BMI', '检测孕周_数值']
    X = df_male[features_model]
    y = df_male['达标']
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_classifier.fit(X, y)

    week_range = np.arange(12, 22.5, 0.5)
    optimal_weeks = {}
    PROBABILITY_THRESHOLD = 0.9
    
    plt.figure(figsize=(12, 8))
    for group_name, condition in bmi_groups.items():
        group_df = df_male[condition]
        if group_df.empty: continue
        avg_profile = group_df[features_model[:-1]].mean().to_dict()
        probabilities = []
        for week in week_range:
            test_data = pd.DataFrame([avg_profile])
            test_data['检测孕周_数值'] = week
            prob = rf_classifier.predict_proba(test_data[features_model])[:, 1]
            probabilities.append(prob[0])
        
        try:
            optimal_idx = np.where(np.array(probabilities) >= PROBABILITY_THRESHOLD)[0][0]
            optimal_week = week_range[optimal_idx]
            optimal_weeks[group_name] = f"{optimal_week:.1f} 周"
        except IndexError:
            max_prob = max(probabilities)
            if max_prob > 0.9:
                 optimal_weeks[group_name] = f"约 {week_range[np.argmax(probabilities)]:.1f} 周 (概率~{max_prob:.0%})"
            else:
                 optimal_weeks[group_name] = f"建议 >22 周"

        plt.plot(week_range, probabilities, marker='.', linestyle='-', label=f'{group_name} (样本数: {len(group_df)})')
        
    plt.axhline(y=PROBABILITY_THRESHOLD, color='r', linestyle='--', label=f'{PROBABILITY_THRESHOLD*100}% 达标概率阈值')
    plt.title('基于BMI分位数分组的达标概率曲线', fontsize=16)
    plt.xlabel('检测孕周 (周)', fontsize=12)
    plt.ylabel('预测的达标概率 (Y染色体浓度≥4%)', fontsize=12)
    plt.legend()
    plt.grid(True, which='both', linestyle='--')
    plt.ylim(0, 1.05)
    plt.xticks(np.arange(12, 23, 1))
    plt.tight_layout()
    output_image_path = "bmi_quantile_group_predictions_final.png"
    plt.savefig(output_image_path)
    print(f"\n--- 步骤 6: 最终预测曲线图已保存为 '{output_image_path}' ---")

    for group, week in optimal_weeks.items():
        print(f"- {group}: {week}")

find_optimal_nipt_time_enhanced_visualization()