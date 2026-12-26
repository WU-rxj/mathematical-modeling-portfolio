from data_model import load_data_and_train_model
from predict_analysis import monte_carlo_sensitivity_analysis, find_4_percent_week, predict_y_concentration, predict_y_concentration_with_uncertainty
from cluster_recommend import cluster_and_merge, predict_based_recommendation
from visualization import plot_monte_carlo
import pandas as pd
from tqdm import tqdm

df, data, rf_model, chinese_font, r2, mae = load_data_and_train_model('cleaned_data.xlsx')

bmi_range = (data['孕妇BMI'].min(), data['孕妇BMI'].max())
age_range = (data['年龄'].min(), data['年龄'].max())
week_range = (data['检测孕周_数值'].min(), data['检测孕周_数值'].max())
sensitivity_df, sensitivity_stats = monte_carlo_sensitivity_analysis(rf_model, bmi_range, age_range, week_range, n_samples=200)

unique_individuals = data.groupby(['孕妇BMI', '年龄']).first().reset_index()
达标时间_results = []
for idx, row in tqdm(unique_individuals.iterrows(), total=len(unique_individuals)):
    bmi = row['孕妇BMI']
    age = row['年龄']
    达标周 = find_4_percent_week(rf_model, bmi, age)
    if 达标周 is not None:
        验证浓度 = predict_y_concentration(rf_model, bmi, age, 达标周)
        达标时间_results.append({
            'BMI': bmi,
            '年龄': age,
            '达标孕周': 达标周,
            '达标时浓度': 验证浓度
        })
达标时间_df = pd.DataFrame(达标时间_results)

达标时间_df = cluster_and_merge(达标时间_df)
group_summary = []
for group_id in sorted(达标时间_df['聚类组'].unique()):
    group_data = 达标时间_df[达标时间_df['聚类组'] == group_id]
    达标周_mean = group_data['达标孕周'].mean()
    建议检测时间, 支持信息 = predict_based_recommendation(group_data, 达标周_mean)
    group_summary.append({
        'BMI组': f'组 {group_id + 1}',
        '样本数量': len(group_data),
        '平均BMI': group_data['BMI'].mean(),
        '预测平均达标时间': 达标周_mean,
        '基于预测的建议时点': 建议检测时间,
        '支持信息': 支持信息
    })
summary_df = pd.DataFrame(group_summary)
summary_df.to_excel('final_bmi_groups_analysis.xlsx', index=False)

demo_bmi, demo_age, demo_week = 30.0, 28, 15
mc_predictions = predict_y_concentration_with_uncertainty(rf_model, demo_bmi, demo_age, demo_week, n_samples=500)
base_prediction = predict_y_concentration(rf_model, demo_bmi, demo_age, demo_week)
plot_monte_carlo(mc_predictions, base_prediction, chinese_font)