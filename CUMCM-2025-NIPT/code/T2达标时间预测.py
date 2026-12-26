import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from tqdm import tqdm

def predict_y_concentration(rf_model, bmi, age, week):
    features = np.array([[bmi, week, age]])
    return rf_model.predict(features)[0]

def predict_y_concentration_with_uncertainty(rf_model, bmi, age, week, n_samples=100):
    predictions = []
    for _ in range(n_samples):
        bmi_noise = np.random.normal(0, 0.5)
        age_noise = np.random.normal(0, 1.0)
        week_noise = np.random.normal(0, 0.2)
        noisy_features = np.array([[max(15, bmi + bmi_noise), max(10, week + week_noise), max(18, age + age_noise)]])
        pred = rf_model.predict(noisy_features)[0]
        predictions.append(pred)
    return np.array(predictions)

def monte_carlo_sensitivity_analysis(rf_model, bmi_range, age_range, week_range, n_samples=50):
    results = []
    for _ in tqdm(range(n_samples), desc="蒙特卡洛采样"):
        bmi = np.random.uniform(bmi_range[0], bmi_range[1])
        age = np.random.uniform(age_range[0], age_range[1])
        week = np.random.uniform(week_range[0], week_range[1])
        predictions = predict_y_concentration_with_uncertainty(rf_model, bmi, age, week, n_samples=20)
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)
        q25_pred = np.percentile(predictions, 25)
        q75_pred = np.percentile(predictions, 75)
        results.append({
            'BMI': bmi,
            '年龄': age,
            '孕周': week,
            '预测均值': mean_pred,
            '预测标准差': std_pred,
            '预测25分位': q25_pred,
            '预测75分位': q75_pred,
            '不确定性': std_pred / mean_pred if mean_pred > 0 else 0
        })
    sensitivity_df = pd.DataFrame(results)
    bmi_correlation = np.corrcoef(sensitivity_df['BMI'], sensitivity_df['预测均值'])[0,1]
    age_correlation = np.corrcoef(sensitivity_df['年龄'], sensitivity_df['预测均值'])[0,1]
    week_correlation = np.corrcoef(sensitivity_df['孕周'], sensitivity_df['预测均值'])[0,1]
    sensitivity_stats = {
        'bmi_correlation': bmi_correlation,
        'age_correlation': age_correlation,
        'week_correlation': week_correlation,
        'mean_uncertainty': sensitivity_df['不确定性'].mean(),
        'max_uncertainty': sensitivity_df['不确定性'].max(),
        'std_uncertainty': sensitivity_df['不确定性'].std()
    }
    return sensitivity_df, sensitivity_stats

def find_4_percent_week(rf_model, bmi, age, min_week=10, max_week=25):
    def concentration_diff(week):
        if week < min_week or week > max_week:
            return float('inf')
        conc = predict_y_concentration(rf_model, bmi, age, week)
        return abs(conc - 0.04)
    conc_at_max = predict_y_concentration(rf_model, bmi, age, max_week)
    if conc_at_max < 0.04:
        return None
    result = minimize_scalar(concentration_diff, bounds=(min_week, max_week), method='bounded')
    if result.success:
        optimal_week = result.x
        predicted_conc = predict_y_concentration(rf_model, bmi, age, optimal_week)
        if predicted_conc >= 0.04:
            for week in np.arange(min_week, optimal_week + 0.1, 0.1):
                if predict_y_concentration(rf_model, bmi, age, week) >= 0.04:
                    return week
        return optimal_week
    return None