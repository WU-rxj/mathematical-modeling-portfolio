import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)

def comprehensive_sensitivity_analysis(df, n_simulations=1000):
    # 1. 数据准备
    relevant_columns = ['年龄', '身高', '体重', '孕妇BMI', 'Y染色体浓度', '检测孕周_数值']
    df_analysis = df[relevant_columns].dropna()
    df_male = df_analysis[df_analysis['Y染色体浓度'] > 0.01].copy()

    print(f"分析样本数: {len(df_male)}")
    if len(df_male) < 10:
        print("!!! 警告: 有效样本过少，分析结果可能不可靠。")
        return None

    # 2. 建立预测模型
    features = ['年龄', '身高', '体重', '孕妇BMI', '检测孕周_数值']
    X = df_male[features]
    y = df_male['Y染色体浓度']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    y_pred = rf_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"随机森林模型性能: R² = {r2:.3f}, MAE = {mae:.4f}")

    # 3. 特征重要性分析
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n特征重要性排序:")
    for _, row in feature_importance.iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    # 4. 相关性分析
    correlation_analysis = {}
    for feature in features:
        pearson_corr, pearson_p = pearsonr(df_male[feature], df_male['Y染色体浓度'])
        spearman_corr, spearman_p = spearmanr(df_male[feature], df_male['Y染色体浓度'])

        correlation_analysis[feature] = {
            'pearson_corr': pearson_corr,
            'pearson_p': pearson_p,
            'spearman_corr': spearman_corr,
            'spearman_p': spearman_p
        }

    # 5. 蒙特卡洛敏感性分析
    def predict_y_concentration_with_uncertainty(features_dict, n_samples=100):
        """使用蒙特卡洛方法预测Y染色体浓度的不确定性"""
        predictions = []
        for _ in range(n_samples):
            noisy_features = features_dict.copy()
            for feature in features:
                if feature in noisy_features:
                    std_dev = df_male[feature].std() * 0.05 
                    noise = np.random.normal(0, std_dev)
                    noisy_features[feature] += noise
            feature_df = pd.DataFrame([noisy_features], columns=features)
            pred = rf_model.predict(feature_df)[0]
            predictions.append(pred)
        return np.array(predictions)

    # 6. 进行蒙特卡洛敏感性分析
    print(f"\n进行 {n_simulations} 次蒙特卡洛敏感性分析...")
    mc_results = []
    for _ in tqdm(range(n_simulations), desc="蒙特卡洛采样"):
        sample_features = {}
        for feature in features:
            min_val = df_male[feature].quantile(0.1)
            max_val = df_male[feature].quantile(0.9)
            sample_features[feature] = np.random.uniform(min_val, max_val)
        
        predictions = predict_y_concentration_with_uncertainty(sample_features, n_samples=50)
        mean_pred = np.mean(predictions)
        std_pred = np.std(predictions)

        result = sample_features.copy()
        result.update({
            '预测均值': mean_pred,
            '预测标准差': std_pred,
            '相对不确定性': std_pred / mean_pred if mean_pred > 0 else 0,
            '达标概率': np.mean(predictions >= 0.04)
        })
        mc_results.append(result)

    mc_df = pd.DataFrame(mc_results)

    # 7. 创建综合可视化
    fig = plt.figure(figsize=(20, 16))

    ax1 = plt.subplot(3, 4, 1)
    sns.barplot(data=feature_importance, x='importance', y='feature', palette='viridis', ax=ax1)
    ax1.set_title('随机森林特征重要性', fontsize=14, fontweight='bold')
    ax1.set_xlabel('重要性')
    ax1.set_ylabel('')

    ax2 = plt.subplot(3, 4, 2)
    corr_matrix = df_male[features + ['Y染色体浓度']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, square=True, ax=ax2)
    ax2.set_title('特征相关性矩阵', fontsize=14, fontweight='bold')

    ax4 = plt.subplot(3, 4, 3)
    ax4.hist(mc_df['相对不确定性'], bins=30, alpha=0.7, color='orange', edgecolor='black')
    ax4.axvline(mc_df['相对不确定性'].mean(), color='red', linestyle='--', label=f'均值: {mc_df["相对不确定性"].mean():.3f}')
    ax4.set_xlabel('相对不确定性')
    ax4.set_ylabel('频次')
    ax4.set_title('预测不确定性分布', fontsize=14, fontweight='bold')
    ax4.legend()

    for i, feature in enumerate(features[:4]):
        ax = plt.subplot(3, 4, 5 + i)
        scatter = ax.scatter(mc_df[feature], mc_df['相对不确定性'], alpha=0.6, c=mc_df['达标概率'], cmap='viridis', s=20)
        ax.set_xlabel(feature)
        ax.set_ylabel('相对不确定性')
        ax.set_title(f'{feature}敏感性', fontsize=12)
        plt.colorbar(scatter, ax=ax, label='达标概率')
        
        corr, _ = pearsonr(mc_df[feature], mc_df['相对不确定性'])
        ax.text(0.05, 0.95, f'相关系数: {corr:.3f}', transform=ax.transAxes, va='top', bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8))

    ax11 = plt.subplot(3, 4, 4)
    y_pred_full = rf_model.predict(X)
    ax11.scatter(y, y_pred_full, alpha=0.6, s=20)
    min_val = min(y.min(), y_pred_full.min())
    max_val = max(y.max(), y_pred_full.max())
    ax11.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    ax11.axhline(y=0.04, color='g', linestyle='--', alpha=0.7, label='4%阈值')
    ax11.axvline(x=0.04, color='g', linestyle='--', alpha=0.7)
    ax11.set_xlabel('实际值')
    ax11.set_ylabel('预测值')
    ax11.set_title(f'预测准确性 (R^2={r2:.3f})', fontsize=12, fontweight='bold')
    ax11.legend()

    plt.tight_layout()
    plt.savefig('comprehensive_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    print("\n综合敏感性分析图已保存至: comprehensive_sensitivity_analysis.png")

    print("\n相关性分析结果:")
    for feature, corr_data in correlation_analysis.items():
        print(f"  {feature}:")
        print(f"    Pearson相关系数: {corr_data['pearson_corr']:.3f} (p={corr_data['pearson_p']:.3f})")
        print(f"    Spearman相关系数: {corr_data['spearman_corr']:.3f} (p={corr_data['spearman_p']:.3f})")

    return {
        'model_performance': {'r2': r2, 'mae': mae},
        'feature_importance': feature_importance,
        'correlation_analysis': correlation_analysis,
        'mc_results': mc_df,
    }

def run_monte_carlo_pca_simulation(df, n_simulations=1000, error_magnitude=0.05):

    relevant_columns = ['年龄', '身高', '体重', '孕妇BMI', 'Y染色体的Z值']
    df_clean = df[relevant_columns].copy().dropna()
    df_male = df_clean[df_clean['Y染色体的Z值'] > -1.0].copy()

    features_pca = ['年龄', '身高', '体重', '孕妇BMI']
    X_raw = df_male[features_pca]

    scaler_base = StandardScaler()
    X_scaled_base = scaler_base.fit_transform(X_raw)
    pca_base = PCA(n_components=3)
    pca_base.fit(X_scaled_base)
    base_explained_variance = pca_base.explained_variance_ratio_

    print(f"--- 开始进行 {n_simulations} 次蒙特卡洛模拟... ---")
    simulation_results = []
    error_std = X_raw.std().values * error_magnitude

    for i in tqdm(range(n_simulations), desc="PCA模拟"):
        noise = np.random.normal(0, error_std, X_raw.shape)
        X_noisy = X_raw + noise
        scaler_sim = StandardScaler()
        X_scaled_sim = scaler_sim.fit_transform(X_noisy)
        pca_sim = PCA(n_components=3)
        pca_sim.fit(X_scaled_sim)
        simulation_results.append(pca_sim.explained_variance_ratio_)

    results_array = np.array(simulation_results)
    mean_variance = results_array.mean(axis=0)
    std_variance = results_array.std(axis=0)

    print(f"模拟平均方差解释比例: {np.round(mean_variance, 4)}")
    print(f"模拟方差解释比例标准差: {np.round(std_variance, 4)}")

    fig, ax = plt.subplots(figsize=(12, 8))
    pc_labels = [f'PC{i+1}' for i in range(len(base_explained_variance))]

    bars = ax.bar(pc_labels, base_explained_variance,
                  yerr=std_variance, capsize=5, color='skyblue',
                  edgecolor='black', label='原始数据的方差解释比例')

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, height, f'{height:.2%}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_title(f'蒙特卡洛模拟对PCA方差解释比例的影响 (N={n_simulations})', fontsize=18, fontweight='bold')
    ax.set_xlabel('主成分', fontsize=14)
    ax.set_ylabel('方差解释比例', fontsize=14)
    ax.set_ylim(0, max(base_explained_variance) * 1.4)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig("monte_carlo_pca_simulation.png", dpi=300)
    
if __name__ == "__main__":

    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    print("--- 已成功设置中文字体 'SimHei' ---")

    df = pd.read_excel("cleaned_data.xlsx",sheet_name="Sheet1")

    print("\n" +" 1. 执行PCA蒙特卡洛模拟 " )
    run_monte_carlo_pca_simulation(df, n_simulations=1000)

    print("\n" + " 2. 执行综合敏感性分析 " )
    results = comprehensive_sensitivity_analysis(df, n_simulations=500)

    if results:
        print("\n" + " 3. 保存详细分析结果 ")
        results['feature_importance'].to_excel('feature_importance_analysis.xlsx', index=False)
        results['mc_results'].to_excel('monte_carlo_sensitivity_results.xlsx', index=False)