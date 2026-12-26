import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error

def plot_monte_carlo(mc_predictions, base_prediction, chinese_font):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(mc_predictions, bins=50, alpha=0.7, color='lightblue', edgecolor='black', density=True)
    ax.axvline(base_prediction, color='orange', linestyle='--', linewidth=2, label=f'基线预测: {base_prediction:.4f}')
    ax.axvline(np.mean(mc_predictions), color='red', linestyle='--', linewidth=2, label=f'蒙特卡洛均值: {np.mean(mc_predictions):.4f}')
    ax.axvline(0.04, color='green', linestyle='--', linewidth=2, label='4%阈值')
    ax.set_xlabel('Y染色体浓度预测值', fontproperties=chinese_font, fontsize=12)
    ax.set_ylabel('频次', fontproperties=chinese_font, fontsize=12)
    ax.set_title('蒙特卡洛预测分布', fontproperties=chinese_font, fontsize=14)
    ax.legend(prop=chinese_font, fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('monte_carlo_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_monte_carlo_sensitivity(sensitivity_df, demo_bmi, demo_age, demo_week, 
                               mc_predictions, base_prediction, chinese_font):
    """绘制蒙特卡洛敏感性分析图"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    ax1.hist(mc_predictions, bins=50, alpha=0.7, color='lightblue', edgecolor='black', density=True)
    ax1.axvline(base_prediction, color='orange', linestyle='--', linewidth=2, 
                label=f'基线预测: {base_prediction:.4f}')
    ax1.axvline(np.mean(mc_predictions), color='red', linestyle='--', linewidth=2, 
                label=f'蒙特卡洛均值: {np.mean(mc_predictions):.4f}')
    ax1.axvline(0.04, color='green', linestyle='--', linewidth=2, label='4%阈值')
    ax1.set_xlabel('Y染色体浓度预测值', fontproperties=chinese_font, fontsize=12)
    ax1.set_ylabel('频次', fontproperties=chinese_font, fontsize=12)
    ax1.set_title(f'蒙特卡洛预测分布 (BMI={demo_bmi}, 年龄={demo_age}, 孕周={demo_week})', 
                  fontproperties=chinese_font, fontsize=14)
    ax1.legend(prop=chinese_font, fontsize=10)
    ax1.grid(True, alpha=0.3)

    bmi_range_test = np.linspace(25, 45, 20)
    uncertainties = []
    for test_bmi in bmi_range_test:
        test_predictions = predict_y_concentration_with_uncertainty(test_bmi, demo_age, demo_week, n_samples=100)
        uncertainty = np.std(test_predictions) / np.mean(test_predictions) if np.mean(test_predictions) > 0 else 0
        uncertainties.append(uncertainty)
    
    ax2.plot(bmi_range_test, uncertainties, 'b-o', linewidth=2, markersize=6)
    ax2.set_xlabel('BMI', fontproperties=chinese_font, fontsize=12)
    ax2.set_ylabel('相对不确定性 (CV)', fontproperties=chinese_font, fontsize=12)
    ax2.set_title('预测不确定性随BMI变化', fontproperties=chinese_font, fontsize=14)
    ax2.grid(True, alpha=0.3)

    week_range_test = np.linspace(10, 25, 20)
    week_uncertainties = []
    for test_week in week_range_test:
        test_predictions = predict_y_concentration_with_uncertainty(demo_bmi, demo_age, test_week, n_samples=100)
        uncertainty = np.std(test_predictions) / np.mean(test_predictions) if np.mean(test_predictions) > 0 else 0
        week_uncertainties.append(uncertainty)

    ax3.plot(week_range_test, week_uncertainties, 'g-o', linewidth=2, markersize=6)
    ax3.set_xlabel('孕周', fontproperties=chinese_font, fontsize=12)
    ax3.set_ylabel('相对不确定性 (CV)', fontproperties=chinese_font, fontsize=12)
    ax3.set_title('预测不确定性随孕周变化', fontproperties=chinese_font, fontsize=14)
    ax3.grid(True, alpha=0.3)

    scatter = ax4.scatter(sensitivity_df['BMI'], sensitivity_df['不确定性'],
                         alpha=0.6, c=sensitivity_df['孕周'], cmap='viridis', s=50)
    colorbar = plt.colorbar(scatter, ax=ax4)
    colorbar.set_label('孕周', fontproperties=chinese_font, fontsize=12)
    ax4.set_xlabel('BMI', fontproperties=chinese_font, fontsize=12)
    ax4.set_ylabel('预测不确定性', fontproperties=chinese_font, fontsize=12)
    ax4.set_title('蒙特卡洛敏感性分析结果', fontproperties=chinese_font, fontsize=14)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('monte_carlo_sensitivity_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_bmi_groups_comparison(data, pred_df, chinese_font):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    bmi_quartiles = np.percentile(pred_df['BMI'], [25, 50, 75])
    bmi_groups = []
    bmi_labels = []

    bmi_groups.append(pred_df[pred_df['BMI'] <= bmi_quartiles[0]])
    bmi_labels.append(f'低BMI组 (≤{bmi_quartiles[0]:.1f})')

    bmi_groups.append(pred_df[(pred_df['BMI'] > bmi_quartiles[0]) & (pred_df['BMI'] <= bmi_quartiles[1])])
    bmi_labels.append(f'中低BMI组 ({bmi_quartiles[0]:.1f}-{bmi_quartiles[1]:.1f})')

    bmi_groups.append(pred_df[(pred_df['BMI'] > bmi_quartiles[1]) & (pred_df['BMI'] <= bmi_quartiles[2])])
    bmi_labels.append(f'中高BMI组 ({bmi_quartiles[1]:.1f}-{bmi_quartiles[2]:.1f})')

    bmi_groups.append(pred_df[pred_df['BMI'] > bmi_quartiles[2]])
    bmi_labels.append(f'高BMI组 (>{bmi_quartiles[2]:.1f})')

    colors = ['blue', 'green', 'orange', 'red']

    for i, (group_data, label, color) in enumerate(zip(bmi_groups, bmi_labels, colors)):
        if len(group_data) == 0:
            continue
            
        ax = axes[i]
        ax.scatter(group_data['实际浓度'], group_data['预测浓度'], alpha=0.6, s=30, color=color)
        
        min_val = min(group_data['实际浓度'].min(), group_data['预测浓度'].min())
        max_val = max(group_data['实际浓度'].max(), group_data['预测浓度'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        
        ax.axhline(y=0.04, color='g', linestyle='--', alpha=0.7)
        ax.axvline(x=0.04, color='g', linestyle='--', alpha=0.7)
        
        ax.set_xlabel('实际Y染色体浓度', fontproperties=chinese_font, fontsize=12)
        ax.set_ylabel('预测Y染色体浓度', fontproperties=chinese_font, fontsize=12)
        ax.set_title(label, fontproperties=chinese_font, fontsize=14)
        ax.grid(True, alpha=0.3)
        
        group_r2 = r2_score(group_data['实际浓度'], group_data['预测浓度'])
        group_mae = mean_absolute_error(group_data['实际浓度'], group_data['预测浓度'])
        
        ax.text(0.02, 0.95, f'$R^2$ = {group_r2:.3f}\nMAE = {group_mae:.4f}\nN = {len(group_data)}',
                transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8),
                verticalalignment='top', fontsize=10)

    plt.tight_layout()
    plt.savefig('bmi_groups_prediction_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_optimal_time_validation(data, summary_df, 达标时间_df, predict_y_concentration, chinese_font):
    """绘制最佳时间验证图"""
    fig, ax = plt.subplots(figsize=(18, 10))

    target_data = data[data['Y染色体浓度'] >= 0.04]
    non_target_data = data[data['Y染色体浓度'] < 0.04]

    ax.scatter(target_data['检测孕周_数值'], target_data['Y染色体浓度'],
               color='green', alpha=0.6, s=30, label='实际浓度 ≥ 4%')
    ax.scatter(non_target_data['检测孕周_数值'], non_target_data['Y染色体浓度'],
               color='red', alpha=0.6, s=30, label='实际浓度 < 4%')

    week_range = np.linspace(10, 26, 100)
    colors = ['blue', 'orange', 'purple', 'gray']

    for i, (_, group_info) in enumerate(summary_df.iterrows()):
        group_data = 达标时间_df[达标时间_df['聚类组'] == i]
        if len(group_data) == 0:
            continue
            
        bmi_mean = group_info['平均BMI']
        age_mean = data['年龄'].mean()
        
        group_predictions = []
        for week in week_range:
            pred = predict_y_concentration(bmi_mean, age_mean, week)
            group_predictions.append(pred)
        
        color = colors[i % len(colors)]
        ax.plot(week_range, group_predictions, color=color, linewidth=3,
                label=f'组{i+1} (BMI均值{bmi_mean:.1f})')
        
        recommended_week = group_info['基于预测的建议时点']
        recommended_conc = predict_y_concentration(bmi_mean, age_mean, recommended_week)
        ax.plot(recommended_week, recommended_conc, color=color, marker='s',
                markersize=12, markeredgecolor='black', markeredgewidth=2)
        
        ax.annotate(f'{recommended_week:.1f}周',
                    xy=(recommended_week, recommended_conc),
                    xytext=(recommended_week + 0.5, recommended_conc + 0.005),
                    fontproperties=chinese_font, fontsize=12,
                    arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    ax.axhline(y=0.04, color='orange', linestyle='--', linewidth=2, label='4%阈值')
    ax.axvline(x=10, color='green', linestyle=':', linewidth=2, alpha=0.7, label='最佳NIPT时间: 10周')
    ax.fill_between([10, 26], 0, 0.04, alpha=0.2, color='red', label='< 4% (不达标风险区)')

    ax.set_xlabel('孕周', fontproperties=chinese_font, fontsize=14)
    ax.set_ylabel('Y染色体浓度', fontproperties=chinese_font, fontsize=14)
    ax.set_title('BMI分组NIPT时点建议：最佳时间验证', fontproperties=chinese_font, fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(prop=chinese_font, loc='upper left', fontsize=10)

    ax.set_xlim(10, 26)
    ax.set_ylim(0, 0.15)
    plt.tight_layout()
    plt.savefig('optimal_time_validation.png', dpi=300, bbox_inches='tight')
    plt.show()
