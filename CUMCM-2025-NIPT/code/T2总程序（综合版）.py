import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from scipy.optimize import minimize_scalar
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# 设置中文字体
mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.family'] = 'sans-serif'

try:
    chinese_font = FontProperties(fname=r'C:\Windows\Fonts\simhei.ttf')
except:
    chinese_font = FontProperties(family='SimHei')

print("=== 基于随机森林的NIPT时点建议 ===")

# 加载数据
df = pd.read_excel('cleaned_data.xlsx')
print(f"数据加载成功: {df.shape}")

# 选择关键变量并处理缺失值
data = df[['孕妇BMI', '检测孕周_数值', '年龄', 'Y染色体浓度']].dropna()
print(f"有效数据: {data.shape[0]}行")

# 准备特征和目标变量
features = ['孕妇BMI', '检测孕周_数值', '年龄']
X = data[features]
y = data['Y染色体浓度']

# 训练随机森林模型
print("训练随机森林模型...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# 评估模型
y_pred = rf_model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"模型性能: R² = {r2:.3f}, MAE = {mae:.4f}")

def predict_y_concentration(bmi, age, week):
    """使用随机森林预测Y染色体浓度"""
    features = np.array([[bmi, week, age]])
    return rf_model.predict(features)[0]

def predict_y_concentration_with_uncertainty(bmi, age, week, n_samples=100):
    """使用蒙特卡洛方法预测Y染色体浓度的不确定性"""
    predictions = []
    
    # 对输入特征添加小幅扰动进行蒙特卡洛采样
    for _ in range(n_samples):
        # 添加正态分布的噪声
        bmi_noise = np.random.normal(0, 0.5)  # BMI标准差0.5
        age_noise = np.random.normal(0, 1.0)  # 年龄标准差1.0
        week_noise = np.random.normal(0, 0.2)  # 孕周标准差0.2
        
        noisy_features = np.array([[
            max(15, bmi + bmi_noise),  # 确保BMI不低于15
            max(10, week + week_noise),  # 确保孕周不低于10
            max(18, age + age_noise)   # 确保年龄不低于18
        ]])
        
        pred = rf_model.predict(noisy_features)[0]
        predictions.append(pred)
    
    return np.array(predictions)

def monte_carlo_sensitivity_analysis(bmi_range, age_range, week_range, n_samples=50):
    """蒙特卡洛敏感性分析"""
    print("进行蒙特卡洛敏感性分析...")
    
    results = []
    
    # 在参数空间中随机采样
    for _ in tqdm(range(n_samples), desc="蒙特卡洛采样"):
        bmi = np.random.uniform(bmi_range[0], bmi_range[1])
        age = np.random.uniform(age_range[0], age_range[1])
        week = np.random.uniform(week_range[0], week_range[1])
        
        # 获取预测的不确定性
        predictions = predict_y_concentration_with_uncertainty(bmi, age, week, n_samples=20)
        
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
    
    # 分析敏感性
    bmi_correlation = np.corrcoef(sensitivity_df['BMI'], sensitivity_df['预测均值'])[0,1]
    age_correlation = np.corrcoef(sensitivity_df['年龄'], sensitivity_df['预测均值'])[0,1]
    week_correlation = np.corrcoef(sensitivity_df['孕周'], sensitivity_df['预测均值'])[0,1]
    
    print(f"蒙特卡洛敏感性分析结果:")
    print(f"平均预测不确定性: {sensitivity_df['不确定性'].mean():.3f}")
    print(f"最大预测不确定性: {sensitivity_df['不确定性'].max():.3f}")
    print(f"BMI对预测的影响: 相关系数 = {bmi_correlation:.3f}")
    print(f"年龄对预测的影响: 相关系数 = {age_correlation:.3f}")
    print(f"孕周对预测的影响: 相关系数 = {week_correlation:.3f}")
    
    # 添加敏感性统计信息
    sensitivity_stats = {
        'bmi_correlation': bmi_correlation,
        'age_correlation': age_correlation,
        'week_correlation': week_correlation,
        'mean_uncertainty': sensitivity_df['不确定性'].mean(),
        'max_uncertainty': sensitivity_df['不确定性'].max(),
        'std_uncertainty': sensitivity_df['不确定性'].std()
    }
    
    return sensitivity_df, sensitivity_stats

def find_4_percent_week(bmi, age, min_week=10, max_week=25):
    """找到Y染色体浓度达到4%的最早孕周"""
    def concentration_diff(week):
        if week < min_week or week > max_week:
            return float('inf')
        conc = predict_y_concentration(bmi, age, week)
        return abs(conc - 0.04)
    
    # 检查是否能在范围内达到4%
    conc_at_max = predict_y_concentration(bmi, age, max_week)
    if conc_at_max < 0.04:
        return None
    
    # 找到最接近4%的孕周
    result = minimize_scalar(concentration_diff, bounds=(min_week, max_week), method='bounded')
    
    if result.success:
        optimal_week = result.x
        predicted_conc = predict_y_concentration(bmi, age, optimal_week)
        
        # 如果浓度已经达到4%，寻找最早达到的时间
        if predicted_conc >= 0.04:
            for week in np.arange(min_week, optimal_week + 0.1, 0.1):
                if predict_y_concentration(bmi, age, week) >= 0.04:
                    return week
        return optimal_week
    return None

print("计算个体达标时间...")

# 先进行蒙特卡洛敏感性分析
bmi_range = (data['孕妇BMI'].min(), data['孕妇BMI'].max())
age_range = (data['年龄'].min(), data['年龄'].max())
week_range = (data['检测孕周_数值'].min(), data['检测孕周_数值'].max())

sensitivity_df, sensitivity_stats = monte_carlo_sensitivity_analysis(bmi_range, age_range, week_range, n_samples=200)

# 计算达标时间
unique_individuals = data.groupby(['孕妇BMI', '年龄']).first().reset_index()
达标时间_results = []

for idx, row in tqdm(unique_individuals.iterrows(), total=len(unique_individuals)):
    bmi = row['孕妇BMI']
    age = row['年龄']
    达标周 = find_4_percent_week(bmi, age)
    
    if 达标周 is not None:
        验证浓度 = predict_y_concentration(bmi, age, 达标周)
        达标时间_results.append({
            'BMI': bmi,
            '年龄': age,
            '达标孕周': 达标周,
            '达标时浓度': 验证浓度
        })

达标时间_df = pd.DataFrame(达标时间_results)
print(f"计算了 {len(达标时间_df)} 个个体的达标时间")

# 聚类分析
print("进行聚类分析...")
cluster_data = 达标时间_df[['BMI', '达标孕周']].values
scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

# 确定最佳聚类数
silhouette_scores = []
K_range = range(3, 8)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(scaled_data)
    silhouette_avg = silhouette_score(scaled_data, cluster_labels)
    silhouette_scores.append(silhouette_avg)

best_k = K_range[np.argmax(silhouette_scores)]
print(f"最佳聚类数: {best_k}")

# 执行最终聚类
final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20)
达标时间_df['聚类组'] = final_kmeans.fit_predict(scaled_data)

# 合并小样本组
print("合并小样本组...")
group_sizes = 达标时间_df['聚类组'].value_counts()
small_groups = group_sizes[group_sizes < 20].index  # 样本数少于20的组视为小组

print(f"检测到小样本组: {list(small_groups)}")

if len(small_groups) > 0:
    # 对每个小组，找到BMI最接近的大组进行合并
    for small_group in small_groups:
        small_group_data = 达标时间_df[达标时间_df['聚类组'] == small_group]
        small_group_bmi = small_group_data['BMI'].mean()
        
        # 找到BMI最接近的大组
        large_groups = group_sizes[group_sizes >= 20].index
        best_merge_group = None
        min_bmi_diff = float('inf')
        
        for large_group in large_groups:
            large_group_data = 达标时间_df[达标时间_df['聚类组'] == large_group]
            large_group_bmi = large_group_data['BMI'].mean()
            bmi_diff = abs(small_group_bmi - large_group_bmi)
            
            if bmi_diff < min_bmi_diff:
                min_bmi_diff = bmi_diff
                best_merge_group = large_group
        
        if best_merge_group is not None:
            print(f"将组 {small_group} (BMI均值{small_group_bmi:.1f}, {len(small_group_data)}个体) 合并到组 {best_merge_group}")
            达标时间_df.loc[达标时间_df['聚类组'] == small_group, '聚类组'] = best_merge_group

# 重新编号聚类组，使其连续
unique_groups = sorted(达标时间_df['聚类组'].unique())
group_mapping = {old_group: new_group for new_group, old_group in enumerate(unique_groups)}
达标时间_df['聚类组'] = 达标时间_df['聚类组'].map(group_mapping)

print(f"合并后的聚类组数: {len(达标时间_df['聚类组'].unique())}")
final_group_sizes = 达标时间_df['聚类组'].value_counts().sort_index()
print("合并后各组样本数:")
for group_id, size in final_group_sizes.items():
    print(f"  组 {group_id + 1}: {size} 个体")

def predict_based_recommendation(group_data, 达标周_mean):
    """完全基于预测值的建议时间"""
    # 计算该组的BMI特征
    bmi_mean = group_data['BMI'].mean()
    bmi_std = group_data['BMI'].std()
    
    # 基于预测达标时间进行保守调整
    # 根据BMI水平和达标时间的不确定性调整
    base_recommendation = 达标周_mean * 1.15  
    
    # BMI调整：高BMI需要更保守的时间
    bmi_adjustment = max(0, (bmi_mean - 25) * 0.5)  
    
    # 不确定性调整：BMI变异大的组需要更保守
    uncertainty_adjustment = bmi_std * 0.1  # BMI标准差越大，延后越多
    
    final_recommendation = base_recommendation + bmi_adjustment + uncertainty_adjustment
    
    return min(final_recommendation, 28.0), f"基于预测值({len(group_data)}个体，BMI均值{bmi_mean:.1f})"

# 分析各组并给出建议
print("分析各组建议...")
group_summary = []

for group_id in sorted(达标时间_df['聚类组'].unique()):
    group_data = 达标时间_df[达标时间_df['聚类组'] == group_id]
    
    bmi_min = group_data['BMI'].min()
    bmi_max = group_data['BMI'].max()
    bmi_mean = group_data['BMI'].mean()
    达标周_mean = group_data['达标孕周'].mean()
    sample_count = len(group_data)
    
    # 完全基于预测值进行建议
    建议检测时间, 支持信息 = predict_based_recommendation(group_data, 达标周_mean)
    
    group_summary.append({
        'BMI组': f'组 {group_id + 1}',
        'BMI范围': f'[{bmi_min:.1f}, {bmi_max:.1f}]',
        '样本数量': sample_count,
        '平均BMI': bmi_mean,
        '预测平均达标时间': 达标周_mean,
        '基于预测的建议时点': 建议检测时间,
        '支持信息': 支持信息
    })

# 创建结果汇总表
summary_df = pd.DataFrame(group_summary)

print("\n=== 最终结果 ===")
print(summary_df[['BMI组', 'BMI范围', '样本数量', '平均BMI', '预测平均达标时间', 
                  '基于预测的建议时点', '支持信息']].to_string(index=False, float_format='%.3f'))

# 保存结果
summary_df.to_excel('final_bmi_groups_analysis.xlsx', index=False)
print(f"\n结果已保存至: final_bmi_groups_analysis.xlsx")

# ======= 三个核心可视化 =======

# 1. 蒙特卡洛敏感性分析可视化（根据第一张参考图）
print("\n生成蒙特卡洛敏感性分析图...")

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# 左上：蒙特卡洛预测分布直方图
demo_bmi, demo_age, demo_week = 30.0, 28, 15
mc_predictions = predict_y_concentration_with_uncertainty(demo_bmi, demo_age, demo_week, n_samples=500)
base_prediction = predict_y_concentration(demo_bmi, demo_age, demo_week)

ax1.hist(mc_predictions, bins=50, alpha=0.7, color='lightblue', edgecolor='black', density=True)
ax1.axvline(base_prediction, color='orange', linestyle='--', linewidth=2, label=f'基线预测: {base_prediction:.4f}')
ax1.axvline(np.mean(mc_predictions), color='red', linestyle='--', linewidth=2, label=f'蒙特卡洛均值: {np.mean(mc_predictions):.4f}')
ax1.axvline(0.04, color='green', linestyle='--', linewidth=2, label='4%阈值')
ax1.set_xlabel('Y染色体浓度预测值', fontproperties=chinese_font, fontsize=12)
ax1.set_ylabel('频次', fontproperties=chinese_font, fontsize=12)
ax1.set_title(f'蒙特卡洛预测分布 (BMI={demo_bmi}, 年龄={demo_age}, 孕周={demo_week})', fontproperties=chinese_font, fontsize=14)
ax1.legend(prop=chinese_font, fontsize=10)
ax1.grid(True, alpha=0.3)

# 右上：预测不确定性随BMI变化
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

# 左下：预测不确定性随孕周变化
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

# 右下：敏感性分析散点图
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

# 2. BMI分组预测vs实际散点对比（根据第二张参考图）
print("生成BMI分组预测vs实际对比图...")

# 生成预测与实际值对比数据
prediction_comparison = []
for idx, row in data.iterrows():
    actual_conc = row['Y染色体浓度']
    predicted_conc = predict_y_concentration(row['孕妇BMI'], row['年龄'], row['检测孕周_数值'])
    
    prediction_comparison.append({
        'BMI': row['孕妇BMI'],
        '检测孕周': row['检测孕周_数值'],
        '实际浓度': actual_conc,
        '预测浓度': predicted_conc,
        '预测误差': abs(actual_conc - predicted_conc)
    })

pred_df = pd.DataFrame(prediction_comparison)

# 按BMI分为4组进行散点图比较
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

# 将数据按BMI分为4组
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
    ax.scatter(group_data['实际浓度'], group_data['预测浓度'], 
               alpha=0.6, s=30, color=color)
    
    # 绘制y=x线
    min_val = min(group_data['实际浓度'].min(), group_data['预测浓度'].min())
    max_val = max(group_data['实际浓度'].max(), group_data['预测浓度'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    
    # 绘制4%阈值线
    ax.axhline(y=0.04, color='g', linestyle='--', alpha=0.7)
    ax.axvline(x=0.04, color='g', linestyle='--', alpha=0.7)
    
    ax.set_xlabel('实际Y染色体浓度', fontproperties=chinese_font, fontsize=12)
    ax.set_ylabel('预测Y染色体浓度', fontproperties=chinese_font, fontsize=12)
    ax.set_title(label, fontproperties=chinese_font, fontsize=14)
    ax.grid(True, alpha=0.3)
    
    # 计算该组的R²和MAE
    group_r2 = r2_score(group_data['实际浓度'], group_data['预测浓度'])
    group_mae = mean_absolute_error(group_data['实际浓度'], group_data['预测浓度'])
    
    # 注意：在左上角显示R²值（确保上标显示）
    ax.text(0.02, 0.95, f'$R^2$ = {group_r2:.3f}\nMAE = {group_mae:.4f}\nN = {len(group_data)}', 
            transform=ax.transAxes, bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.8),
            verticalalignment='top', fontsize=10)

plt.tight_layout()
plt.savefig('bmi_groups_prediction_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 最佳时间验证（根据第三张参考图）
print("生成最佳时间验证图...")

fig, ax = plt.subplots(figsize=(18, 10))

# 绘制实际数据散点图
target_data = data[data['Y染色体浓度'] >= 0.04]
non_target_data = data[data['Y染色体浓度'] < 0.04]

ax.scatter(target_data['检测孕周_数值'], target_data['Y染色体浓度'], 
           color='green', alpha=0.6, s=30, label='实际浓度 ≥ 4%')
ax.scatter(non_target_data['检测孕周_数值'], non_target_data['Y染色体浓度'], 
           color='red', alpha=0.6, s=30, label='实际浓度 < 4%')

# 绘制预测曲线（针对不同BMI组）
week_range = np.linspace(10, 26, 100)
colors = ['blue', 'orange', 'purple', 'gray']

for i, (_, group_info) in enumerate(summary_df.iterrows()):
    group_data = 达标时间_df[达标时间_df['聚类组'] == i]
    if len(group_data) == 0:
        continue
        
    bmi_mean = group_info['平均BMI']
    age_mean = data['年龄'].mean()
    
    # 为该组生成预测曲线
    group_predictions = []
    for week in week_range:
        pred = predict_y_concentration(bmi_mean, age_mean, week)
        group_predictions.append(pred)
    
    color = colors[i % len(colors)]
    ax.plot(week_range, group_predictions, color=color, linewidth=3, 
            label=f'组{i+1} (BMI均值{bmi_mean:.1f})')
    
    # 标记建议检测时点
    recommended_week = group_info['基于预测的建议时点']
    recommended_conc = predict_y_concentration(bmi_mean, age_mean, recommended_week)
    ax.plot(recommended_week, recommended_conc, color=color, marker='s', 
            markersize=12, markeredgecolor='black', markeredgewidth=2)
    
    # 添加建议时点的文本标注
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