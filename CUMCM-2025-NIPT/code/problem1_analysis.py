import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
df = pd.read_excel('数据处理.xlsx')  # 使用清洗后的数据

# 查看数据基本信息
print("数据形状:", df.shape)
print("\n前5行数据:")
print(df.head())
print("\n数据列名:")
print(df.columns.tolist())

# 选择数值型列进行相关性分析
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
print("\n数值型列:", numeric_columns)

# 计算相关性矩阵
correlation_matrix = df[numeric_columns].corr(method='pearson')

# 绘制相关性热力图
plt.figure(figsize=(16, 14))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('变量相关性热力图')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
plt.show()

# 特别关注与Y染色体浓度的相关性
y_corr = correlation_matrix['Y染色体浓度'].sort_values(ascending=False)
print("\n与Y染色体浓度的相关性:")
print(y_corr)

# 选择主要特征（基于题目要求）
key_features = ['检测孕周_数值', '孕妇BMI', '孕妇年龄']

# 准备建模数据
X = df[key_features]
y = df['Y染色体浓度']

# 添加常数项
X_with_const = sm.add_constant(X)

# 建立多元线性回归模型
print("\n=== 多元线性回归模型 ===")
model = sm.OLS(y, X_with_const).fit()

# 显示回归结果
print(model.summary())

# 显著性检验
print("\n=== 显著性检验结果 ===")
print(f"整体F检验 p值: {model.f_pvalue:.6f}")
print(f"模型整体{'显著' if model.f_pvalue < 0.05 else '不显著'} (α=0.05)")

print(f"\nR²: {model.rsquared:.4f}")
print(f"调整R²: {model.rsquared_adj:.4f}")

print(f"\n各系数显著性检验:")
for var, pval in model.pvalues.items():
    significance = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
    print(f"{var:15s}: p = {pval:.6f} {significance}")

# 回归方程
print(f"\n=== 回归方程 ===")
equation = "Y染色体浓度 = "
for i, (var_name, coef) in enumerate(zip(model.params.index, model.params)):
    if i == 0:
        equation += f"{coef:.4f}"
    else:
        sign = "+" if coef >= 0 else ""
        equation += f" {sign}{coef:.4f}×{var_name}"
print(equation)

# 模型诊断
residuals = model.resid
fitted_values = model.fittedvalues

# 绘制预测值与真实值对比图
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.scatter(fitted_values, y, alpha=0.5)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'k--', lw=2)
plt.xlabel('拟合值')
plt.ylabel('真实值')
plt.title('拟合值 vs 真实值')

plt.subplot(2, 2, 2)
plt.scatter(fitted_values, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='-')
plt.xlabel('拟合值')
plt.ylabel('残差')
plt.title('残差图')

plt.subplot(2, 2, 3)
stats.probplot(residuals, dist="norm", plot=plt)
plt.title('残差Q-Q图')

plt.subplot(2, 2, 4)
plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
plt.xlabel('残差')
plt.ylabel('频数')
plt.title('残差分布')

plt.tight_layout()
plt.savefig('regression_diagnostics.png', dpi=300)
plt.show()

# 残差正态性检验
shapiro_stat, shapiro_p = stats.shapiro(residuals)
print(f"\n残差正态性检验 (Shapiro-Wilk):")
print(f"统计量: {shapiro_stat:.4f}, p值: {shapiro_p:.6f}")
print(f"结论: {'残差服从正态分布' if shapiro_p > 0.05 else '残差不服从正态分布'} (α=0.05)")

# 系数重要性（基于t统计量）
coef_importance = pd.DataFrame({
    'feature': model.params.index,
    'coefficient': model.params.values,
    't_statistic': abs(model.tvalues.values),
    'p_value': model.pvalues.values
}).sort_values('t_statistic', ascending=False)

print("\n系数重要性 (基于|t统计量|):")
print(coef_importance)

# 分析孕周和BMI对Y染色体浓度的影响
# 使用线性回归模型进行预测分析
bmi_range = np.linspace(df['孕妇BMI'].min(), df['孕妇BMI'].max(), 50)
gestational_week_range = np.linspace(df['检测孕周_数值'].min(), df['检测孕周_数值'].max(), 50)

# 固定年龄为均值
mean_age = df['孕妇年龄'].mean()

# 创建预测网格
bmi_grid, week_grid = np.meshgrid(bmi_range, gestational_week_range)
grid_predictions = np.zeros_like(bmi_grid)

for i in range(bmi_grid.shape[0]):
    for j in range(bmi_grid.shape[1]):
        # 创建特征向量 [const, 孕周, BMI, 年龄]
        features = np.array([1, week_grid[i, j], bmi_grid[i, j], mean_age])
        grid_predictions[i, j] = np.dot(model.params.values, features)

# 绘制3D表面图
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(bmi_grid, week_grid, grid_predictions, cmap='viridis', alpha=0.8)
ax.set_xlabel('孕妇BMI')
ax.set_ylabel('检测孕周')
ax.set_zlabel('预测Y染色体浓度')
ax.set_title('Y染色体浓度与BMI和孕周的关系')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
plt.tight_layout()
plt.savefig('3d_surface_plot.png', dpi=300)
plt.show()

# 分析特定BMI分组下的Y染色体浓度随孕周的变化
bmi_groups = [
    (20, 25),
    (25, 30),
    (30, 35),
    (35, 40),
    (40, 45)
]

plt.figure(figsize=(12, 8))
weeks = np.linspace(df['检测孕周_数值'].min(), df['检测孕周_数值'].max(), 100)

for bmi_min, bmi_max in bmi_groups:
    bmi_mid = (bmi_min + bmi_max) / 2
    predictions = []
    
    for week in weeks:
        # 创建特征向量 [const, 孕周, BMI, 年龄]
        features = np.array([1, week, bmi_mid, mean_age])
        predictions.append(np.dot(model.params.values, features))
    
    plt.plot(weeks, predictions, label=f'BMI {bmi_min}-{bmi_max}')

plt.axhline(y=0.04, color='r', linestyle='--', label='4%阈值')
plt.xlabel('孕周')
plt.ylabel('预测Y染色体浓度')
plt.title('不同BMI分组下Y染色体浓度随孕周变化')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('y_concentration_vs_weeks_by_bmi.png', dpi=300)
plt.show()

# 保存回归结果
results_df = pd.DataFrame({
    '变量': model.params.index,
    '系数': model.params.values,
    '标准误': model.bse.values,
    't统计量': model.tvalues.values,
    'p值': model.pvalues.values,
    '95%置信区间下限': model.conf_int()[0].values,
    '95%置信区间上限': model.conf_int()[1].values
})

model_stats = pd.DataFrame({
    '指标': ['R²', '调整R²', 'F统计量', 'F检验p值', '样本量'],
    '数值': [model.rsquared, model.rsquared_adj, model.fvalue, model.f_pvalue, len(y)]
})

with pd.ExcelWriter('problem1_regression_results.xlsx') as writer:
    results_df.to_excel(writer, sheet_name='回归系数', index=False)
    model_stats.to_excel(writer, sheet_name='模型统计量', index=False)

print("\n结果已保存到 problem1_regression_results.xlsx")