import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

warnings.filterwarnings('ignore')
mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['font.family'] = 'sans-serif'
try:
    chinese_font = FontProperties(fname=r'C:\Windows\Fonts\simhei.ttf')
except:
    chinese_font = FontProperties(family='SimHei')
sns.set_style("whitegrid")
sns.set_context("notebook", font_scale=1.2, rc={"lines.linewidth": 2.5})

df = pd.read_excel('cleaned_data.xlsx')

data = df[['孕妇BMI', '检测孕周_数值', '年龄', 'Y染色体浓度']].dropna()

data['个体ID'] = (data['孕妇BMI'].round(1)*100 + data['年龄']).astype(int)

data['week_sq'] = data['检测孕周_数值']**2
data['week_cb'] = data['检测孕周_数值']**3
data['bmi_sq'] = data['孕妇BMI']**2
data['bmi_cb'] = data['孕妇BMI']**3
data['age_sq'] = data['年龄']**2
data['age_cb'] = data['年龄']**3
data['week_bmi'] = data['检测孕周_数值'] * data['孕妇BMI']

model_formula = """Y染色体浓度 ~ 检测孕周_数值 + week_sq + week_cb + 孕妇BMI + bmi_sq + bmi_cb + 年龄 + age_sq + age_cb + week_bmi"""

mixed_full_model = smf.mixedlm(
    model_formula, 
    data, 
    groups=data['个体ID'],
    re_formula="~检测孕周_数值 + 孕妇BMI + 年龄" 
)
mixed_full_result = mixed_full_model.fit(method='powell')

# 计算R²和RMSE
def calculate_r2_rmse(model_result, data, response_var):
    """计算混合效应模型的R²和RMSE"""
    y_pred = model_result.predict(data)
    y_true = data[response_var]

    total_var = np.var(y_true)
    residual_var = np.var(y_true - y_pred)

    marginal_r2 = 1 - residual_var / total_var

    if hasattr(model_result, 'cov_re'):
        if np.isscalar(model_result.cov_re):
            re_var = model_result.cov_re
        else:
            re_var = np.trace(model_result.cov_re)
        
        conditional_r2 = 1 - residual_var / (total_var + re_var)
    else:
        conditional_r2 = marginal_r2

    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    
    return marginal_r2, conditional_r2, rmse, y_pred

marginal_r2, conditional_r2, rmse, y_pred = calculate_r2_rmse(mixed_full_result, data, 'Y染色体浓度')

print(f"边际R² = {marginal_r2:.4f}")
print(f"条件R² = {conditional_r2:.4f}")
print(f"RMSE = {rmse:.4f}")

fig = plt.figure(figsize=(20, 12))
gs = fig.add_gridspec(2, 3)

def set_chinese_labels(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontproperties=chinese_font, fontsize=12)
    ax.set_ylabel(ylabel, fontproperties=chinese_font, fontsize=12)
    ax.set_title(title, fontproperties=chinese_font, fontsize=14, fontweight='bold')

# 1. 实际值 vs 预测值散点图
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(data['Y染色体浓度'], y_pred, alpha=0.6, s=30, color='blue')
ax1.plot([data['Y染色体浓度'].min(), data['Y染色体浓度'].max()], 
         [data['Y染色体浓度'].min(), data['Y染色体浓度'].max()], 
         'r--', linewidth=2)
set_chinese_labels(ax1, '实际Y染色体浓度', '预测Y染色体浓度', '实际值 vs 预测值散点图')
ax1.grid(True, linestyle='--', alpha=0.7)

# 2. 孕周与Y染色体浓度（三次曲线）
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(data['检测孕周_数值'], data['Y染色体浓度'], alpha=0.6, s=30, color='lightblue')

# 添加三次多项式拟合曲线
x_week = np.linspace(data['检测孕周_数值'].min(), data['检测孕周_数值'].max(), 100)
X_week = sm.add_constant(np.column_stack((x_week, x_week**2, x_week**3)))
week_model = sm.OLS(data['Y染色体浓度'], sm.add_constant(np.column_stack((data['检测孕周_数值'], data['week_sq'], data['week_cb'])))).fit()
y_week_pred = week_model.predict(X_week)
ax2.plot(x_week, y_week_pred, 'r-', linewidth=2)
set_chinese_labels(ax2, '检测孕周', 'Y染色体浓度', '孕周与Y染色体浓度三次曲线关系')
ax2.grid(True, linestyle='--', alpha=0.7)

# 3. BMI与Y染色体浓度（三次曲线）
ax3 = fig.add_subplot(gs[0, 2])
ax3.scatter(data['孕妇BMI'], data['Y染色体浓度'], alpha=0.6, s=30, color='lightgreen')

# 添加三次多项式拟合曲线
x_bmi = np.linspace(data['孕妇BMI'].min(), data['孕妇BMI'].max(), 100)
X_bmi = sm.add_constant(np.column_stack((x_bmi, x_bmi**2, x_bmi**3)))
bmi_model = sm.OLS(data['Y染色体浓度'], 
                  sm.add_constant(np.column_stack((
                      data['孕妇BMI'], 
                      data['bmi_sq'], 
                      data['bmi_cb'])))).fit()
y_bmi_pred = bmi_model.predict(X_bmi)
ax3.plot(x_bmi, y_bmi_pred, 'r-', linewidth=2)
set_chinese_labels(ax3, '孕妇BMI', 'Y染色体浓度', 'BMI与Y染色体浓度三次曲线关系')
ax3.grid(True, linestyle='--', alpha=0.7)

# 4. 年龄与Y染色体浓度（三次曲线）
ax4 = fig.add_subplot(gs[1, 0])
ax4.scatter(data['年龄'], data['Y染色体浓度'], alpha=0.6, s=30, color='lightcoral')

# 添加三次多项式拟合曲线
x_age = np.linspace(data['年龄'].min(), data['年龄'].max(), 100)
X_age = sm.add_constant(np.column_stack((x_age, x_age**2, x_age**3)))
age_model = sm.OLS(data['Y染色体浓度'], 
                  sm.add_constant(np.column_stack((
                      data['年龄'], 
                      data['age_sq'], 
                      data['age_cb'])))).fit()
y_age_pred = age_model.predict(X_age)
ax4.plot(x_age, y_age_pred, 'r-', linewidth=2)
set_chinese_labels(ax4, '年龄', 'Y染色体浓度', '年龄与Y染色体浓度三次曲线关系')
ax4.grid(True, linestyle='--', alpha=0.7)

# 5. 残差分析
ax5 = fig.add_subplot(gs[1, 1])
residuals = data['Y染色体浓度'] - y_pred
ax5.scatter(y_pred, residuals, alpha=0.6, s=30, color='orange')
ax5.axhline(y=0, color='r', linestyle='--')
set_chinese_labels(ax5, '预测值', '残差', '残差分析')
ax5.grid(True, linestyle='--', alpha=0.7)

# 6. 相关性热图
ax6 = fig.add_subplot(gs[1, 2])
corr_data = data[['检测孕周_数值', '孕妇BMI', '年龄', 'Y染色体浓度']]
corr_matrix = corr_data.corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, 
            square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax6)
ax6.set_title('变量相关性矩阵', fontproperties=chinese_font, fontsize=14, fontweight='bold')
xticklabels = [item.get_text() for item in ax6.get_xticklabels()]
yticklabels = [item.get_text() for item in ax6.get_yticklabels()]
ax6.set_xticklabels(xticklabels, fontproperties=chinese_font)
ax6.set_yticklabels(yticklabels, fontproperties=chinese_font)

plt.tight_layout()
plt.savefig('y_chromosome_enhanced_visualization.png', dpi=300, bbox_inches='tight')

fig2, axes = plt.subplots(1, 3, figsize=(15, 5))

# 1. 孕周与Y染色体浓度
axes[0].scatter(data['检测孕周_数值'], data['Y染色体浓度'], alpha=0.6, s=30, color='blue')
axes[0].plot(x_week, y_week_pred, 'r-', linewidth=2)
axes[0].set_xlabel('检测孕周', fontproperties=chinese_font, fontsize=12)
axes[0].set_ylabel('Y染色体浓度', fontproperties=chinese_font, fontsize=12)
axes[0].set_title('孕周与Y染色体浓度三次曲线关系', fontproperties=chinese_font, fontsize=14, fontweight='bold')
axes[0].grid(True, linestyle='--', alpha=0.7)

# 2. BMI与Y染色体浓度
axes[1].scatter(data['孕妇BMI'], data['Y染色体浓度'], alpha=0.6, s=30, color='green')
axes[1].plot(x_bmi, y_bmi_pred, 'r-', linewidth=2)
axes[1].set_xlabel('孕妇BMI', fontproperties=chinese_font, fontsize=12)
axes[1].set_ylabel('Y染色体浓度', fontproperties=chinese_font, fontsize=12)
axes[1].set_title('BMI与Y染色体浓度三次曲线关系', fontproperties=chinese_font, fontsize=14, fontweight='bold')
axes[1].grid(True, linestyle='--', alpha=0.7)

# 3. 年龄与Y染色体浓度
axes[2].scatter(data['年龄'], data['Y染色体浓度'], alpha=0.6, s=30, color='red')
axes[2].plot(x_age, y_age_pred, 'r-', linewidth=2)
axes[2].set_xlabel('年龄', fontproperties=chinese_font, fontsize=12)
axes[2].set_ylabel('Y染色体浓度', fontproperties=chinese_font, fontsize=12)
axes[2].set_title('年龄与Y染色体浓度三次曲线关系', fontproperties=chinese_font, fontsize=14, fontweight='bold')
axes[2].grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('y_chromosome_factors_scatter.png', dpi=300, bbox_inches='tight')
print("单独的因素散点图已保存: y_chromosome_factors_scatter.png")

params = mixed_full_result.params
print("Y染色体浓度 = ")
print(f"  {params['Intercept']:.6f}")
print(f"  + {params['检测孕周_数值']:.6f} × 孕周")
print(f"  + {params['week_sq']:.6f} × 孕周²")
print(f"  + {params['week_cb']:.6f} × 孕周³")
print(f"  + {params['孕妇BMI']:.6f} × BMI")
print(f"  + {params['bmi_sq']:.6f} × BMI²")
print(f"  + {params['bmi_cb']:.6f} × BMI³")
print(f"  + {params['年龄']:.6f} × 年龄")
print(f"  + {params['age_sq']:.6f} × 年龄²")
print(f"  + {params['age_cb']:.6f} × 年龄³")
print(f"  + {params['week_bmi']:.6f} × (孕周×BMI)")

# 创建格式化的方程字符串
equation = f"""Y染色体浓度 = {params['Intercept']:.6f} + {params['检测孕周_数值']:.6f}×孕周 + {params['week_sq']:.6f}×孕周² + {params['week_cb']:.6f}×孕周³ + {params['孕妇BMI']:.6f}×BMI + {params['bmi_sq']:.6f}×BMI² + {params['bmi_cb']:.6f}×BMI³ + {params['年龄']:.6f}×年龄 + {params['age_sq']:.6f}×年龄² + {params['age_cb']:.6f}×年龄³ + {params['week_bmi']:.6f}×(孕周×BMI) + 随机效应项"""
print(equation)
print(f"条件R²为{conditional_r2:.4f}，RMSE为{rmse:.4f}，")