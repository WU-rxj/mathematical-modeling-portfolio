import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 数据加载与预处理
def load_and_preprocess_data(file_path):
    df = pd.read_excel(file_path, sheet_name="Sheet1")
    df['异常'] = df['染色体的非整倍体'].notna().astype(int)

    feature_columns = [
        '年龄', '身高', '体重', '孕妇BMI', '原始读段数', '在参考基因组上比对的比例',
        '重复读段的比例', '唯一比对的读段数', 'GC含量', '13号染色体的Z值', '18号染色体的Z值',
        '21号染色体的Z值', 'X染色体的Z值', 'X染色体浓度', '13号染色体的GC含量',
        '18号染色体的GC含量', '21号染色体的GC含量', '被过滤掉读段数的比例',  '怀孕天数'
    ]

    X = df[feature_columns].fillna(0)
    y = df['异常']
    
    return X, y, df, feature_columns

# 2. 特征选择
def select_features(X, y, k=10):
    """使用ANOVA F-value选择最重要的k个特征"""
    selector = SelectKBest(score_func=f_classif, k=k)
    X_new = selector.fit_transform(X, y)
    selected_features = X.columns[selector.get_support()]
    
    print("选中的特征:", list(selected_features))
    return X_new, selected_features, selector

# 3. 模型训练与评估
def train_and_evaluate_models(X, y, selected_features):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # 训练模型
    lr_model.fit(X_train_scaled, y_train)
    rf_model.fit(X_train_scaled, y_train)

    y_pred_lr = lr_model.predict(X_test_scaled)
    y_pred_rf = rf_model.predict(X_test_scaled)

    y_prob_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
    y_prob_rf = rf_model.predict_proba(X_test_scaled)[:, 1]

    lr_cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    rf_cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5, scoring='accuracy')

    print("="*50)
    print("逻辑回归性能报告：")
    print(classification_report(y_test, y_pred_lr))
    print(f"逻辑回归交叉验证平均准确率: {lr_cv_scores.mean():.3f} (±{lr_cv_scores.std():.3f})")
    
    print("="*50)
    print("随机森林性能报告：")
    print(classification_report(y_test, y_pred_rf))
    print(f"随机森林交叉验证平均准确率: {rf_cv_scores.mean():.3f} (±{rf_cv_scores.std():.3f})")
    
    return lr_model, rf_model, X_test_scaled, y_test, y_prob_lr, y_prob_rf, scaler, X_train_scaled

def output_decision_formula(lr_model, selected_features, scaler):

    coefficients = lr_model.coef_[0]
    intercept = lr_model.intercept_[0]

    feature_means = scaler.mean_
    feature_stds = scaler.scale_

    print("标准化后的决策公式 (Z-score标准化):")
    formula_parts = [f"{intercept:.4f}"]
    for i, feature in enumerate(selected_features):
        coef = coefficients[i]
        if coef >= 0:
            formula_parts.append(f"+ {coef:.4f} * {feature}_std")
        else:
            formula_parts.append(f"- {abs(coef):.4f} * {feature}_std")
    
    print("P(异常) = 1 / (1 + exp(-(" + " ".join(formula_parts) + ")))")

    for i, feature in enumerate(selected_features):
        print(f"{feature}: {coefficients[i]:.4f}")
    
    raw_coefficients = coefficients / feature_stds
    raw_intercept = intercept - np.sum(coefficients * feature_means / feature_stds)
    
    raw_formula_parts = [f"{raw_intercept:.4f}"]
    for i, feature in enumerate(selected_features):
        coef = raw_coefficients[i]
        if coef >= 0:
            raw_formula_parts.append(f"+ {coef:.4f} * {feature}")
        else:
            raw_formula_parts.append(f"- {abs(coef):.4f} * {feature}")
    
    print("P(异常) = 1 / (1 + exp(-(" + " ".join(raw_formula_parts) + ")))")

    for i, feature in enumerate(selected_features):
        print(f"{feature}: {raw_coefficients[i]:.4f}")

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    indices = np.argsort(np.abs(coefficients))[::-1]
    plt.barh(range(len(selected_features)), coefficients[indices])
    plt.yticks(range(len(selected_features)), [selected_features[i] for i in indices])
    plt.xlabel('标准化权值')
    plt.title('逻辑回归特征权值 (标准化后)')
    
    plt.subplot(2, 1, 2)
    indices = np.argsort(np.abs(raw_coefficients))[::-1]
    plt.barh(range(len(selected_features)), raw_coefficients[indices])
    plt.yticks(range(len(selected_features)), [selected_features[i] for i in indices])
    plt.xlabel('原始权值')
    plt.title('逻辑回归特征权值 (原始数据)')
    
    plt.tight_layout()
    plt.savefig('特征权值.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return coefficients, raw_coefficients

def visualize_results(X, y, lr_model, rf_model, X_test, y_test, y_prob_lr, y_prob_rf, feature_columns, selected_features):
    plt.figure(figsize=(15, 12))
    
    # 1. 混淆矩阵 - 逻辑回归
    plt.subplot(2, 3, 1)
    cm_lr = confusion_matrix(y_test, lr_model.predict(X_test))
    sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
    plt.title('逻辑回归混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    # 2. 混淆矩阵 - 随机森林
    plt.subplot(2, 3, 2)
    cm_rf = confusion_matrix(y_test, rf_model.predict(X_test))
    sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
    plt.title('随机森林混淆矩阵')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    # 3. ROC曲线
    plt.subplot(2, 3, 3)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    
    roc_auc_lr = auc(fpr_lr, tpr_lr)
    roc_auc_rf = auc(fpr_rf, tpr_rf)
    
    plt.plot(fpr_lr, tpr_lr, label=f'逻辑回归 (AUC = {roc_auc_lr:.2f})')
    plt.plot(fpr_rf, tpr_rf, label=f'随机森林 (AUC = {roc_auc_rf:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('假阳性率')
    plt.ylabel('真阳性率')
    plt.title('ROC曲线')
    plt.legend(loc="lower right")
    
    # 4. 精确率-召回率曲线
    plt.subplot(2, 3, 4)
    precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_prob_lr)
    precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_prob_rf)
    
    plt.plot(recall_lr, precision_lr, label='逻辑回归')
    plt.plot(recall_rf, precision_rf, label='随机森林')
    plt.xlabel('召回率')
    plt.ylabel('精确率')
    plt.title('精确率-召回率曲线')
    plt.legend(loc="upper right")
    
    # 5. 特征重要性 - 随机森林
    plt.subplot(2, 3, 5)
    feature_importance = rf_model.feature_importances_
    indices = np.argsort(feature_importance)[::-1]
    
    top_features = min(10, len(selected_features))
    plt.barh(range(top_features), feature_importance[indices][:top_features])
    plt.yticks(range(top_features), [selected_features[i] for i in indices[:top_features]])
    plt.xlabel('特征重要性')
    plt.title('随机森林特征重要性 (前10个)')
    
    # 6. 逻辑回归系数
    plt.subplot(2, 3, 6)
    coefficients = lr_model.coef_[0]
    indices = np.argsort(np.abs(coefficients))[::-1]

    top_features = min(10, len(selected_features))
    plt.barh(range(top_features), coefficients[indices][:top_features])
    plt.yticks(range(top_features), [selected_features[i] for i in indices[:top_features]])
    plt.xlabel('系数大小')
    plt.title('逻辑回归系数 (前10个)')
    
    plt.tight_layout()
    plt.savefig('女胎异常判定模型可视化.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 7. 额外可视化：Z值分布
    plt.figure(figsize=(12, 5))

    z_columns = ['13号染色体的Z值', '18号染色体的Z值', '21号染色体的Z值']
    
    for i, col in enumerate(z_columns, 1):
        plt.subplot(1, 3, i)
        sns.boxplot(x=y, y=X[col])
        plt.xlabel('异常 (1=是, 0=否)')
        plt.ylabel(col)
        plt.title(f'{col}分布')
    
    plt.tight_layout()
    plt.savefig('Z值分布.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    X, y, df, feature_columns = load_and_preprocess_data("第四问/处理后的女胎数据.xlsx")
    X_selected, selected_features, selector = select_features(X, y, k=10)
    lr_model, rf_model, X_test_scaled, y_test, y_prob_lr, y_prob_rf, scaler, X_train_scaled = train_and_evaluate_models(X_selected, y, selected_features)
    coefficients, raw_coefficients = output_decision_formula(lr_model, selected_features, scaler)

    visualize_results(X, y, lr_model, rf_model, X_test_scaled, y_test, y_prob_lr, y_prob_rf, feature_columns, selected_features)

if __name__ == "__main__":
    main()