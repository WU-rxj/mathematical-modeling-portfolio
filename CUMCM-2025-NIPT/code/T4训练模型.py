import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, auc, make_scorer
import xgboost as xgb
from sklearn.model_selection import cross_validate
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

train_file_path = "第四问/训练集.xlsx"
train_data = pd.read_excel(train_file_path, sheet_name="Sheet1")

predict_file_path = "第四问/检验集.xlsx"
predict_data = pd.read_excel(predict_file_path, sheet_name="Sheet1")

importance_file_path = "第四问/染色体异常影响因素分析.xlsx"
t13_importance = pd.read_excel(importance_file_path, sheet_name="T13")
t18_importance = pd.read_excel(importance_file_path, sheet_name="T18")
t21_importance = pd.read_excel(importance_file_path, sheet_name="T21")

t13_top_features = t13_importance.sort_values('综合排名').head(4)['特征'].tolist()
t18_top_features = t18_importance.sort_values('综合排名').head(4)['特征'].tolist()
t21_top_features = t21_importance.sort_values('综合排名').head(4)['特征'].tolist()

print("T13前4特征:", t13_top_features)
print("T18前4特征:", t18_top_features)
print("T21前4特征:", t21_top_features)

train_data['T13'] = train_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T13' in x else 0)
train_data['T18'] = train_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T18' in x else 0)
train_data['T21'] = train_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T21' in x else 0)


predict_data['T13'] = predict_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T13' in x else 0)
predict_data['T18'] = predict_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T18' in x else 0)
predict_data['T21'] = predict_data['染色体的非整倍体'].apply(lambda x: 1 if isinstance(x, str) and 'T21' in x else 0)

numeric_cols = train_data.select_dtypes(include=[np.number]).columns
train_data[numeric_cols] = train_data[numeric_cols].fillna(train_data[numeric_cols].median())
predict_data[numeric_cols] = predict_data[numeric_cols].fillna(predict_data[numeric_cols].median())

scaler = StandardScaler()

abnormal_types = ['T13', 'T18', 'T21']
top_features = {
    'T13': t13_top_features,
    'T18': t18_top_features,
    'T21': t21_top_features
}

results = {}

k_fold = 5
skf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=42)

for abnormal_type in abnormal_types:
    y_train = train_data[abnormal_type]
    selected_features = top_features[abnormal_type]
    X_train = train_data[selected_features]

    X_train_scaled = scaler.fit_transform(X_train)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=selected_features)

    y_predict = predict_data[abnormal_type]
    X_predict = predict_data[selected_features]

    X_predict_scaled = scaler.transform(X_predict)
    X_predict_scaled = pd.DataFrame(X_predict_scaled, columns=selected_features)
    models = {
        '逻辑回归': LogisticRegression(max_iter=1000, random_state=42),
        '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBClassifier(random_state=42)
    }

    scoring = {
        'accuracy': make_scorer(accuracy_score),
        'precision': make_scorer(precision_score, zero_division=0),
        'recall': make_scorer(recall_score, zero_division=0),
        'f1': make_scorer(f1_score, zero_division=0),
        'roc_auc': make_scorer(roc_auc_score, needs_proba=True)
    }
    
    model_results = {}
    cv_results_all = {}
    
    for model_name, model in models.items():

        cv_results = cross_validate(
            model, X_train_scaled, y_train, 
            cv=skf, scoring=scoring, 
            return_train_score=False, 
            return_estimator=True
        )

        cv_results_all[model_name] = cv_results

        model.fit(X_train_scaled, y_train)
        
        pred = model.predict(X_predict_scaled)
        pred_proba = model.predict_proba(X_predict_scaled)[:, 1] if hasattr(model, "predict_proba") else None

        accuracy = accuracy_score(y_predict, pred)
        precision = precision_score(y_predict, pred, zero_division=0)
        recall = recall_score(y_predict, pred, zero_division=0)
        f1 = f1_score(y_predict, pred, zero_division=0)
        roc_auc = roc_auc_score(y_predict, pred_proba) if pred_proba is not None and len(np.unique(y_predict)) > 1 else 0.5

        if model_name == '逻辑回归':
            importance = dict(zip(selected_features, model.coef_[0]))
        elif model_name == '随机森林':
            importance = dict(zip(selected_features, model.feature_importances_))
        else:  # XGBoost
            importance = dict(zip(selected_features, model.feature_importances_))
        
        model_results[model_name] = {
            '准确率': accuracy,
            '精确率': precision,
            '召回率': recall,
            'F1分数': f1,
            'AUC': roc_auc,
            '特征重要性': importance,
            '模型': model,
            '预测结果': pred,
            '预测概率': pred_proba,
            '交叉验证结果': cv_results
        }
    
    results[abnormal_type] = {
        'selected_features': selected_features,
        'model_results': model_results,
        'X_predict': X_predict_scaled,
        'y_predict': y_predict,
        'predictions': {
            '逻辑回归': model_results['逻辑回归']['预测概率'],
            '随机森林': model_results['随机森林']['预测概率'],
            'XGBoost': model_results['XGBoost']['预测概率']
        },
        '交叉验证结果': cv_results_all
    }

# 保存结果到Excel
with pd.ExcelWriter('染色体异常预测模型结果(K-fold交叉验证).xlsx') as writer:
    for abnormal_type, result in results.items():
        performance_df = pd.DataFrame.from_dict(result['model_results'], orient='index')
        performance_df = performance_df[['准确率', '精确率', '召回率', 'F1分数', 'AUC']]
        performance_df.to_excel(writer, sheet_name=f'{abnormal_type}_性能')

        importance_dfs = []
        for model_name, model_result in result['model_results'].items():
            importance_df = pd.DataFrame.from_dict(model_result['特征重要性'], orient='index', columns=[model_name])
            importance_dfs.append(importance_df)
        
        importance_combined = pd.concat(importance_dfs, axis=1)
        importance_combined.to_excel(writer, sheet_name=f'{abnormal_type}_特征重要性')

        prediction_dfs = []
        for model_name, model_result in result['model_results'].items():
            prediction_df = pd.DataFrame({
                '真实标签': result['y_predict'].values,
                '预测标签': model_result['预测结果'],
                '预测概率': model_result['预测概率']
            }, index=result['y_predict'].index)
            prediction_df['模型'] = model_name
            prediction_dfs.append(prediction_df)
        
        prediction_combined = pd.concat(prediction_dfs)
        prediction_combined.to_excel(writer, sheet_name=f'{abnormal_type}_预测结果')

        cv_dfs = []
        for model_name, cv_result in result['交叉验证结果'].items():

            fold_results = []
            for i in range(k_fold):
                fold_result = {
                    'fold': i+1,
                    'accuracy': cv_result['test_accuracy'][i],
                    'precision': cv_result['test_precision'][i],
                    'recall': cv_result['test_recall'][i],
                    'f1': cv_result['test_f1'][i],
                    'roc_auc': cv_result['test_roc_auc'][i] if 'test_roc_auc' in cv_result else np.nan
                }
                fold_results.append(fold_result)
            
            cv_df = pd.DataFrame(fold_results)
            cv_df['模型'] = model_name
            cv_dfs.append(cv_df)
        
        cv_combined = pd.concat(cv_dfs)
        cv_combined.to_excel(writer, sheet_name=f'{abnormal_type}_交叉验证')

        cv_stats_dfs = []
        for model_name, cv_result in result['交叉验证结果'].items():
            stats = {
                '模型': model_name,
                'accuracy_mean': np.mean(cv_result['test_accuracy']),
                'accuracy_std': np.std(cv_result['test_accuracy']),
                'precision_mean': np.mean(cv_result['test_precision']),
                'precision_std': np.std(cv_result['test_precision']),
                'recall_mean': np.mean(cv_result['test_recall']),
                'recall_std': np.std(cv_result['test_recall']),
                'f1_mean': np.mean(cv_result['test_f1']),
                'f1_std': np.std(cv_result['test_f1']),
                'roc_auc_mean': np.mean(cv_result['test_roc_auc']) if 'test_roc_auc' in cv_result else np.nan,
                'roc_auc_std': np.std(cv_result['test_roc_auc']) if 'test_roc_auc' in cv_result else np.nan
            }
            cv_stats_dfs.append(pd.DataFrame([stats]))
        
        cv_stats_combined = pd.concat(cv_stats_dfs)
        cv_stats_combined.to_excel(writer, sheet_name=f'{abnormal_type}_交叉验证统计')

# 1. 模型性能比较
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('不同模型性能比较', fontsize=16)

metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC']

for i, abnormal_type in enumerate(abnormal_types):
    performance_data = []
    for model_name, model_result in results[abnormal_type]['model_results'].items():
        row = [model_result[metric] for metric in metrics]
        performance_data.append(row)
    
    performance_df = pd.DataFrame(performance_data, columns=metrics, index=results[abnormal_type]['model_results'].keys())
    
    performance_df.plot(kind='bar', ax=axes[i])
    axes[i].set_title(f'{abnormal_type}预测性能')
    axes[i].set_ylabel('分数')
    axes[i].tick_params(axis='x', rotation=45)
    axes[i].legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('模型性能比较.png', dpi=300, bbox_inches='tight')

# 2. ROC曲线
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('ROC曲线', fontsize=16)

for i, abnormal_type in enumerate(abnormal_types):
    y_predict = results[abnormal_type]['y_predict']
    
    for model_name, pred_proba in results[abnormal_type]['predictions'].items():
        fpr, tpr, _ = roc_curve(y_predict, pred_proba)
        roc_auc = auc(fpr, tpr)
        
        axes[i].plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.2f})')
    
    axes[i].plot([0, 1], [0, 1], 'k--')
    axes[i].set_xlim([0.0, 1.0])
    axes[i].set_ylim([0.0, 1.05])
    axes[i].set_xlabel('假阳性率')
    axes[i].set_ylabel('真阳性率')
    axes[i].set_title(f'{abnormal_type} ROC曲线')
    axes[i].legend(loc="lower right")

plt.tight_layout()
plt.savefig('ROC曲线.png', dpi=300, bbox_inches='tight')

# 3. 混淆矩阵
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('混淆矩阵', fontsize=16)

for i, abnormal_type in enumerate(abnormal_types):
    y_predict = results[abnormal_type]['y_predict']
    
    for j, model_name in enumerate(['逻辑回归', '随机森林', 'XGBoost']):
        pred = results[abnormal_type]['model_results'][model_name]['预测结果']
        cm = confusion_matrix(y_predict, pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i, j])
        axes[i, j].set_title(f'{abnormal_type} - {model_name}')
        axes[i, j].set_xlabel('预测标签')
        axes[i, j].set_ylabel('真实标签')

plt.tight_layout()
plt.savefig('混淆矩阵.png', dpi=300, bbox_inches='tight')

# 4. 预测概率分布图
palette = {'正常': "#E4A507", '异常': '#1F78B4'}
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('预测概率分布', fontsize=16)

for i, abnormal_type in enumerate(abnormal_types):
    y_predict = results[abnormal_type]['y_predict']
    
    for j, model_name in enumerate(['逻辑回归', '随机森林', 'XGBoost']):
        pred_proba = results[abnormal_type]['predictions'][model_name]
        
        proba_df = pd.DataFrame({
            '预测概率': pred_proba,
            '真实标签': y_predict.values,
            '分类': ['异常' if label == 1 else '正常' for label in y_predict]
        })
        
        sns.histplot(
    data=proba_df,
    x='预测概率',
    hue='分类',
    hue_order=['正常', '异常'],  
    bins=20,
    ax=axes[i, j],
    kde=True,
    palette=palette
)
        axes[i, j].set_title(f'{abnormal_type} - {model_name}')
        axes[i, j].set_xlabel('预测概率')
        axes[i, j].set_ylabel('计数')

plt.tight_layout()
plt.savefig('预测概率分布.png', dpi=300, bbox_inches='tight')