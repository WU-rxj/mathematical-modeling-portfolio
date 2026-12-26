import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import joblib


import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载数据"""
    df = pd.read_excel('cleaned_data.xlsx', engine='openpyxl')
    print(f"数据加载成功，形状: {df.shape}")
    return df


def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        'model': model_name,
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }

def fit_advanced_ml_models(X_train, y_train, X_test, y_test):
    """机器学习回归模型"""
    models = {
        'Random Forest': RandomForestRegressor(
            n_estimators=200, 
            max_depth=10, 
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200, 
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        ),
        'Extra Trees': ExtraTreesRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
    }

    models['XGBoost'] = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    models['LightGBM'] = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
        
    
    results = {}
    trained_models = {}
    for name, model in models.items():
        try:
            print(f"训练 {name} 模型...")

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            result = evaluate_model(y_test, y_pred, name)
            results[name] = result
            trained_models[name] = model
            
            print(f"{name} R² = {result['R²']:.4f}")
            
        except Exception as e:
            print(f"{name} 失败: {e}")
            continue
    
    return results, trained_models

def plot_model_comparison(results):
    if not results:
        print("失败")
        return
    
    df_results = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    bars1 = axes[0].bar(df_results.index, df_results['R²'], color='skyblue', alpha=0.7)
    axes[0].set_title('模型R²比较', fontsize=14)
    axes[0].set_ylabel('R²值', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3)

    for bar, value in zip(bars1, df_results['R²']):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{value:.4f}', ha='center', va='bottom', fontsize=10)
    
    # RMSE比较
    bars2 = axes[1].bar(df_results.index, df_results['RMSE'], color='lightcoral', alpha=0.7)
    axes[1].set_title('模型RMSE比较', fontsize=14)
    axes[1].set_ylabel('RMSE值', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3)

    for bar, value in zip(bars2, df_results['RMSE']):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                     f'{value:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('advanced_ml_model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_best_model_predictions(y_test, y_pred, model_name, r2_score):
    plt.figure(figsize=(10, 8))
    
    plt.scatter(y_test, y_pred, alpha=0.6, s=50, color='blue', edgecolors='black', linewidth=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='完美预测线')
    
    plt.xlabel('真实Y染色体浓度', fontsize=14)
    plt.ylabel('预测Y染色体浓度', fontsize=14)
    plt.title(f'{model_name} 预测结果 (R² = {r2_score:.4f})', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.text(0.05, 0.95, f'R² = {r2_score:.4f}\n样本数 = {len(y_test)}', 
             transform=plt.gca().transAxes, fontsize=12,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'{model_name.replace(" ", "_")}_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance(best_model, feature_names, model_name):
    if hasattr(best_model, 'feature_importances_'):
        importance = best_model.feature_importances_
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(feature_names, importance, color='lightgreen', alpha=0.7, edgecolor='black')
        plt.title(f'{model_name} 特征重要性', fontsize=16)
        plt.xlabel('特征', fontsize=14)
        plt.ylabel('重要性', fontsize=14)
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)

        for bar, value in zip(bars, importance):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{value:.3f}', ha='center', va='bottom', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f'{model_name.replace(" ", "_")}_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    else:
        print(f"{model_name} 不支持特征重要性分析")

def main():
    df = load_data()
    if df is None:
        return

    feature_names = ['孕妇BMI', '检测孕周_数值', '年龄']
    target_name = 'Y染色体浓度'
    
    data = df[feature_names + [target_name]].dropna()
    
    X = data[feature_names].values
    y = data[target_name].values
    
    print(f"\n数据形状: {data.shape}")
def main():
    """主函数 - 专注于高性能机器学习模型"""
    data_file = 'cleaned_data.xlsx'
    data = pd.read_excel(data_file)
    print(f"成功加载数据，共 {len(data)} 行")

    required_columns = ['Y染色体浓度', '孕周', 'BMI', '年龄']
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        print(f"错误：缺: {missing_columns}")
        print(f"可用的列: {data.columns.tolist()}")
        return

    feature_names = ['孕周', 'BMI', '年龄']
    X = data[feature_names]
    y = data['Y染色体浓度']

    if X.isnull().sum().sum() > 0 or y.isnull().sum() > 0:
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        print(f"删除缺失值后剩余 {len(X)} 行数据")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\n数据分割: 训练集 {len(X_train)} 行, 测试集 {len(X_test)} 行")

    print("\n开始拟合高性能机器学习模型...")
    results, models = fit_advanced_ml_models(X_train, y_train, X_test, y_test)

    print("\n=== 高性能机器学习模型结果 ===")
    df_results = pd.DataFrame(results).T
    df_results = df_results.sort_values('R²', ascending=False)
    print(df_results)

    best_model_name = df_results.index[0]
    best_r2 = df_results.iloc[0]['R²']
    best_model = models[best_model_name]
    
    print(f"\n最佳模型: {best_model_name}")
    print(f"最佳R²: {best_r2:.4f}")

    plot_model_comparison(results)

    best_predictions = best_model.predict(X_test)
    plot_best_model_predictions(y_test, best_predictions, best_model_name, best_r2)

    plot_feature_importance(best_model, feature_names, best_model_name)

    df_results.to_csv('advanced_ml_results.csv')
    print(f"\n保存到 advanced_ml_results.csv")

    joblib.dump(best_model, f'{best_model_name.replace(" ", "_")}_model.pkl')
    print(f"最佳模型: {best_model_name.replace(' ', '_')}_model.pkl")
    
    print(f"\n{best_model_name} 的R²为 {best_r2:.4f}")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
