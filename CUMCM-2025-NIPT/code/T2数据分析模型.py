import pandas as pd
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

def load_data_and_train_model(data_path):
    # 设置中文字体
    mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
    mpl.rcParams['axes.unicode_minus'] = False
    mpl.rcParams['font.family'] = 'sans-serif'
    try:
        chinese_font = FontProperties(fname=r'C:\Windows\Fonts\simhei.ttf')
    except:
        chinese_font = FontProperties(family='SimHei')

    df = pd.read_excel(data_path)
    data = df[['孕妇BMI', '检测孕周_数值', '年龄', 'Y染色体浓度']].dropna()
    features = ['孕妇BMI', '检测孕周_数值', '年龄']
    X = data[features]
    y = data['Y染色体浓度']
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
    y_pred = rf_model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    return df, data, rf_model, chinese_font, r2, mae