import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as mcolors
import warnings

def create_final_static_pca_visualization(file_path, z_score_threshold=-1.0):
    
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    print("--- 已成功设置中文字体 'SimHei' ---")


    df = pd.read_excel(file_path)

    relevant_columns = ['年龄', '身高', '体重', '孕妇BMI', 'Y染色体的Z值']
    df_clean = df[relevant_columns].copy().dropna()
    df_male = df_clean[df_clean['Y染色体的Z值'] > z_score_threshold].copy()
    print(f"--- 数据加载成功，开始分析 {len(df_male)} 个样本。 ---")

    # --- 3. PCA 数据准备 (在标准化数据上进行) ---
    features_pca = ['年龄', '身高', '体重', '孕妇BMI']
    X_pca_raw = df_male[features_pca]
    scaler = StandardScaler()
    X_pca_scaled = scaler.fit_transform(X_pca_raw)
    
    pca = PCA(n_components=3)
    principal_components = pca.fit_transform(X_pca_scaled)
    
    # --- 4. 使用 Matplotlib进行可视化 ---
    
    fig = plt.figure(figsize=(20, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')

    # --- 4.1 碎石图 (Scree Plot) ---
    explained_variance = pca.explained_variance_ratio_
    cum_variance = np.cumsum(explained_variance)
    
    cmap = plt.get_cmap('Blues')
    norm = mcolors.Normalize(vmin=np.min(explained_variance)*0.8, vmax=np.max(explained_variance)*1.2)
    bar_colors = cmap(norm(explained_variance))

    ax1.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.85, 
            align='center', label='单个主成分解释方差', color=bar_colors, edgecolor='black')
    
    # 累计解释方差线：蓝色、虚线
    ax1.plot(range(1, len(explained_variance) + 1), cum_variance, 
             marker='o', markersize=8, color='aqua', linewidth=2.5, 
             linestyle='--', label='累计解释方差')

    for i, v in enumerate(explained_variance):
        ax1.text(i + 1, v + 0.01, f'{v:.1%}', ha='center', va='bottom', fontsize=12)

    ax1.set_ylabel('方差解释比例', fontsize=14)
    ax1.set_xlabel('主成分', fontsize=14)
    ax1.set_title('PCA 碎石图', fontsize=18, fontweight='bold')
    ax1.set_xticks(np.arange(1, len(features_pca) + 1))
    ax1.legend(loc='best', fontsize=12)

    # --- 4.2 3D载荷图 (Loading Plot) ---
    pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2', 'PC3'])
    
    scatter = ax2.scatter(pca_df['PC1'], pca_df['PC2'], pca_df['PC3'], 
                          alpha=0.6, s=35, c=pca_df['PC3'], cmap='Purples', 
                          label='样本点')
    
    cbar = fig.colorbar(scatter, ax=ax2, shrink=0.6, pad=0.1)
    cbar.set_label('PC3 值 (深度)', fontsize=12)
                
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    arrow_scale_factor = 3.5 
    label_pos_factor = 1.2

    for i, feature in enumerate(features_pca):
        ax2.quiver(0, 0, 0,
                   loadings[i, 0] * arrow_scale_factor, 
                   loadings[i, 1] * arrow_scale_factor, 
                   loadings[i, 2] * arrow_scale_factor,
                   color='darkblue',
                   arrow_length_ratio=0.1, linewidth=2.5)
        ax2.text(loadings[i, 0] * arrow_scale_factor * label_pos_factor, 
                 loadings[i, 1] * arrow_scale_factor * label_pos_factor, 
                 loadings[i, 2] * arrow_scale_factor * label_pos_factor,
                 feature, color='black', ha='center', va='center', fontsize=12,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", lw=1, alpha=0.8))

    ax2.set_xlabel('第一主成分 (PC1)', fontsize=14, labelpad=10)
    ax2.set_ylabel('第二主成分 (PC2)', fontsize=14, labelpad=10)
    ax2.set_zlabel('第三主成分 (PC3)', fontsize=14, labelpad=10)
    ax2.set_title('PCA 3D 载荷图', fontsize=18, fontweight='bold')
    
    ax2.view_init(elev=25, azim=-50)

    # --- 5. 保存并输出 ---
    plt.suptitle('PCA可视化分析', fontsize=22, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    output_image_path = "pca_final_static_visualization.png"
    plt.savefig(output_image_path, dpi=300)
    print(f"--- 最终版静态PCA可视化图片已保存至 '{output_image_path}' ---")


create_final_static_pca_visualization("cleaned_data.xlsx")