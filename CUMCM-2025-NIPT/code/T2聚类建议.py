import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def cluster_and_merge(达标时间_df):
    cluster_data = 达标时间_df[['BMI', '达标孕周']].values
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_data)
    silhouette_scores = []
    K_range = range(3, 8)
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        cluster_labels = kmeans.fit_predict(scaled_data)
        silhouette_avg = silhouette_score(scaled_data, cluster_labels)
        silhouette_scores.append(silhouette_avg)
    best_k = K_range[np.argmax(silhouette_scores)]
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    达标时间_df['聚类组'] = final_kmeans.fit_predict(scaled_data)
    group_sizes = 达标时间_df['聚类组'].value_counts()
    small_groups = group_sizes[group_sizes < 20].index
    if len(small_groups) > 0:
        for small_group in small_groups:
            small_group_data = 达标时间_df[达标时间_df['聚类组'] == small_group]
            small_group_bmi = small_group_data['BMI'].mean()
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
                达标时间_df.loc[达标时间_df['聚类组'] == small_group, '聚类组'] = best_merge_group
    unique_groups = sorted(达标时间_df['聚类组'].unique())
    group_mapping = {old_group: new_group for new_group, old_group in enumerate(unique_groups)}
    达标时间_df['聚类组'] = 达标时间_df['聚类组'].map(group_mapping)
    return 达标时间_df

def predict_based_recommendation(group_data, 达标周_mean):
    bmi_mean = group_data['BMI'].mean()
    bmi_std = group_data['BMI'].std()
    base_recommendation = 达标周_mean * 1.15
    bmi_adjustment = max(0, (bmi_mean - 25) * 0.5)
    uncertainty_adjustment = bmi_std * 0.1
    final_recommendation = base_recommendation + bmi_adjustment + uncertainty_adjustment
    return min(final_recommendation, 28.0), f"基于预测值({len(group_data)}个体，BMI均值{bmi_mean:.1f})"