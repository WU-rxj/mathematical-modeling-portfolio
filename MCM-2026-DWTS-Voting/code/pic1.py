import pandas as pd
import plotly.graph_objects as go

# 1. 读取和准备数据 (同前一步)
df = pd.read_csv('../data/processed_data_avg.csv')
finalist_labels = ['1st Place', '2nd Place', '3rd Place']
finalists_df = df[df['Raw_Status'].isin(finalist_labels)].copy()

# 计算平均轨迹
avg_trajectories = finalists_df.groupby(['Raw_Status', 'Week'])['Judge_Score_Average'].mean().reset_index()

# 筛选前10周数据用于绘图
plot_data = avg_trajectories[avg_trajectories['Week'] <= 10]

# 2. 初始化 Plotly 图表
fig = go.Figure()

# 定义颜色映射
color_map = {
    '1st Place': '#FFD700', # Gold
    '2nd Place': '#C0C0C0', # Silver
    '3rd Place': '#CD7F32'  # Bronze
}

# 定义线条样式顺序
ranks_order = ['1st Place', '2nd Place', '3rd Place']

# 3. 循环添加三条折线
for rank in ranks_order:
    rank_data = plot_data[plot_data['Raw_Status'] == rank]
    
    fig.add_trace(go.Scatter(
        x=rank_data['Week'],
        y=rank_data['Judge_Score_Average'],
        mode='lines+markers', # 同时显示线条和数据点
        name=rank,
        line=dict(color=color_map[rank], width=4), # 加粗线条
        marker=dict(size=10, symbol='circle', line=dict(width=1, color='white')) #加上白边让点更突出
    ))

# 4. 美化布局 (关键步骤)
fig.update_layout(
    title={
        'text': "Average Score Trajectories by Final Rank (Weeks 1-10)",
        'y':0.95, 'x':0.5, 'xanchor': 'center',
        'font': dict(size=22, family="Times New Roman", color="#333333")
    },
    # 极简白色背景
    plot_bgcolor='white',
    paper_bgcolor='white',
    
    # X轴设置
    xaxis=dict(
        title="Competition Week",
        tickmode='linear',
        tick0=1, dtick=1, # 强制显示第1周到第10周
        showgrid=False,   # 去掉X轴竖向网格
        linecolor='#333333', # 轴线颜色
        tickfont=dict(family="Times New Roman", size=12)
    ),
    
    # Y轴设置 (关注重点区域)
    yaxis=dict(
        title="Average Judge Score",
        range=[7.5, 10], # 聚焦高分段
        showgrid=True,   # 保留Y轴横向网格引导视线
        gridcolor='#eeeeee', # 极淡的网格线
        linecolor='#333333',
        tickfont=dict(family="Times New Roman", size=12)
    ),
    
    # 图例设置
    legend=dict(
        yanchor="top", y=0.99,
        xanchor="left", x=0.01,
        bgcolor="rgba(255, 255, 255, 0.8)", # 半透明图例背景
        bordercolor="#dddddd", borderwidth=1,
        font=dict(family="Times New Roman", size=12)
    ),
    margin=dict(l=80, r=50, t=80, b=80)
)

fig.show()