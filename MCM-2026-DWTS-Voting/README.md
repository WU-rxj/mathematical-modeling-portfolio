# 2026 美国大学生数学建模竞赛（MCM Problem C）· Honorable Mention

- **论文题目**：*Dancing in the Dark: Reconstructing Latent Fan Dynamics and Restoring Fairness*
- **参赛队伍**：Bowen Shen, Xiajun Ren, Kaiwen Zhang（Nanjing University）
- **获奖等级**：2026 COMAP MCM **Honorable Mention**

## 核心建模内容

1. **Task 1（潜在观众投票反演）**：结合区间截尾 MCMC / 遗传算法与 Plackett–Luce 排序模型，基于 34 季《Dancing with the Stars》淘汰约束反推隐藏粉丝票数分布，历史淘汰复现准确率达 **80.99%**。
2. **Task 2（赛制公平性蒙特卡洛模拟）**：5,000 次蒙特卡洛模拟对比名次制、百分比制与评委救援机制（Judges' Save）在争议赛季中的表现。
3. **Task 3（线性混合效应模型）**：剥离职业舞伴（Partner Variance = 0.193）与选手行业背景对评委评分和观众偏好的差异化影响。
4. **Task 4（动态渐进加权赛制 DPW）**：设计 `w(t) = min(0.40 + 0.045*(t-1), 0.80)` 动态权重演进机制，在保障前期热度的同时修正决赛人气倒挂。

## 目录结构

- `code/`：数据预处理、MCMC 区间截尾反演与绘图脚本（已清洗为可移植相对路径）
- `data/`：官方公开赛题数据集与各任务反演/模拟结果表
- `paper/`：完整 26 页英文参赛论文 PDF、官方赛题及动态权重设计笔记
