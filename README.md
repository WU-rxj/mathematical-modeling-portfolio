# Mathematical Modeling Portfolio｜数学建模竞赛代码与成果集

> 作者：任夏君（Ricky Ren）· 南京大学数字经济与管理学院  
> 个人主页：[https://wu-rxj.github.io/](https://wu-rxj.github.io/)

本仓库系统归档本科阶段参加全国大学生数学建模竞赛（CUMCM）与美国大学生数学建模竞赛（MCM）的完整 Python 代码、统计建模脚本、结果可视化图表与竞赛论文，全部路径已清洗为相对路径以便直接阅读与复现。

## 赛事目录一览

| 目录 | 赛事与题目 | 成绩 / 说明 | 主要方法与技术栈 |
| :--- | :--- | :--- | :--- |
| [`CUMCM-2025-NIPT/`](./CUMCM-2025-NIPT/) | 2025 高教社杯全国大学生数学建模竞赛（无创产前筛查优化） | **江苏赛区一等奖** | 非线性混合效应回归、随机森林、BMI 亚组聚类、蒙特卡洛、PCA、K-Fold ROC（18 份脚本 + 18 张图） |
| [`MCM-2026-DWTS-Voting/`](./MCM-2026-DWTS-Voting/) | 2026 美国大学生数学建模竞赛 C 题（潜在观众投票反演与赛制设计） | **Honorable Mention** | 区间截尾 MCMC、Plackett–Luce 模型、5,000 次蒙特卡洛、LMM、动态渐进加权赛制（附完整 26 页英文论文） |
| [`MCM-2025-Olympic-Medals/`](./MCM-2025-Olympic-Medals/) | 2025 MCM Problem C（奥运奖牌预测与教练效应建模） | 10 份完整求解与绘图脚本 | 面板滞后特征工程、OLS / 机器学习预测与教练效应可视化 |

## 运行环境建议

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib seaborn openpyxl
```
