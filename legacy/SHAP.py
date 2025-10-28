import shap
from DataPredealUTS1 import X_test
from KNN.KnnPredictUTS1 import best_knn

#使用k-means聚类生成150个代表性样本（适合高维数据）
background = shap.kmeans(X_test, 100)

# 创建解释器时传入压缩后的背景数据
explainer = shap.KernelExplainer(best_knn.predict, background)

# 计算SHAP值（限制计算样本数）
shap_values = explainer.shap_values(X_test, nsamples=200)

# 可视化摘要图
shap.summary_plot(shap_values, X_test)