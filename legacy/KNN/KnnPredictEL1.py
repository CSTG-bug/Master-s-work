import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score
from DataPredealEL1 import y_train, X_train_scaled, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error

# 固定全局随机种子（影响交叉验证划分）
SEED = 42

# ================= 超参数调优 =================
# 参数网格（优化后的组合）
knn_param_grid = {
    'n_neighbors': [3, 5, 7, 9],       # 增加近邻数范围
    'weights': ['uniform', 'distance'],
    'p': [1, 2],                        # 1:曼哈顿距离，2:欧氏距离
    'algorithm': ['auto', 'ball_tree']   # 自动选择最优算法
}

# 交叉验证策略（与RF一致）
cv_strategy = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

# 初始化模型
knn_model = KNeighborsRegressor()

# 配置网格搜索
knn_grid = GridSearchCV(
    estimator=knn_model,
    param_grid=knn_param_grid,
    cv=cv_strategy,
    n_jobs=-1,          # 并行计算加速
    scoring='r2',
    refit=True
)

# 训练模型
knn_grid.fit(X_train_scaled, y_train)

# ================= 结果输出 =================
print("\n=== KNN模型调优结果 ===")
print("最佳参数组合:", knn_grid.best_params_)
print(f"交叉验证平均R²: {knn_grid.best_score_:.4f}")

# 测试集评估
best_knn = knn_grid.best_estimator_
y_pred = best_knn.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred)
print("\n=== 独立测试集性能 ===")
print(f"测试集R²: {test_r2:.4f}")
print(f"测试集MAPE: {test_mape:.2f}%")

'''
# ================= 模型持久化（可选） =================
import joblib
joblib.dump(best_knn, 'best_knn_model.pkl')
print("\n模型已保存为 best_knn_model.pkl")
'''