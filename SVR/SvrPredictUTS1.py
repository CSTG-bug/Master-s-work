import joblib
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score
from DataPredealUTS1 import X_train_scaled, y_train, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error

# 固定随机种子
SEED = 42

# ================= 超参数调优 =================
# 参数网格（根据计算资源调整范围）
param_grid = {
    'kernel': ['rbf', 'linear'],  # 首选RBF核，线性核适用于大数据
    'C': [0.1, 1, 10],           # 正则化强度（越小正则化越强）
    'epsilon': [0.01, 0.1],       # 容忍偏差
    'gamma': ['scale', 'auto']    # RBF核带宽
}

# 交叉验证策略（减少折数以加速）
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# 初始化SVR模型
svr = SVR()

# 配置网格搜索
grid_search = GridSearchCV(
    estimator=svr,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1,       # 并行计算
    verbose=2        # 显示详细进度
)

# 训练模型
print("开始网格搜索...")
grid_search.fit(X_train_scaled, y_train)

# ================= 结果输出 =================
print("\n=== 最佳参数组合 ===")
print(grid_search.best_params_)

print("\n=== 交叉验证最佳R² ===")
print(f"{grid_search.best_score_:.4f}")

# 测试集评估
best_svr = grid_search.best_estimator_
y_pred = best_svr.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred)

print("\n=== 独立测试集性能 ===")
print(f"测试集R²: {test_r2:.4f}")
print(f"测试集MAPE: {test_mape:.2f}%")

'''
# 保存模型
joblib.dump(best_svr, 'best_svr_model.pkl')
print("\n模型已保存为 best_svr_model.pkl")
'''