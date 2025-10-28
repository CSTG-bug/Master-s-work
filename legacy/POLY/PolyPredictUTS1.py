import joblib
import numpy as np
from sklearn.linear_model import Ridge  # 使用岭回归缓解过拟合
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score
from DataPredealUTS1 import X_train_scaled, y_train, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error

# 固定随机种子
SEED = 42

# ================= 模型训练与调优 =================
# 参数网格（优化正则化强度）
param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1, 10, 100]  # 正则化系数
}

# 交叉验证策略
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# 初始化带正则化的线性模型
model = Ridge()

# 网格搜索调优
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

# 输出最佳参数
print("=== 最佳参数 ===")
print("Alpha:", grid_search.best_params_['alpha'])
print("交叉验证R²:", round(grid_search.best_score_, 4))

# 测试集评估
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred)

print("\n=== 测试集性能 ===")
print(f"R²: {test_r2:.4f}")
print(f"MAPE: {test_mape:.2f}%")

'''
# 保存模型
joblib.dump(best_model, 'best_poly_model.pkl')
print("\n模型已保存为 best_poly_model.pkl")
'''