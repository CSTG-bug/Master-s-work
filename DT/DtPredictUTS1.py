import joblib
import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score
from DataPredealUTS1 import y_train, X_train_scaled, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error

# 固定随机种子
SEED = 42

# ================= 超参数调优 =================
# 参数网格（核心剪枝参数）
param_grid = {
    'max_depth': [None, 5, 10, 15],          # 树的最大深度
    'min_samples_split': [2, 5, 10],         # 节点分裂最小样本数
    'min_samples_leaf': [1, 2, 4],           # 叶节点最小样本数
    'max_features': ['sqrt', None]           # 特征选择方式
}

# 交叉验证策略
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

# 初始化模型
dt = DecisionTreeRegressor(random_state=SEED)  # 必须设置random_state

# 网格搜索
grid_search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    cv=cv,
    scoring='r2',
    n_jobs=-1
)

# 训练模型
grid_search.fit(X_train_scaled, y_train)

# ================= 结果输出 =================
print("\n=== 最佳参数组合 ===")
print(grid_search.best_params_)

print("\n=== 交叉验证最佳R² ===")
print(f"{grid_search.best_score_:.4f}")

# 测试集评估
best_dt = grid_search.best_estimator_
y_pred = best_dt.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred)

print("\n=== 独立测试集性能 ===")
print(f"测试集R²: {test_r2:.4f}")
print(f"测试集MAPE: {test_mape:.2f}%")

'''
# ================= 模型解析 =================
# 输出特征重要性
print("\n=== 特征重要性 ===")
for feature, importance in zip(features, best_dt.feature_importances_):
    print(f"{feature}: {importance:.4f}")

# 保存模型
joblib.dump(best_dt, 'best_dt_model.pkl')
print("\n模型已保存为 best_dt_model.pkl")

# （可选）生成决策树文本结构
tree_rules = export_text(best_dt, feature_names=features)
with open("decision_tree_rules.txt", "w") as f:
    f.write(tree_rules)
print("决策树规则已保存至 decision_tree_rules.txt")
'''