import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from DataPredealUTS1 import y_train, X_train_scaled, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error

# 固定全局随机种子
SEED = 42

# 优化后的参数网格（平衡过拟合与稳定性）
advanced_param_grid = {
    'n_estimators': [300, 400],        # 增加树的数量提升稳定性
    'max_depth': [15, 20, None],       # 限制最大深度
    'min_samples_split': [5, 10],      # 提升分裂最小样本数
    'min_samples_leaf': [3, 5],        # 提升叶节点最小样本
    'max_features': ['sqrt']           # 固定特征选择方式
}

# 定义交叉验证策略（固定数据划分）
cv_strategy = KFold(
    n_splits=5,
    shuffle=True,          # 打乱数据
    random_state=SEED      # 固定划分随机性
)

# 初始化模型（固定随机性）
base_model = RandomForestRegressor(
    random_state=SEED,     # 固定树生成随机性
    bootstrap=True         # 保持Bootstrap抽样
)

# 配置网格搜索
grid_search = GridSearchCV(
    estimator=base_model,
    param_grid=advanced_param_grid,
    cv=cv_strategy,        # 使用固定划分策略
    n_jobs=-1,
    scoring='r2',
    refit=True             # 自动用最佳参数重新训练
)

# 训练模型
grid_search.fit(X_train_scaled, y_train)

# 结果输出
print("最佳参数组合:", grid_search.best_params_)
print("交叉验证平均R²: {:.4f} ± {:.4f}".format(
    grid_search.best_score_,
    grid_search.cv_results_['std_test_score'][grid_search.best_index_]
))

# 测试集评估
final_model = grid_search.best_estimator_
test_r2 = final_model.score(X_test_scaled, y_test)
print(f"独立测试集R²: {test_r2:.4f}")

# 计算MAPE
y_pred = final_model.predict(X_test_scaled)
mape = mean_absolute_percentage_error(y_test, y_pred)
print(f"独立测试集MAPE: {mape:.2f}%")

# 稳定性验证（运行5次查看测试R²和MAPE波动）
for i in range(5):
    model = RandomForestRegressor(**grid_search.best_params_, random_state=SEED+i)
    model.fit(X_train_scaled, y_train)
    r2 = model.score(X_test_scaled, y_test)
    y_pred = model.predict(X_test_scaled)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    print(f"第{i+1}次运行测试R²: {r2:.4f}, MAPE: {mape:.2f}%")