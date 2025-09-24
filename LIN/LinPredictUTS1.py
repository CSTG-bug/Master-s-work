import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import r2_score
from DataPredealUTS1 import y_train, X_train_scaled, X_test_scaled, y_test
from MAPE import mean_absolute_percentage_error
#import joblib

# 固定全局随机种子（影响交叉验证）
SEED = 42

# ================= 模型训练与评估 =================
# 初始化模型（可选择普通线性回归或正则化模型）
# model = LinearRegression()
model = Ridge(alpha=1.0)  # 使用岭回归缓解共线性
# model = Lasso(alpha=0.01)  # 使用Lasso进行特征选择

# 交叉验证评估
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='r2')
print(f"交叉验证平均R²: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

# 训练最终模型
model.fit(X_train_scaled, y_train)

# 测试集评估
y_pred = model.predict(X_test_scaled)
test_r2 = r2_score(y_test, y_pred)
test_mape = mean_absolute_percentage_error(y_test, y_pred)
print("\n=== 独立测试集性能 ===")
print(f"测试集R²: {test_r2:.4f}")
print(f"测试集MAPE: {test_mape:.2f}%")

'''
# 模型持久化
joblib.dump(model, 'best_lr_model.pkl')
print("\n模型已保存为 best_lr_model.pkl")
'''