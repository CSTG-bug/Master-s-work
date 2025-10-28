# ================= 导出预测结果 =================
import pandas as pd
from DataPredealUTS1 import X_test_scaled, X_train_scaled, y_test, y_train
from KNN.KnnPredictUTS1 import best_knn

# 测试集预测
y_test_pred = best_knn.predict(X_test_scaled)  # 只传测试集特征

# 训练集预测
y_train_pred = best_knn.predict(X_train_scaled)  # 只传训练集特征

# 创建结果数据框
test_results = pd.DataFrame({
    'Actual': y_test,
    'Predicted': y_test_pred
})

train_results = pd.DataFrame({
    'Actual_Train': y_train,
    'Predicted_Train': y_train_pred
})

# 保存到CSV
test_results.to_csv(r'D:\MLDesignAl\FirstSum\knn_test_predictions.csv', index=False)
train_results.to_csv(r'D:\MLDesignAl\FirstSum\knn_train_predictions.csv', index=False)

print("\n=== 预测结果已导出 ===")
print("测试集预测 -> knn_test_predictions.csv")
print("训练集预测 -> knn_train_predictions.csv")