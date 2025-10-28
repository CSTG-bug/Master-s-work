import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed  # 用于并行计算
from DataPredealUTS1 import data

# 假设你已经训练好并保存了KNN模型
best_knn = joblib.load("best_knn_model.pkl")  # 加载你的模型（如 joblib.load("best_knn.pkl")）

# 定义所有变量名称（15种元素 + 3种工艺参数）
variables = [
    'Si', 'Fe', 'Cu', 'Mn', 'Mg', 'Cr', 'Zn', 'V', 'Ti', 'Zr', 'Li', 'Ni', 'Be', 'Sc', 'Al',
    'SS Temp', 'Ageing Temp', 'Ageing Time'
]

# 定义每个变量的上下限和步长（示例）
variable_config = {
    # 元素成分（单位：%）
    'Si': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Fe': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Cu': {'min': 0.0, 'max': 10.0, 'step': 0.05},
    'Mn': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Mg': {'min': 0.0, 'max': 10.0, 'step': 0.05},
    'Cr': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Zn': {'min': 0.0, 'max': 10.0, 'step': 0.05},
    'V': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Ti': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Zr': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Li': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Ni': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Be': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Sc': {'min': 0.0, 'max': 2.0, 'step': 0.05},
    'Al': {'min': 85.0, 'max': 99.0, 'step': 0.5},  # 假设Al为基体

    # 工艺参数
    'SS Temp': {'min': 400, 'max': 600, 'step': 10},
    'Ageing Temp': {'min': 10, 'max': 300, 'step': 5},
    'Ageing Time': {'min': 1, 'max': 200, 'step': 1},
}

# 定义必须满足的约束
constraints = {
    'element_sum': 100.0,  # 所有元素总和必须为100%
    'fixed_elements': ['Al']  # 如果某些元素需固定范围（如Al为基体）
}

def generate_valid_sample():
    while True:
        # 生成随机元素成分（总和不一定为100%）
        elements = {}
        for var in variables[:15]:  # 前15个是元素
            cfg = variable_config[var]
            value = np.random.uniform(cfg['min'], cfg['max'])
            value = round(value / cfg['step']) * cfg['step']  # 对齐步长
            elements[var] = value

        # 归一化元素总和为100%
        total = sum(elements.values())
        if total == 0:
            continue
        for var in elements:
            elements[var] = (elements[var] / total) * 100.0
            # 再次对齐步长（可能需要调整）
            elements[var] = round(elements[var] / variable_config[var]['step']) * variable_config[var]['step']

        # 检查每个元素是否在范围内
        valid = True
        for var in elements:
            if not (variable_config[var]['min'] <= elements[var] <= variable_config[var]['max']):
                valid = False
                break
        if valid:
            break

    # 生成工艺参数
    for var in variables[15:]:
        cfg = variable_config[var]
        value = np.random.uniform(cfg['min'], cfg['max'])
        value = round(value / cfg['step']) * cfg['step']
        elements[var] = value

    return elements

# 生成10万组候选参数（数量可调整）
n_samples = 100000
samples = [generate_valid_sample() for _ in range(n_samples)]

# 转换为DataFrame
df_samples = pd.DataFrame(samples)

# 批量预测
def predict_strength(row):
    # 注意：输入格式需与模型训练时一致（如归一化）
    input_data = row[variables].values.reshape(1, -1)
    return best_knn.predict(input_data)[0]

df_samples['Predicted_Strength'] = Parallel(n_jobs=-1)(
    delayed(predict_strength)(row) for _, row in df_samples.iterrows()
)

#原始数据集
original_max_strength = data['UTS'].max()

df_best = df_samples[df_samples['Predicted_Strength'] > original_max_strength]
print(f"找到 {len(df_best)} 组优于原始数据的参数")

df_best_sorted = df_best.sort_values('Predicted_Strength', ascending=False)
print("Top 50最优参数组合：")
print(df_best_sorted.head(50))

df_best_sorted.to_csv("optimized_alloy_parameters.csv", index=False)