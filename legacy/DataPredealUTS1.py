import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

# 固定全局随机种子（确保可复现性）
SEED = 42

# 1. 加载数据并初步检查
data = pd.read_csv(r'D:\MLDesignAl\FirstSum\UTS1.csv')

# 检查目标变量是否存在零值（避免MAPE计算错误）
print("目标变量最小值:", data['UTS'].min())
if data['UTS'].min() <= 0:
    data['UTS'] = np.where(data['UTS'] <= 0, 1e-3, data['UTS'])

# 2. 划分特征和目标
features = [
    'Si', 'Fe', 'Cu', 'Mn', 'Mg', 'Cr', 'Zn',
    'V', 'Ti', 'Zr', 'Li', 'Ni', 'Be', 'Sc',
    'Al', 'SS Temp', 'Ageing Temp', 'Ageing Time'
]
X = data[features]
y = data['UTS']

'''
#多项式回归需启用下列代码
#生成多项式特征（二次项，含交互项）
poly = PolynomialFeatures(
    degree=2,          # 多项式次数
    include_bias=False, # 不生成偏置项
    interaction_only=False  # 包含纯平方项
)
X_poly = poly.fit_transform(X)
feature_names = poly.get_feature_names_out(features)  # 获取特征名称
'''

# 3. 划分训练集和测试集（分层抽样）
stratify_bins = pd.qcut(y, q=5, duplicates='drop')
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=SEED,
    stratify=stratify_bins
)

# 4. 标准化处理（线性回归正则化时必需）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

'''
# 保存处理后的数据
np.savez('preprocessed_data_LR.npz', 
         X_train=X_train_scaled, X_test=X_test_scaled,
         y_train=y_train, y_test=y_test)
'''