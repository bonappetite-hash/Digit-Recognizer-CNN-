# Digit Recognition 学习笔记

## 1. 环境管理：mamba vs uv

| | **mamba** | **uv** |
|---|---|---|
| 是什么 | conda 的加速版（C++） | Rust 写的 Python 包管理器 |
| 管理范围 | 任何语言的包（Python、C库、CUDA等） | 只管理 Python 包 |
| 包来源 | conda-forge 等 channel | PyPI |
| 适合场景 | 科学计算、ML（需要 CUDA/C库） | 纯 Python 项目 |
| 速度 | 快 | 更快 |

> 这个项目需要 TensorFlow/PyTorch，依赖 CUDA 等 C 库，所以用 mamba 更省心。

---

## 2. 需要的 Python 库

```python
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

%matplotlib inline
```

| 库 | 用途 |
|---|---|
| pandas | 读取和处理 CSV 数据 |
| numpy | 数组操作和 reshape |
| matplotlib + seaborn | 数据可视化 |
| sklearn | `train_test_split` 划分训练/验证集 |
| tensorflow.keras | `to_categorical` one-hot 编码 |

安装命令：
```bash
mamba activate digit_re
mamba install tensorflow scikit-learn
```

---

## 3. 数据探索常用操作

### `isnull().any().describe()` 链式调用

三步拆解：

1. **`isnull()`** — 每个值是否为空，返回 True/False 表格
2. **`.any()`** — 每一列是否有**任意一个** True
3. **`.describe()`** — 对结果做统计汇总

```
X_train.isnull().any().describe()

count       784       ← 总共784列（28×28像素）
unique        1       ← 只有1种值
top       False       ← 全是False
freq        784       ← 784列都没有缺失值
```

> 一句话：**快速检查数据有没有缺失值**。

---

## 4. 归一化：`X_train /= 255.0`

像素原始值是 **0~255** 的整数，除以 255 后变成 **0~1** 的小数。

### 为什么？

- **神经网络对输入范围敏感**：大数值 → 梯度爆炸/消失 → 训练不稳定
- **加快收敛**：0~1 的范围让 loss 下降更快
- **特征尺度统一**：让所有特征在同等范围，公平对待

> 一句话：把数值缩到 0~1，让神经网络训练更快、更稳定。

---

## 5. reshape：`X_train.values.reshape(-1, 28, 28, 1)`

### `.values` 的作用

`X_train` 是 DataFrame（表格），`.values` 把它转成 numpy 数组（去掉列名、索引等"外壳"）。

### reshape 后的结构

```
shape: (42000, 28, 28, 1)
        ↑      ↑    ↑   ↑
      图片数   高   宽  通道数（灰度=1）
```

- 每个索引对应**一张图**：`X_train[0]` → 第一张 28×28×1 的图像
- `-1` 表示"自动计算"，这里就是 42000

> 注意：此时是 numpy array，还不是 tensor。喂给模型时会转成 tensor。

---

## 6. One-Hot 编码：`to_categorical`

把整数标签变成 one-hot 向量：

```python
from tensorflow.keras.utils import to_categorical

# 原始标签: [0, 3, 5, 9]
# one-hot后:
# 0 → [1,0,0,0,0,0,0,0,0,0]
# 3 → [0,0,0,1,0,0,0,0,0,0]
# 5 → [0,0,0,0,0,1,0,0,0,0]
# 9 → [0,0,0,0,0,0,0,0,0,1]

Y_train = to_categorical(Y_train, num_classes=10)
```

> 为什么需要？神经网络输出 10 个概率值，标签也要变成 10 维才能算 loss。

---

## 7. 随机种子：`random_state`

### 两种设置方式

```python
# 方式1：全局种子（影响后面所有随机操作）
np.random.seed(2)

# 方式2：函数内指定（只影响这一次 split）
X_train, X_val, Y_train, Y_val = train_test_split(..., random_state=2)
```

### 为什么需要？

- **结果可复现**：每次跑代码得到同样的划分
- **调参对比公平**：换模型时，数据划分不变，对比才有意义
- **debug 方便**：每次数据一致，容易定位问题

> 一句话：固定随机种子，让结果可复现、可对比。

---

## 8. Seaborn 全局样式设置

```python
# ❌ 旧写法（已弃用，会被划删除线）
sns.set()

# ✅ 新写法
sns.set_theme()

# 自定义样式
sns.set_theme(
    style="darkgrid",       # 背景样式
    palette="tab10",        # 默认调色板
    font_scale=1.2,         # 字体大小
    context="notebook"      # 上下文: paper, notebook, talk, poster
)
```

设置后所有 `sns` 画图自动使用这些参数，不用每次重复写 `palette='tab10'`。

---

## 9. VS Code 波浪线问题

- **黄色波浪线**：模块装了但 VS Code 找不到（kernel 路径不匹配）
- **红色波浪线**：模块没装，运行会报错
- **~~删除线~~**：函数已弃用（deprecated），如 `sns.set()` → 改用 `sns.set_theme()`

> 确保左下角 kernel 选的是 `digit_re` 环境，波浪线可能会消失。
