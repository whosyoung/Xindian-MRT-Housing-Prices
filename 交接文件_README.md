# 交接文件：Part 2 模型选择 → Part 3 / 4 / 5

大家好，Part 2（Model Selection）已经完成并上传。下面是最终模型和每个人接下来要用的东西。

## 最终模型（M5）

```
log(price) ~ log(distance) + age + I(age**2) + date + stores + latitude + longitude
```

- **响应变量**：log(price)，price 单位为 NT$10,000 / ping
- **距离**：log(distance)，distance 单位为米
- **房龄**：同时放 age 和 age²
- **其他变量**：date、stores、latitude、longitude，都按原始数值放入
- **交互项**：没有，模型是纯加法的

Python 里直接这样建：

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

train = pd.read_csv("train_data.csv")
train["log_distance"] = np.log(train["distance"])
train["log_price"] = np.log(train["price"])
model = smf.ols("log_price ~ log_distance + I(age**2) + age + date + stores + latitude + longitude", train).fit()
print(model.summary())
```

## 训练集上的结果（n = 331）

| 项目 | 数值 |
|---|---|
| Adjusted R² | 0.730 |
| log(distance) 的系数 | **−0.144**（SE 0.018，p < 0.001） |
| 5-fold CV MSE（换回原价格单位） | 51.07 |
| Breusch-Pagan p 值 | 0.53，方差恒定 |

**怎么解释距离系数**：两边都取了 log，所以系数是弹性。在其他变量不变时，离 MRT 远 10%，单价大约低 1.4%（0.144 × 10%）。

## 为什么选这个模型（简要）

1. **加入协变量**：显著改善拟合（partial F = 21.2，p < 0.001）。
2. **距离取 log**：价格在第一公里内下降很快，之后变平；取 log 后接近直线，Adj R² 从 0.605 升到 0.675。
3. **加入 age²**：房龄对价格的影响先降后平，F 检验 p < 0.001。
4. **价格取 log**：
   - 不取 log 时残差呈喇叭形（BP 检验 p = 0.002），取 log 后消失。
   - Box-Cox 给出 λ = 0.44，95% CI 为 [0.28, 0.62]。
   - √price 的预测效果几乎一样，但 log 更好解释，所以选 log。
5. **不加交互项**：试了 6 个，都不显著，而且 BIC 都变差。
6. **保留 stores**：删掉它 BIC 只略降，但它本身显著（p = 0.032），研究问题也要求控制它。

完整说明见 `Appendix_Model_Selection.md`。

## 各成员接下来要做的

**成员 3（Diagnostics）**
- 对 M5 做诊断：残差图、Q-Q 图、VIF、Cook's distance。
- ⚠️ 残差尾部很重（kurtosis ≈ 15.6），有几个离群点要重点看。
- ⚠️ condition number 很大（2.6 × 10⁷），一部分是 date、latitude、longitude 的数值尺度导致的。请看 VIF，尤其是 log(distance)、stores、latitude、longitude 这几个和地理位置相关的变量。
- 如果诊断后需要改模型（比如删掉影响点后系数明显变化），请在群里说一声，我们一起定。

**成员 4（Inference）**
- 研究问题对应的检验：H₀: β_log(distance) = 0 对 H₁: β_log(distance) ≠ 0。
- 用 M5 报告 log(distance) 系数的 95% 置信区间，并用上面的弹性方式解释。
- 如果成员 3 改了模型，请用改后的版本。

**成员 5（Validation）**
- 用 `test_data.csv` 计算 MSPR。测试集在 Part 2 完全没用过。
- ⚠️ 模型预测的是 log(price)。如果要在原价格单位上算 MSPR，需要先换回来：
  ```python
  pred = np.exp(model.predict(test)) * np.mean(np.exp(model.resid))
  ```
  这里的后半部分是 smearing 修正，和 Part 2 的 CV 用的方法一样。
- MSE 要和 MSPR 在同一个单位上比较：要么都用 log 单位，要么都用原价格单位。
- 测试集里有一个极端高价的交易（单价约 117.5），会明显拉高 MSPR，报告里可以提一下。

## 文件位置

| 文件 | 内容 |
|---|---|
| `model_selection.py` | Part 2 全部代码，运行方法：`python model_selection.py` |
| `Appendix_Model_Selection.md` | 报告用的 Appendix — Model Selection（英文） |
| `model_selection_output/final_model_summary.txt` | M5 的完整回归输出 |
| `model_selection_output/table_*.csv` | 模型比较、交互项、逐个删变量的结果表 |
| `model_selection_output/figure5–8*.png` | 报告用的图 5–8（成员 1 已用了图 1–4） |

有问题随时在群里问我。
