# 实验四：基于朴素贝叶斯的手写数字分类

尚文轩，2412456，班号0968，指导教师孙国磊。

## 运行

在本目录执行：

```powershell
python -m pip install -r requirements.txt
python exp_4.py
```

默认数据为 `data/semeion.data`，输出位于 `outputs/`。也可执行：

```powershell
python exp_4.py --data data/semeion.data --output outputs --seed 42
```

## 实验设置

手写最大余数分层采样，固定种子42，训练1115条、测试478条。高斯朴素贝叶斯在训练集内部进行五折分层验证，选择方差平滑系数；测试集不参与参数选择。另给出固定平滑高斯基线与Bernoulli模型对照。

`exp_4.py` 包含分层划分、两种朴素贝叶斯模型、混淆矩阵、Precision/Recall/F1、ROC/AUC和绘图的全部实现。

## 文件

- `实验报告.pdf`：实验原理、步骤、运行截图、结果与分析。
- `exp_4.py`：实验程序。
- `requirements.txt`：运行依赖。
- `data/`：Semeion数据及原始说明。
- `outputs/`：划分索引、验证结果、逐类指标、测试预测、ROC数据、图像与截图。
