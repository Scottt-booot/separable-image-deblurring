# 可分离图像去模糊的直接求解与正则化

[English README](README.md)

模糊观测发生极小变化时，数据残差可能仍接近机器精度，而恢复图像已明显改变。本项目研究这种现象在可分离去模糊中何时发生，以及两阶段正则化能怎样改变结果。

模型为 $A_\ell X A_r = B$。项目对比库函数 LU、库函数 QR 和自实现 Householder QR。自实现方法保存反射向量，将反射直接作用到多列右端项。实验固定合成原图，比较两种模糊核，并在同一核下比较等 Frobenius 范数、不同方向的扰动。

## 实验结果

对 $96\times96$ 合成水果图施加对称模糊。在相对幅度为 $10^{-8}$ 的条件下，得到以下相对 Frobenius 前向误差。

| 扰动 | 直接求解 | 两阶段正则化 |
|---|---:|---:|
| 无扰动 | $3.09\times10^{-10}$ | 5.46% |
| 固定种子的随机方向 | 0.76% | 5.46% |
| 最敏感方向 | 21.27% | 5.46% |

最敏感方向直接解的相对数据残差为 $2.24\times10^{-16}$。正则化参数在另一张合成建筑图上选定，然后用于水果图。该参数减少了敏感扰动下的误差，也引入了无扰动偏差。以相同水果图为对照，运动模糊的双侧条件数约为 35，对称模糊约为 $2.20\times10^7$。

![同一张合成图在两种模糊核和等幅扰动下的相对前向误差](results/perturbations.png)

[重建对照图](results/reconstructions.png) · [完整扰动记录](results/perturbations.csv) · [无噪声方法对照](results/noise_free.csv)

## 运行实验

使用 Python 3.11 或更高版本。在同一个 Python 环境中，从仓库根目录运行以下命令。

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python experiments/run_benchmark.py --output outputs/benchmark
```

所有图像像素均在运行时按公式生成。源代码、实验配置、测试和精选结果的具体职责见结构说明。 [目录和数据流](docs/project_structure.md) · [数值方法](docs/methods.md) · [复现指南](docs/reproducibility.md) · [数据来源](data/README.md)
