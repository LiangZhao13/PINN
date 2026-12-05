# SWellEx‑96 海试局限与补充结果

本文件供论文方法、局限及补充材料撰写使用。精简版海试从已完成的广泛探索中事后聚焦于 S5 深源的联合留出阵列响应。重跑沿用同一事件和同一切分，因此属于复现。完整版本及以下数值固定在提交 `679f329`，包括原先的代码、逐窗逐频结果、表格和图。 [完整海试归档](https://github.com/LiangZhao13/PINN/tree/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial) · [完整 notebook](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/03_seatrial_swellex96.ipynb)

## S5 VLA 严格留出下的强对照

联合留出任务在已知拖船距离坐标处预测阵列响应。完整模型的相干度为 0.3201，距 VLA 超过 5.3 km 的联合留出子集为 0.2505。差值为完整模型减对照。区间按同一事件两个连续测试航段内的五分钟块进行配对重采样。

| 对照 | 联合留出相干度 | >5.3 km 相干度 | 完整模型减对照 | 95% 配对分块区间 |
|---|---:|---:|---:|---:|
| 宽带单层 KRAKEN MFI | 0.3142 | 0.2267 | +0.0060 | [−0.0246, +0.0386] |
| 宽带两层 KRAKEN MFI | 0.3088 | 0.2257 | +0.0114 | [−0.0111, +0.0347] |
| 平滑模态校正 + 阵倾自校准 | 0.3369 | 0.2535 | −0.0167 | [−0.0394, +0.0061] |
| 完整模型的固定垂直阵变体 | 0.3149 | 0.2398 | +0.0053 | [−0.0114, +0.0211] |
| Bachman 三层 KRAKEN 调查参考 | 0.3035 | 0.2149 | +0.0166 | [−0.0167, +0.0503] |

平滑模态校正用二次 Chebyshev 形式替换神经色散项，关闭逐模波数及衰减残差，保留逐模幅度、两层 Robin、阵倾和源深自由度。它在这次实测中取得最高点估计。现有结果不足以确认神经色散校正相对平滑校正的额外收益，也不足以确认 S5 VLA 阵倾自由度单独带来的提升。单层和两层 MFI 分别完成 195 和 351 次全宽带目标评估，两者均耗尽预设搜索预算，未达到停止容差。 [严格留出结果表](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial1b_s5_vla_hydrophone_extrapolation.csv) · [全部配对区间](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial1b_s5_vla_paired_block_deltas.csv)

精简版的正面比较也应按完整配置解释。多模与单参考波数 PINN 共用声学划分与 CSDM 观测，但空间表示、边界处理和几何自由度有差异，无法从中识别某个组件的独立贡献。名义半空间是未经声学校准的参考。事件内分块区间只描述 S5 两条测试航段，跨事件复现仍需独立数据。

## S5 VLA 事件内测距

- 深源 J‑15 的完整模型原始 GPS 测距 RMSE 为 **284.1 m**，被动 MFI 为 **223.0 m**。较高的原位 CSDM 拟合分数在这里没有转化为较低的测距误差。
- 浅源 J‑13 的完整模型和被动 MFI 分别为 **348.5 m** 和 **1610.4 m**。完整模型使用浅源整段声学数据拟合，MFI 则复用深源校准环境，二者的拟合信息量不对称。MFI 的声学初始距离来自 Bartlett，其校准窗索引来自 GPS 距离筛选。原始 GPS 参考来自拖船，声源拖曳偏移对绝对测距误差有影响。 [VLA 跟踪结果](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial1_s5_vla_tracking_and_coherence.csv)

## S5 TLA 阵倾与离线跟踪

- 调查倾角为 **43.50°**。名义 KRAKEN 声学网格搜索加动态规划在深源上已给出 **44.0°** 的初始化，可微拟合后为 **44.65°**。尚缺同几何自由度、仅用经典搜索加动态规划的跟踪对照，无法量化可微校准的独立收益。
- 浅源估计为 **45.96°**，沿用深源倾角与径向投影初始化。深源和浅源的离线 Viterbi RMSE 分别为 **295.2 m** 和 **454.6 m**，实测几何加 Bachman 模型参考分别为 **235.6 m** 和 **446.2 m**。Viterbi 全序列回溯使用了后续声学窗口。 [TLA 结果](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial2_s5_tla_tilt_selfcal.csv)

## S59 水面船干扰

- 原始高源级 Set 1 的双源 GPS RMSE 为 **404.2 m**，名义 Bartlett 为 **370.7 m**。零陷门触发 **0 次**。
- 原始低源级 Set 2 以同一个学习阵列响应作对照。打开零陷后，中位绝对误差从 **1637.2 m** 降至 **527.0 m**，400 m 内锁定率从 **29.6%** 提至 **48.1%**，但 RMSE 从 **1629.2 m** 增至 **2250.3 m**。典型窗口和尾部误差给出了方向不同的结论。
- 受控 −5 dB 混合下，双源和单源 RMSE 分别是 **370.3 m** 和 **1430.8 m**。这是同批录音的目标频点与邻频 CSDM 混合，−5 dB 条件同时用于拟合和评分。−10 dB 双源 RMSE 为 **1888.8 m**，单源为 **1853.7 m**。这些结果用于说明算法的条件依赖性。 [S59 结果](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial3_s59_interference_localization.csv)

## Geo-Robin 地声可辨识性

五组实测拟合的上层厚度为 **21.56–28.17 m**，调查值为 **23.5 m**，拟合初值为 **25 m**。上层声速拟合约 **1895–1900 m/s**，调查参考为 **1582.7 m/s**。对调查模型的反射损失 RMSE 约 **4.02–4.04 dB**，名义先验为 **4.17 dB**。论文宜将这部分解释为等效海底约束。独立识别七个地声参数仍需不确定性与灵敏度证据。 [地声结果](https://github.com/LiangZhao13/PINN/blob/679f3299f2e3f6bd32c9bb2e27c1c397109b6001/results/03_seatrial/metrics/seatrial_cross_event_geoacoustic_summary.csv)

## 建议的论文表述

在 SWellEx‑96 S5 的一个已知距离坐标设定下，本文多模 CSDM 配置对联合留出的阵元和航段取得了高于单参考波数 CSDM 配置的平均相干度。主文应说明海试分析范围为事后聚焦，并保留强对照的结果和完整实验链接，避免把配置间对比扩大为神经校正独立有效或跨海域普遍优越的证据。
