# Research Handoff — 方向一：多模解调宽带与相位无关水声物理信息神经网络（MM-CSDM-PINN）

> **本轮更新**　新增 §4.5 的 52 次 Geo-Robin 多初值拟合和 §5.5 的 12 次 S5 已知距离 MFI 预算试验。原始表格继续用于复核原配置。讨论地声可辨识性和经典方法排序时，应同时报告新增结果。
> **目标期刊**：*Journal of the Acoustical Society of America (JASA)*（首选）/ *IEEE Journal of Oceanic Engineering (IEEE JOE)* / *Ocean Engineering (OE)*。

---

## 一、研究问题与前沿文献缺口（Research Problem & Gaps）

2024–2026 年水声物理信息神经网络（PINN）以 **OceanPINN 脉络**（Park et al., JASA 2024/2025; Adaptive-PINN, JASA-EL 2025; PreT-OceanPINN, JASA 2025.11; PE-based PIML, JASA 2026.01; SA-PINN, JASA-EL 2026.04; RPINN, JASA 2026.10）为主流，但在物理建模与真实被动声呐工程中仍存在四大硬伤：

1. **单参考波数 $k_0$ 包络解调在 200–400 Hz 失效**：现有方法普遍假设 $p(r,z) = H_0^{(2)}(k_0 r)\psi(r,z)$（$k_0 = \omega/1500$）并逐频独立训练。而在浅海波导（如 SWellEx-96）中高频段，大量简正波共存且干涉剧烈——OALIB KRAKEN 实测计算表明，**`388 Hz` 时 SWellEx-96 三层波导总能量的 99% 分散在前 74 阶简正波中（$c_{\text{ph}} \le 1863.8\text{ m/s}$，总共 360 阶候选模态）**。单一 $k_0$ 无法消除多模拍频振荡，即便彻底修复激活尺度、边界条件与训练步数后，坐标 PINN/SIREN 仍在 `201–388 Hz` 未观测上层（`0–94 m`）与远距外推段出现严重衰减。
2. **已知发射端绝对相位与声源级的强假设**：几乎所有既有工作直接对复声压 $p(r,z)$ 拟合 MSE，隐含了发射端相干同步参考与已知声源级（SL）的理想前提，一旦进入真实被动声呐（随机快拍初相 $\varphi_{j,f}^{(\ell)} \sim \mathcal{U}[-\pi,\pi]$、未知宽带源级 $A_f$），复声压 MSE 直接崩溃。
3. **自由海底边界失约束 vs. 硬壳地声先验失配**：自由神经网络海床导纳缺少地声色散耦合，容易过拟合观测点而无法真正约束水平波数 $k_m$；而简化截断/硬海底边界在未知多层沉积层与上坡楔形地形下会导致模态相位快速漂移。
4. **缺乏强水面干扰船抗干扰能力**：真实海试（如 SWellEx-96 Event S59）常伴随近场强水面船宽带干扰（$\text{SIR} < 0\text{ dB}$），传统 Bartlett 与单源 PINN 被干扰船俘获，传统 Capon/MVDR 在地声先验失配下发生严重的期望信号自消（Self-Nulling）。

---

## 二、公平基准五项重构要点与 `MM-CSDM-PINN` 架构

在 [01_benchmark_validation.ipynb](01_benchmark_validation.ipynb) 中，我们针对“对比公平性、求解器独立性与物理严格性”完成了五项根本性升级：

### 2.1 五项公平与严谨性升级
1. **第三方权威独立真值求解器（杜绝同源误差）**：
   - 平底波导（B1a、B1b、B3）真值全部由官方 **OALIB Fortran KRAKEN（`kraken.exe + field.exe`）** 生成；
   - 上坡楔形变水深波导（B2，$H(r): 216.5\text{ m} \to 156.5\text{ m}$）真值由 **RAM v1.5（`PyRAM`）** 生成；
   - 并与自行编译的 NRL 官方 Fortran `ram` 完成交叉校验。
2. **统一盲测先验（Shared Blind Prior）**：所有经典方法、单 $k_0$ 神经网络基线与本文 `MM-CSDM-PINN` 仅已知官方 CTD（`i9606.prn`）、水深 $H(r)$ 与稀疏 VLA 观测（`94.125–212.250 m`），均从**完全一致的失配名义半空间先验**出发：
   $$c_{\text{nom}} = 1950\text{ m/s}, \qquad \rho_{\text{nom}} = 1.85\text{ g/cm}^3, \qquad \alpha_{\text{nom}} = 0.15\text{ dB/(km}\cdot\text{Hz)}$$
3. **全面补充经典水声标杆基线**：
   - **B1a 相干场**：新增 `Nominal Halfspace`、`Tikhonov Modal LS`（基于名义先验模态正则化反演）与宽带差分进化匹配场反演 `Broadband MFI`（KRAKEN）；
   - **B1b 被动场**：新增 `Nominal Halfspace` 与相位无关宽带差分进化反演 `Broadband Passive MFI`；
   - **B2 斜坡楔形场**：新增 `Nominal Adiabatic`（KRAKEN 6 锚点绝热）、`Nominal RAM` 与 `Broadband MFI + RAM`（利用 DE 半空间反演驱动宽角 PE 正演）；
   - **B3 强干扰定位**：在同一盲测先验下纳入 `Classical Bartlett (Nom)`、对角加载自适应 `Classical MVDR (Nom)`（`0.05 I / N`）、特征投影抑制 `Classical DMR-MFP (Nom)`，并额外提供借助 B1b 无干扰干净标定轨道的 `Classical DMR-MFP (Clean-MFI)` 作为上界参考。
4. **全面修复单 $k_0$ 神经网络基线（消除人为劣化）**：删除原有垂直坐标 `tanh(z/12)` 畸变映射，改用线性物理坐标归一化；引入 $O(1)$ 量纲对齐的 PDE 残差归一化 $\max(0.08 k_0^2, 0.008)$；显式加入海面软边界 $|\psi(r,0)|^2$ 与共享盲测 `geo_robin` 海底阻抗边界；补齐未混叠 `121×55` KRAKEN 预训练栅格（`PreT-OceanPINN`）并将所有单 $k_0$ 模型均按完整容量（`width=64, depth=4`，6 频共 `76,812` 参数，`steps=900`, `n_col=384`）充分训练——B1a 相干 `49 Hz` 均已正常收敛至 **0.776–0.874**。
5. **删去自由 `robin_net`，替换为物理 7 参数两层流体地声 Robin 边界 + 严格统一超参 `MM_UNIFIED_CFG`**：
   - 将原无物理结构限制的神经网络导纳替换为**仅 7 个连续物理标量参数**的 2 层流体海床精确传输线解析阻抗模型：
     $$\boldsymbol{\phi}_{\text{geo}} = (d_1, c_1, \rho_1, \alpha_1, c_2, \rho_2, \alpha_2), \qquad \eta_{\text{eff}} = \eta_1 \frac{1 - R_{12} e^{-2 i k_{z,1} d_1}}{1 + R_{12} e^{-2 i k_{z,1} d_1}}$$
     通过 $O(h^3)$ Sturm–Liouville ODE 强化海床导数 $\Phi'_m(H_k)$ 与残差 $\partial_z \Phi_m|_{H_k} + i \eta_{\text{eff}} \Phi_m|_{H_k} = 0$ 真正从物理上双向约束水平波数 $k_m$；
   - 全宽带 6 频联合参数量由 `5,555` 进一步精简至 **4,240**（仅单 $k_0$ PINN 基线的 **1/18**）；
   - 平底（B1a/B1b/B3）与斜坡（B2）使用**同一套超参 `MM_UNIFIED_CFG`**（`Nz_shot=180`、`steps=240`、`warmup_steps=40`、`lr=6e-3`、`eta_min=4e-4`、`w_tl=0.10`、`w_rob=0.15`、`w_reg_A=1.5e-2`、`w_reg_k=4e-2`）、同一严格正衰减参数化与零超参分支的统一水深耦合缩放因子 $(H_{\text{ref}} - H(r))/H_{\text{ref}}$。

---

## 三、第一阶段实测结果总览

### 3.1 独立求解器与数学算子交叉校验
- **PyTorch 复数 Hankel 函数 `hankel2_asymp` vs SciPy**：$|z| \in [150, 7000]$ 区间最大相对误差 $H_0^{(2)} = 2.993 \times 10^{-12}$，$H_1^{(2)} = 3.647 \times 10^{-12}$（Check 1 通过）。
- **OALIB KRAKEN vs `PyRAM` 平底波导交叉校验**：标准 Pekeris `50 Hz` 相干度 **0.99877**；SWellEx-96 三层海床 `388 Hz` 复杂波导相干度 **0.95561**（Check 2 通过）。
- **官方编译 NRL Fortran `/usr/local/bin/ram` vs `PyRAM` 斜坡楔形 `148 Hz` 交叉校验**：`tl.line` 全距离传播损失平均绝对误差 **MAE = 0.08393 dB**，相关系数 **$r = 0.99983$**（Check 3 通过）。

### 3.2 Benchmark 1：SWellEx-96 宽带波导重构与定位（`KRAKEN` 真值，`49–388 Hz`）

> 设定：稀疏 VLA 观测区间 `r in [1.0, 3.4] km`（40 个距点，`SNR = 15 dB`, `L = 10` 快拍），`0–90 m` 上层水体与 `3.4–4.0 km` 远距段完全未观测；B1b 额外加入快拍随机未知初相与随频跳变未知声源级 $A_{\text{src}} = [1.2, 0.8, 1.9, 0.6, 2.2, 1.0]$。

| 场景 | 类别 | 方法 | `Coh_All` | `Coh_Upper` (0–90 m) | `Coh_Extrap` (3.4–4.0 km) | `49 Hz Coh` | `388 Hz Coh` | `TL_MAE` (dB) | `MFP_RMSE` (m) | 参数量 | 耗时 (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1a 相干** | 经典 | `Nominal Halfspace` | 0.5035 | 0.5138 | 0.4445 | 0.4608 | 0.5348 | 5.40 | 46.11 | 1 | 0.32 |
| | 经典 | `Broadband MFI` | 0.8569 | 0.8502 | 0.8398 | 0.8443 | 0.8774 | 3.57 | 20.68 | 4 | 9.83 |
| | 经典 | `Tikhonov Modal LS` | 0.8985 | 0.8975 | 0.8224 | 0.8184 | 0.9262 | 3.05 | 12.99 | 264 | 0.24 |
| | 神经 | `OceanPINN` | 0.6341 | 0.3370 | 0.4469 | 0.7757 | 0.5171 | 7.20 | 51.53 | 76,812 | 35.88 |
| | 神经 | `Adaptive-PINN` | 0.6471 | 0.4036 | 0.5544 | 0.8003 | 0.4285 | 7.77 | 9.49 | 76,812 | 36.08 |
| | 神经 | `PreT-OceanPINN` | 0.6605 | 0.3680 | 0.5089 | 0.8233 | 0.5309 | 6.75 | 58.29 | 76,812 | 36.38 |
| | 神经 | `SA-PINN` | 0.7175 | 0.4863 | 0.4961 | 0.8738 | 0.5521 | 4.81 | 57.80 | 76,812 | 32.03 |
| | **本文** | **`MM-CSDM-PINN`** | **0.9756** | **0.9690** | **0.9822** | **0.9575** | **0.9728** | **1.66** | **0.00** | **4,240** | **18.97** |
| **B1b 被动** | 经典 | `Nominal Halfspace` | 0.5035 | 0.5138 | 0.4445 | 0.4608 | 0.5348 | 5.40 | 46.11 | 1 | 0.41 |
| | 经典 | `Broadband Passive MFI` | 0.8472 | 0.8426 | 0.8227 | 0.8358 | 0.8749 | 3.68 | 22.25 | 4 | 12.15 |
| | 神经 | `OceanPINN (MSE)` | 0.4587 | 0.3073 | 0.3376 | 0.5239 | 0.2121 | 7.46 | 444.59 | 76,812 | 35.30 |
| | 神经 | `PreT-OceanPINN (MSE)` | 0.5026 | 0.3072 | 0.3727 | 0.6097 | 0.3329 | 7.23 | 554.27 | 76,812 | 37.66 |
| | 神经 | `SA-PINN (MSE)` | 0.5824 | 0.3629 | 0.4108 | 0.6378 | 0.4598 | 5.79 | 446.50 | 76,812 | 45.45 |
| | 神经 | `Single-k0 CSDM-PINN` | 0.4015 | 0.3142 | 0.2593 | 0.7221 | 0.2773 | 5.91 | 481.03 | 76,812 | 33.96 |
| | **本文** | **`MM-CSDM-PINN`** | **0.9609** | **0.9500** | **0.9715** | **0.9410** | **0.9387** | **2.01** | **0.00** | **4,240** | **19.77** |

- B1a 与 B1b 的源深估计为 53.53 和 53.52 m，设定值为 54.0 m。上层厚度从 25 m 出发分别拟合到 21.74 和 22.71 m，设定值为 23.5 m。相应的等效声速为 1839.1 和 1840.2 m/s，偏离生成模型的 1572.368–1593.016 m/s 梯度。单次厚度接近设定值不能证明七参数可辨识，详见 §4.5。

### 3.3 Benchmark 2：上坡楔形变水深波导（`RAM v1.5` 真值，$H(r): 216.5\text{ m} \to 156.5\text{ m}$）

| 类别 | 方法 | `Coh_All` | `Coh_Upper` (0–90 m) | `Coh_Extrap` (3.4–4.0 km) | `49 Hz Coh` | `94 Hz Coh` | `388 Hz Coh` | `TL_MAE` (dB) | 耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 经典 | `Nominal Adiabatic` | 0.3621 | 0.4828 | 0.3495 | 0.5132 | 0.4407 | 0.2149 | 5.47 | 2.16 |
| 经典 | `Nominal RAM` | 0.5305 | 0.5459 | 0.4464 | 0.5186 | 0.5301 | 0.5328 | 5.25 | 52.18 |
| 经典 | `Broadband MFI + RAM` | **0.9295** | **0.9160** | **0.9554** | 0.8503 | 0.9076 | **0.9587** | **2.65** | 90.95 |
| 神经 | `OceanPINN (MSE)` | 0.3648 | 0.2547 | 0.1767 | 0.5203 | 0.4194 | 0.2275 | 8.61 | 26.35 |
| 神经 | `Single-k0 CSDM (Trunc BC)` | 0.3543 | 0.3405 | 0.3109 | 0.4863 | 0.4496 | 0.2691 | 6.10 | 31.62 |
| 神经 | `Single-k0 CSDM (Neumann BC)` | 0.3904 | 0.3596 | 0.3138 | 0.5505 | 0.5145 | 0.2646 | 6.08 | 31.94 |
| 神经 | `Single-k0 CSDM (Geo-Robin BC)` | 0.3873 | 0.3353 | 0.2928 | 0.6972 | 0.4740 | 0.2401 | 6.04 | 31.12 |
| **本文** | **`MM-CSDM-PINN (Geo-Robin)`** | **0.8056** | **0.8899** | **0.8409** | **0.9023** | **0.9114** | 0.5545 | 2.97 | 62.61 |

> **关键物理解读（低频反超 vs. 高频模态耦合边界）**：
> - 斜坡案例的源深与等效沉积层厚度拟合值为 53.40 m 和 23.44 m。49 和 94 Hz 相干度分别为 0.9023 和 0.9114，高于单层 MFI + RAM 的 0.8503 和 0.9076。该对比同时改变传播模型和底质参数化，无法单独归因于 Robin 边界。
> - 高频段（`201–388 Hz`）上坡耦合极强：我们额外用**已知真实三层海床与真实源深 $54\text{ m}$ 的 Oracle 绝热 KRAKEN 求解器**对比 `RAM v1.5` 真值，验证其在 `388 Hz` 的物理绝热天花板仅为 **`0.3797`**（外推 **`0.5577`**），而 `MM-CSDM-PINN` 借助跨频耦合色散与斜坡幅度补偿达到了 **`0.5545`**（外推 **`0.6811`**）。在地形完全精确已知的前提下，具备完整步进耦合 PE 求解器的 `Broadband MFI + RAM`（`0.9295`）在高频耦合段仍占优——这一物理边界为下一步与可微 PE / 耦合模融合指明了清晰方向。

### 3.4 Benchmark 3：强水面船干扰下的被动双源测距定深（`KRAKEN` 真值）

目标深 `54.0 m`（`1450 -> 3750 m`，25 个时刻），近场干扰船深 `6.0 m`（掠过 CPA `1050 m`），`L = 12` 随机快拍、`SNR = 15 dB`：

| 类别 | 方法 | `SIR = +5 dB` | `SIR = 0 dB` | `SIR = -3 dB` | `SIR = -5 dB` | `SIR = -6 dB` | `SIR = -10 dB` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 盲测经典 | `Classical Bartlett (Nom)` | 72.77 m / 88.0% | 853.51 m / 68.0% | 1490.05 m / 4.0% | 1489.38 m / 4.0% | 1486.47 m / 4.0% | 1486.98 m / 4.0% |
| 盲测经典 | `Classical MVDR (Nom)` | 840.01 m / 20.0% | 979.68 m / 12.0% | 919.08 m / 12.0% | 918.29 m / 12.0% | 936.41 m / 16.0% | 997.90 m / 12.0% |
| 盲测经典 | `Classical DMR-MFP (Nom)` | 1495.54 m / 4.0% | 796.04 m / 48.0% | 72.79 m / 84.0% | 69.10 m / 88.0% | 73.45 m / 84.0% | 73.34 m / 84.0% |
| 预标定经典 | `Classical DMR-MFP (Clean-MFI)` | 1420.11 m / 4.0% | 28.78 m / 100.0% | 24.93 m / 100.0% | 25.25 m / 100.0% | 24.44 m / 100.0% | 24.87 m / 100.0% |
| 神经消融 | `Single-k0 CSDM (1D Replica)` | 101.04 m / 88.0% | 182.60 m / 88.0% | 579.55 m / 88.0% | 502.14 m / 88.0% | 502.69 m / 88.0% | 1075.20 m / 36.0% |
| 神经消融 | `Single-Source MM-CSDM` | 21.39 m / 100.0% | 660.17 m / 88.0% | 1426.48 m / 4.0% | 1427.02 m / 4.0% | 1426.79 m / 4.0% | 1425.75 m / 4.0% |
| **盲测本文** | **`Dual-Source MM-CSDM (Ours)`** | **21.25 m / 100.0%** | **19.45 m / 100.0%** | **20.99 m / 100.0%** | **20.82 m / 100.0%** | **21.80 m / 100.0%** | **18.26 m / 100.0%** |

*注：表中指标为 `Range RMSE / 成功率 (<100 m)`（完整定深 `Depth RMSE` 与 `PSR` 详见 [benchmark3_dualsource_sir_metrics.csv](results/01_benchmark/metrics/benchmark3_dualsource_sir_metrics.csv)）。*
- **全 SIR 域唯一全程 100% 且高精度**：`Classical DMR-MFP` 在强目标区间（`SIR = +5 dB`）会误将目标当成第一主模态予以对消而彻底崩溃（`1420–1496 m`）；`Classical MVDR (Nom)` 在盲测环境失配下产生目标自消（`840–998 m`）。而完全盲测训练（`29.56 s`，反演 `d1 = 22.22 m`）的 `Dual-Source MM-CSDM (Ours)` 在 `+5 dB` 至 `-10 dB` 全部 6 档下保持 **100.0% 成功率**、**`18.26–21.80 m` 测距误差**与 **`2.0–2.3 m` 定深误差**（接近 `15 m / 4 m` 网格半步极限），在 `-5 / -10 dB` 下亦反超了借助干净 B1b 轨标定地声参数的 `Classical DMR-MFP (Clean-MFI)`（`20.82 / 18.26 m` vs `25.25 / 24.87 m`）。

### 3.5 生成图件与指标文件索引

- 图件：[fig1](results/01_benchmark/figures/fig1_swellex_env_and_envelope_motivation.png) · [fig2](results/01_benchmark/figures/fig2_benchmark1_broadband_comparison.png) · [fig3](results/01_benchmark/figures/fig3_dispersion_and_wavenumber_recovery.png) · [fig4](results/01_benchmark/figures/fig4_benchmark2_sloping_wedge_robin.png) · [fig5](results/01_benchmark/figures/fig5_benchmark3_dualsource_sir_localization.png)
- 数据：[benchmark1_coherent_metrics.csv](results/01_benchmark/metrics/benchmark1_coherent_metrics.csv) · [benchmark1_passive_metrics.csv](results/01_benchmark/metrics/benchmark1_passive_metrics.csv) · [benchmark2_sloping_metrics.csv](results/01_benchmark/metrics/benchmark2_sloping_metrics.csv) · [benchmark3_dualsource_sir_metrics.csv](results/01_benchmark/metrics/benchmark3_dualsource_sir_metrics.csv) · [computational_efficiency.csv](results/01_benchmark/metrics/computational_efficiency.csv) · [summary_report.json](results/01_benchmark/metrics/summary_report.json)

---

## 四、第二阶段：消融实验与鲁棒性边界验证（`02_ablation_validation.ipynb`）

> 第二阶段完整复用了第一阶段相同的独立正演（OALIB Fortran `KRAKEN` & `RAM v1.5 / PyRAM`）、共享盲测先验（`c_nom=1950 m/s, rho_nom=1.85 g/cm^3, alpha_nom=0.15 dB/(km*Hz)`）与严格统一配置 `MM_UNIFIED_CFG`，全面拆解各核心模块贡献与工程部署边界。

### 4.1 Block A1：架构核心组件与 7 参数 Geo-Robin 边界消融

1. **平底被动场组件逐项消融（`KRAKEN`, `40` 观测距，`49–388 Hz` 均方差未知源级与随机初相）**：

| 消融变体 (`Flat_40pt`) | `Coh_All` | `Coh_Upper` (0–90 m) | `Coh_Extrap` (3.4–4.0 km) | `388 Hz Coh` | `TL_MAE` (dB) | `MFP_RMSE` (m) | $\hat{d}_1$ (m) | 参数量 | 耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full MM-CSDM-PINN (Ours)`** | **0.9684** | **0.9596** | **0.9797** | **0.9752** | **1.83** | **0.00** | **22.99** | **4,240** | **24.5** |
| `w/o Rel-TL Fringe (w_tl=0)` | 0.9534 | 0.9409 | 0.9628 | 0.9477 | 2.19 | 0.00 | 22.91 | 4,240 | 21.3 |
| `w/o Cross-Freq Sharing (Indep)` | 0.9315 | 0.9233 | 0.9320 | 0.9827 | 2.27 | 0.00 | 27.16 | 17,490 | 66.7 |
| `w/o z_s Self-Cal (Fixed 80m)` | 0.6857 | 0.7049 | 0.6545 | 0.6276 | 4.69 | 15.37 | 24.75 | 4,239 | 20.6 |
| `w/o Multi-Mode (Single-k0 CSDM)` | 0.3984 | 0.3549 | 0.2616 | 0.2506 | 6.14 | 492.23 | — | 76,812 | 38.2 |
| `w/o CSDM Loss (Direct MSE)` | 0.0723 | 0.1042 | 0.0081 | 0.0220 | 16.27 | 1579.98 | 26.71 | 4,240 | 19.9 |

2. **Robin 海底阻抗形态对比（40 距平底 / 4 距短轨外推 / `RAM v1.5` 斜坡）**：
   - 4 个观测距离为 1.00、1.12、1.24 和 1.36 km。按 02 中统一的外推掩码（>3.4 至 4.0 km），Geo-Robin 相干度为 0.8318，关闭 Robin 为 0.8258，固定单层为 0.8782，自由导纳网络为 0.9397。该组结果未显示 Geo-Robin 在不同边界形式间普遍占优。
   - 在 **`RAM v1.5` 上坡楔形波导** 下，`Full MM-CSDM-PINN (Geo-Robin)` 取得 **`0.8080`**（上层 `0.8941`、盲外推 `0.8397`、盲反演 `d1 = 23.89 m`），高于关闭斜坡耦合 `w/o Slope Coupling (A_slope=0)`（`0.8048`）与僵化先验 `Fixed Mismatched 1-Layer Robin`（`0.8041`），大幅领先 `Single-k0 CSDM`（`0.3389`）。

### 4.2 Block A2 & A3：双源零陷机制拆解与物理离散灵敏度

- **双源强干扰各组件消融（`SIR = -5 / -10 dB`, `KRAKEN` 真值）**：
  - `Full Dual-Source MM-CSDM (Ours)` 在 `+5 / 0 / -3 / -5 / -6 / -10 dB` 全程保持 **100.0% 成功率**（`-5 dB: 33.46 m`，`-10 dB: 31.18 m`，`Depth RMSE = 2.0 m`）；
  - 退化为粗格点单秩正交投影 `w/o Fine Rank-2 Patch (Coarse R1)` 时，`-10 dB` 误差恶化至 **540.08 m（84.0%）**；关闭双源子空间训练（`Rank-1 Train`）在 `-5 / -10 dB` 恶化至 **283.85 m / 1178.30 m（44.0%）**；使用名义半空间拷贝做零陷（`Nom + Patch`）在 `-10 dB` 崩溃至 **1424.87 m（12.0%）**；彻底关闭子空间零陷直接退化至 **1430.35 m（4.0%）**。
- **模态相速度截断 $c_{\max}$ 与 Numerov 网格 $N_{z,\text{shot}}$ 灵敏度**：
  - $c_{\max}$ 从 `1540`（`388 Hz` 仅 `28` 模态）增至 `1950–2250 m/s`（`72–84` 模态）时，全宽带相干度由 `0.7983` 单调攀升并收敛于 **0.9653–0.9680**（与 Stage 1 理论分析 `388 Hz` 99% 能量需约 `74` 阶模态精确吻合）；
  - $N_{z,\text{shot}}$ 由 `60` 增至 `180` 时，`388 Hz` 相干度从 `0.8208` 收敛至 **0.9752**（均值 `0.9684`, `21.0 s`），证明统一配置 `Nz_shot=180` 处于物理数值收敛平台。

### 4.3 Block A4 & A5：极限观测稀疏度、低 SNR 与环境失配 / 阵倾可微自校准

| 实验维度 | 极限测试工况 | `Broadband Passive MFI` (`Coh_All / MFP RMSE`) | **`MM-CSDM-PINN (Ours)`** (`Coh_All / MFP RMSE`) | 核心结论 |
| :--- | :--- | :---: | :---: | :--- |
| **极低信噪比 (A4)** | `SNR = -5 dB` (`L=10`) | `0.8495 / 20.68 m` | **`0.9176 / 3.35 m (100%)`** | `0..20 dB` 稳定 `0.958–0.970 / 0.0 m` |
| **水听器抽稀 (A4)** | `N_hyd = 5` 元 (`94–212 m`) | `0.8324 / 24.65 m` | **`0.9561 / 0.00 m (100%)`** | 仅 5 个下层阵元仍重构上层 `0.9465` |
| **快拍稀缺 (A4)** | `L = 1` 单快拍 (`SNR=10 dB`) | `0.8413 / 22.75 m` | **`0.9649 / 0.00 m (100%)`** | 秩-1 被动单快拍无损相干重构 |
| **未建模水深偏移 (A5)** | $\Delta H = -4.0 / +4.0\text{ m}$ | `0.6847 / 48.20 m` · `0.6257 / 75.67 m (92.5%)` | **`0.9332 / 0.00 m` · `0.7434 / 12.77 m (100%)`** | 软色散微调显着缓解硬壳 MFI 失配 |
| **内波声速扰动 (A5)** | $\Delta c_{\text{IW}} = +5.0\text{ m/s}$ | `0.6668 / 20.26 m` | **`0.8517 / 0.00 m (100%)`** | 对未建模温跃层内波保持强鲁棒性 |
| **未建模阵倾 (A5)** | VLA 倾角 **+4.0° / +6.0°** | `0.8702 / 132.9 m (80%)` · `0.0225 / 1211.1 m (22.5%)` | **Fixed Vert**: `0.2693 / 821.7 m` · `0.1894 / 914.1 m`<br>**`+ Diff-Tilt SelfCal`**: **`0.9657 / 0.0 m` ($\hat{\theta}=4.01^\circ$)** · **`0.9490 / 0.0 m` ($\hat{\theta}=6.01^\circ$)** | **仅增 1 个可微阵倾标量即在 `0°–6°` 实现 `0.01°–0.02°` 级盲校准，量化了仿真条件下的阵倾校准收益** |

### 4.4 全阶段生成产物索引

- **第一阶段（`01_benchmark_validation.ipynb` & [01_benchmark_validation_results.zip](01_benchmark_validation_results.zip)）**：
  - 图件：[s1_fig1](results/01_benchmark/figures/fig1_swellex_env_and_envelope_motivation.png) · [s1_fig2](results/01_benchmark/figures/fig2_benchmark1_broadband_comparison.png) · [s1_fig3](results/01_benchmark/figures/fig3_dispersion_and_wavenumber_recovery.png) · [s1_fig4](results/01_benchmark/figures/fig4_benchmark2_sloping_wedge_robin.png) · [s1_fig5](results/01_benchmark/figures/fig5_benchmark3_dualsource_sir_localization.png)
  - 指标：`results/01_benchmark/metrics/{benchmark1_coherent_metrics,benchmark1_passive_metrics,benchmark2_sloping_metrics,benchmark3_dualsource_sir_metrics,computational_efficiency}.csv` 与 `summary_report.json`
- **第二阶段（[02_ablation_validation.ipynb](02_ablation_validation.ipynb) & [02_ablation_validation_results.zip](02_ablation_validation_results.zip)）**：
  - 图件：[s2_fig1](results/02_ablation/figures/fig1_architecture_and_robin_ablation.png) · [s2_fig2](results/02_ablation/figures/fig2_dualsource_nulling_ablation.png) · [s2_fig3](results/02_ablation/figures/fig3_modal_cutoff_and_grid_sensitivity.png) · [s2_fig4](results/02_ablation/figures/fig4_sparsity_snr_and_snapshots.png) · [s2_fig5](results/02_ablation/figures/fig5_environmental_mismatch_and_tilt_selfcal.png)
  - 指标：`results/02_ablation/metrics/{ablation1_architecture_and_robin,ablation2_dualsource_nulling,ablation3_modal_and_grid_sensitivity,ablation4_sparsity_snr_snapshots,ablation5_environmental_mismatch}.csv`、`summary_report.json`、`preliminary_conclusions.md`

---

### 4.5 新增 A6　Geo-Robin 初值敏感性

**结论**　当前观测和训练设置支持声场重构，但不足以从拟合结果独立识别海床厚度和声速。多组不同的地声参数给出相近的声场。这里检验有限训练预算下的实际可辨识性，无法据此断定物理逆问题存在严格的多解。

在 [02 的 A6 单元格](02_ablation_validation.ipynb) 中固定原 A1 的观测、网络随机种子 42、其余五个地声初值和 240 步训练流程。厚度初值取 10、20、30、40、50 m，声速初值取 1550、1650、1750、1850、1949 m/s。最后一档向内缩 1 m/s 以避免逆 sigmoid 无穷大。每场景另复跑原始 25 m 和 1880 m/s 起点。以下统计仅含各 25 个网格起点。标准差描述初始化敏感性，不能当作独立数据重复的不确定度。

| 场景 | 全场相干度均值 ± SD | 相干度范围 | 初值与终值 r（厚度 / 声速） | 厚度 MAE 前 → 后 (m) | 声速偏离层均值的 MAE 前 → 后 (m/s) |
|---|---|---|---|---|---|
| B1b | 0.9655 ± 0.0036 | 0.9566–0.9704 | 0.995 / 0.996 | 13.30 → 13.05 | 180.2 → 166.7 |
| B2 | 0.8109 ± 0.0039 | 0.8041–0.8169 | 0.990 / 0.993 | 13.30 → 13.50 | 180.2 → 168.8 |

厚度参考为 23.5 m。第一层为线性梯度，1582.692 m/s 是层平均声速，仅用于诊断。排除最靠近上界的 1949 m/s 初值后，每场景余下 20 组。厚度与声速的初终值 Pearson 相关系数分别为 B1b 0.997 / 0.997、B2 0.995 / 0.990。

另以 1500 m/s、1 g/cm³ 的均匀水体为公共参考，在六个频点、5°–40° 掠射角（步长 1°）计算平面波反射损失。将两段真值梯度按中点分层后递推导纳，与拟合的等效海床逐点比较。网格起点的平均反射损失 RMSE（拟合前 → 后）为 B1b 4.346 → 4.215 dB（19/25 改善）、B2 4.346 → 4.309 dB（17/25 改善）。该指标不参与训练。波数 MAE 只比较 216.5 m 公共参考水深下各频前至多 15 阶实部，B2 未逐距离求取局地真值。

[逐次拟合与反射损失](results/02_ablation/geo_identifiability/diagnostics.csv) · [统计表](results/02_ablation/geo_identifiability/summary.csv) · [去除上界起点](results/02_ablation/geo_identifiability/interior_starts.csv) · [初值热图](results/02_ablation/geo_identifiability/initialization.png)

## 五、第三阶段海试验证（SWellEx‑96 S5 与 S59）

以下 §5.1–5.3 采用原始预算（12 代，种群倍数 3）及种子 2026，§5.4 的固定 MFI 参考也使用此预算。§5.5 单独检验提高已知距离校准预算后的结果。原有未知距离追踪数据不变。

Stage 3 从两次事件的原始 VLA 波形运行。21 路信号先分成 14 路校准阵元和 7 路留出阵元，各组独立完成选频、信噪比估计与 CSDM 去噪。用相同校准窗对比 MM‑CSDM‑PINN、五组文献 PINN 配置、名义半空间 KRAKEN、单层 KRAKEN MFI 和两层 KRAKEN MFI。名义 KRAKEN 是免拟合参考。两组 MFI 使用相同的 CSDM 与相对声级项拟合底质、一个共享源深和一个表观阵倾，采用精确 KRAKEN 求模态，按事件水深锚点合成拷贝。各次 MFI 的搜索评估次数与停止状态见运行诊断。12 次拟合中有 10 次耗尽预设预算、未达到收敛容差。

文献 PINN 是本仓库的重实现和实测适配。OceanPINN 与 PreT‑OceanPINN 的幅度版用 CSDM 对角线得到均方根幅度，使用名义 VLA。三组 CSDM 适配版共享 CSDM 数据项和表观阵倾自由度。PreT 仅在名义 KRAKEN 合成场上预训练。本文使用联合多模表示与可微 Robin 约束。这些差异构成完整配置对比。 [OceanPINN](https://doi.org/10.1121/10.0025235) · [PreT‑OceanPINN](https://doi.org/10.1121/10.0039871) · [Adaptive PINN](https://pubmed.ncbi.nlm.nih.gov/40454769/)

### 5.1 给定距离的宽带阵列响应

S5 深源 J‑15 与浅源 J‑13 分别采用 13 和 9 个频点，从 23–56 分钟的连续波窗口中取 14 个校准窗。测试使用 22 分钟前与 57 分钟起的两段留出航段，深源 33 窗，浅源 39 窗。给定拖船参考距离，报告所有方法在相同观测上的 CSDM 相干度。联合留出用留出阵元和留出航段。单独阵元留出使用校准时间窗。远距列按距离大于 5.3 km 取联合留出子集。

| 声源 | 方法 | 联合留出 | 时间留出 | 阵元留出 | 早段联合 | 晚段联合 | >5.3 km 联合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S5 深源 J-15 | MM-CSDM-PINN | 0.3201 | 0.2870 | 0.4793 | 0.2505 | 0.3941 | 0.2505 |
| S5 深源 J-15 | OceanPINN (magnitude) | 0.1771 | 0.1512 | 0.1928 | 0.1569 | 0.1984 | 0.1569 |
| S5 深源 J-15 | PreT-OceanPINN (magnitude) | 0.2036 | 0.1775 | 0.2504 | 0.2100 | 0.1969 | 0.2100 |
| S5 深源 J-15 | OceanPINN + CSDM | 0.2748 | 0.2392 | 0.5413 | 0.2218 | 0.3311 | 0.2218 |
| S5 深源 J-15 | PreT-OceanPINN + CSDM | 0.2486 | 0.2066 | 0.6571 | 0.1822 | 0.3190 | 0.1822 |
| S5 深源 J-15 | Adaptive PINN + CSDM | 0.2785 | 0.2422 | 0.5235 | 0.2316 | 0.3283 | 0.2316 |
| S5 深源 J-15 | KRAKEN nominal + Bartlett | 0.2437 | 0.1901 | 0.2875 | 0.1749 | 0.3169 | 0.1749 |
| S5 深源 J-15 | KRAKEN MFI (halfspace) | 0.3142 | 0.2807 | 0.4408 | 0.2267 | 0.4071 | 0.2267 |
| S5 深源 J-15 | KRAKEN MFI (two-layer) | 0.3088 | 0.2797 | 0.4643 | 0.2257 | 0.3970 | 0.2257 |
| S5 浅源 J-13 | MM-CSDM-PINN | 0.2760 | 0.2269 | 0.4386 | 0.2491 | 0.3109 | 0.2491 |
| S5 浅源 J-13 | OceanPINN (magnitude) | 0.0956 | 0.0393 | 0.0913 | 0.1044 | 0.0843 | 0.1044 |
| S5 浅源 J-13 | PreT-OceanPINN (magnitude) | 0.0972 | 0.0449 | 0.0957 | 0.1052 | 0.0869 | 0.1052 |
| S5 浅源 J-13 | OceanPINN + CSDM | 0.2093 | 0.1688 | 0.3678 | 0.1394 | 0.2998 | 0.1394 |
| S5 浅源 J-13 | PreT-OceanPINN + CSDM | 0.2128 | 0.1865 | 0.3513 | 0.1474 | 0.2975 | 0.1474 |
| S5 浅源 J-13 | Adaptive PINN + CSDM | 0.2192 | 0.1688 | 0.3491 | 0.1608 | 0.2949 | 0.1608 |
| S5 浅源 J-13 | KRAKEN nominal + Bartlett | 0.2242 | 0.1653 | 0.2526 | 0.1978 | 0.2584 | 0.1978 |
| S5 浅源 J-13 | KRAKEN MFI (halfspace) | 0.2567 | 0.1952 | 0.4555 | 0.2243 | 0.2987 | 0.2243 |
| S5 浅源 J-13 | KRAKEN MFI (two-layer) | 0.2716 | 0.2080 | 0.4670 | 0.2292 | 0.3264 | 0.2292 |

经典对照的联合留出效应量按五分钟块在早段与晚段分别做配对重采样。全部物理与文献对照的配对区间随结果提供。区间反映事件内窗口差异，训练使用一组固定随机种子。

| 声源 | 物理基线 | MM 减基线 | 95% 配对分块区间 |
| --- | ---: | ---: | ---: |
| S5 深源 J-15 | KRAKEN nominal + Bartlett | +0.0764 | [+0.0627, +0.0929] |
| S5 深源 J-15 | KRAKEN MFI (halfspace) | +0.0060 | [-0.0246, +0.0386] |
| S5 深源 J-15 | KRAKEN MFI (two-layer) | +0.0114 | [-0.0111, +0.0347] |
| S5 浅源 J-13 | KRAKEN nominal + Bartlett | +0.0518 | [+0.0226, +0.0760] |
| S5 浅源 J-13 | KRAKEN MFI (halfspace) | +0.0193 | [+0.0034, +0.0303] |
| S5 浅源 J-13 | KRAKEN MFI (two-layer) | +0.0045 | [-0.0138, +0.0192] |

- S5 深源 J-15。本文为 **0.3201**，最高对照为 **KRAKEN MFI (halfspace)（0.3142）**，差值 **+0.0060**，95% 分块区间 **[-0.0246, +0.0386]**。
- S5 浅源 J-13。本文为 **0.2760**，最高对照为 **KRAKEN MFI (two-layer)（0.2716）**，差值 **+0.0045**，95% 分块区间 **[-0.0138, +0.0192]**。

### 5.2 未知距离的被动测距与离线追踪

**拖船距离校准，声学测试。** 冻结上节的 S5 拟合。每个留出窗在固定 50 m 距离网格上，以留出阵元的声学 CSDM 形成匹配场距离谱。测试时不输入拖船距离坐标。

**纯声学校准与测试。** 所有单源拟合方法使用名义 KRAKEN/Bartlett 在校准阵元和校准窗得到的声学距离初值。冻结模型后对留出窗做同样的距离搜索。S5 用上节的 CW 划分。S59 的高源级 Set 1 与低源级 Set 2 使用前 14 个窗口校准，在 15 分钟起的 49 个原始录音窗测试，保留低信噪比窗。S59 额外比较以校准窗独立拟合的 MM‑CSDM 秩二与自适应水面零陷组合。MVDR 和 DMR 共享名义传播拷贝。频组与大致声源类别已知，主任务是估计距离。

逐窗原始定位取距离谱峰值。所有方法的跟踪共用同一离线 Viterbi 算法，各留出航段独立回溯。GPS 仅用于纯声学协议的事后评分。评分参考是同期拖船 GPS 距离，没有以测试段拟合声源拖曳偏移。这里的留出指本轮参数拟合，两个事件也用于此前的模型开发。以下各格为 **逐窗峰值 RMSE / 离线跟踪 RMSE**，单位 m。

#### S5 给定距离校准后的盲测距

| 方法 | S5 深源 J-15 | S5 浅源 J-13 |
| --- | ---: | ---: |
| MM-CSDM-PINN | 392.2 / 321.6 | 1045.1 / 316.4 |
| OceanPINN (magnitude) | 3610.0 / 4220.7 | 3982.4 / 3982.4 |
| PreT-OceanPINN (magnitude) | 3526.5 / 546.8 | 3494.8 / 4146.5 |
| OceanPINN + CSDM | 4242.4 / 4119.9 | 3247.6 / 3549.9 |
| PreT-OceanPINN + CSDM | 3909.3 / 4164.1 | 2851.7 / 1686.5 |
| Adaptive PINN + CSDM | 3850.2 / 4157.3 | 3213.0 / 1988.8 |
| KRAKEN nominal + Bartlett | 2614.1 / 484.1 | 2014.7 / 444.0 |
| KRAKEN MFI (halfspace) | 987.3 / 276.8 | 1287.5 / 330.1 |
| KRAKEN MFI (two-layer) | 364.4 / 298.0 | 1508.5 / 341.0 |
| KRAKEN nominal + MVDR | 1509.3 / 528.6 | 2275.9 / 687.9 |
| KRAKEN nominal + DMR | 4460.3 / 1921.8 | 3720.1 / 4622.3 |
| MM-CSDM rank-2 + surface null | — | — |

#### S5 与 S59 纯声学测距

| 方法 | S5 深源 J-15 | S5 浅源 J-13 | S59 Set 1（高源级） | S59 Set 2（低源级） |
| --- | ---: | ---: | ---: | ---: |
| MM-CSDM-PINN | 1692.1 / 429.9 | 1618.9 / 459.4 | 1244.7 / 256.3 | 1693.0 / 513.1 |
| OceanPINN (magnitude) | 3080.1 / 1066.5 | 3981.9 / 3950.6 | 2141.1 / 359.3 | 2405.8 / 2380.4 |
| PreT-OceanPINN (magnitude) | 3587.2 / 3646.3 | 4565.6 / 5742.2 | 2540.2 / 522.4 | 2580.6 / 2299.8 |
| OceanPINN + CSDM | 4055.6 / 3968.8 | 3246.4 / 3443.3 | 773.9 / 689.9 | 2555.5 / 1437.0 |
| PreT-OceanPINN + CSDM | 3709.5 / 4053.2 | 2963.9 / 3480.5 | 2011.9 / 789.4 | 2491.7 / 955.0 |
| Adaptive PINN + CSDM | 3749.1 / 3980.6 | 2960.8 / 1966.4 | 924.1 / 775.4 | 2834.1 / 1544.4 |
| KRAKEN nominal + Bartlett | 2614.1 / 484.1 | 2014.7 / 444.0 | 1197.2 / 233.6 | 2025.1 / 699.6 |
| KRAKEN MFI (halfspace) | 1838.4 / 529.9 | 1177.0 / 406.2 | 456.2 / 315.7 | 1332.8 / 522.8 |
| KRAKEN MFI (two-layer) | 2243.2 / 572.5 | 2027.8 / 381.1 | 487.5 / 347.4 | 2325.8 / 978.4 |
| KRAKEN nominal + MVDR | 1509.3 / 528.6 | 2275.9 / 687.9 | 1170.5 / 247.9 | 2580.4 / 3308.4 |
| KRAKEN nominal + DMR | 4460.3 / 1921.8 | 3720.1 / 4622.3 | 2042.4 / 1307.5 | 2417.1 / 1110.8 |
| MM-CSDM rank-2 + surface null | — | — | 286.5 / 286.5 | 1965.6 / 649.5 |

#### S59 水面船经过区间（15–42 分钟）

| 方法 | S59 Set 1（高源级） | S59 Set 2（低源级） |
| --- | ---: | ---: |
| MM-CSDM-PINN | 1620.8 / 149.8 | 1954.6 / 527.1 |
| OceanPINN (magnitude) | 2582.6 / 202.4 | 2702.2 / 3027.8 |
| PreT-OceanPINN (magnitude) | 3393.0 / 616.1 | 2943.2 / 3057.3 |
| OceanPINN + CSDM | 966.9 / 896.6 | 3028.6 / 1615.7 |
| PreT-OceanPINN + CSDM | 2603.4 / 1004.8 | 2946.4 / 1010.6 |
| Adaptive PINN + CSDM | 952.0 / 1009.3 | 3273.2 / 1104.6 |
| KRAKEN nominal + Bartlett | 1585.3 / 180.4 | 2447.8 / 767.9 |
| KRAKEN MFI (halfspace) | 181.1 / 181.1 | 1284.6 / 195.8 |
| KRAKEN MFI (two-layer) | 228.5 / 228.5 | 2962.7 / 1013.9 |
| KRAKEN nominal + MVDR | 1249.5 / 198.8 | 3176.6 / 4144.4 |
| KRAKEN nominal + DMR | 2522.9 / 1741.3 | 2826.5 / 1011.2 |
| MM-CSDM rank-2 + surface null | 148.6 / 148.6 | 2341.0 / 832.9 |

- S5 深源 J-15（拖船距离校准）。本文离线 RMSE 为 **321.6 m**，最低值为 **KRAKEN MFI (halfspace)（276.8 m）**。
- S5 浅源 J-13（拖船距离校准）。本文离线 RMSE 为 **316.4 m**，最低值为 **MM-CSDM-PINN（316.4 m）**。
- S5 深源 J-15（纯声学校准）。本文离线 RMSE 为 **429.9 m**，最低值为 **MM-CSDM-PINN（429.9 m）**。
- S5 浅源 J-13（纯声学校准）。本文离线 RMSE 为 **459.4 m**，最低值为 **KRAKEN MFI (two-layer)（381.1 m）**。
- S59 Set 1（高源级）（纯声学校准）。本文离线 RMSE 为 **256.3 m**，最低值为 **KRAKEN nominal + Bartlett（233.6 m）**。
- S59 Set 2（低源级）（纯声学校准）。本文离线 RMSE 为 **513.1 m**，最低值为 **MM-CSDM-PINN（513.1 m）**。

S59 高源级的秩二拟合与水面零陷组合达到 **286.5 m** 逐窗 RMSE，本文单源配置为 **1244.7 m**。在低源级，该组合的离线 RMSE 为 **649.5 m**，本文单源配置为 **513.1 m**。两套配置同时改变拟合与声学评分，分别列出逐窗和离线结果。

### 5.3 复现与交付

在仓库根目录顺序运行 Stage 3 notebook。输入为 S5/S59 原始 VLA 波形、CTD、阵元深度、S5 距离参考和 S59 `gps/Sproul/PCode/5-13-96z.log`。用 `KRAKEN_EXE` 指定官方求解器可执行文件，本次使用 2025.9.6 Linux 构建。所有模型、任务和子集的数值随结果提供，逐窗距离和校准距离单独导出。

[执行后的 Notebook](03_seatrial_swellex96.ipynb) · [结果 ZIP](03_seatrial_swellex96_results.zip) · [场预测指标](results/03_seatrial/metrics/s5_field_prediction.csv) · [配对区间](results/03_seatrial/metrics/s5_field_paired_deltas.csv) · [定位指标](results/03_seatrial/metrics/passive_range_metrics.csv) · [逐窗航迹](results/03_seatrial/metrics/passive_range_tracks.csv) · [校准诊断](results/03_seatrial/metrics/calibration_diagnostics.csv)

### 5.4 神经配置的训练种子复测

从同一组切分出发，新增训练种子 **17、42、2027**。每个种子重训本文单源和五组文献神经配置，并重训 S59 两种实录下的秩二零陷配置，共 **114 次神经拟合**。使用同样的波形、校准窗、阵元、声学距离初值、预训练数据和定位网格。PreT 预训练和实测微调均重新执行。将模型更新的随机性与同一事件内的采样差异分开报告。

均值和样本标准差使用新增三次运行，原始种子 2026 保留在原表和各项汇总 CSV 的参考列。标 † 的经典对照是固定参考值。以下配对次数描述这三次训练的方向。重复使用相同海试录音，区间和种子波动的推断范围仍限于这批数据。

#### 给定距离的联合留出 CSDM 相干度

| 方法 | S5 深源联合留出 | S5 浅源联合留出 |
| --- | ---: | ---: |
| MM-CSDM-PINN | 0.3210 ± 0.0030 | 0.2741 ± 0.0014 |
| OceanPINN (magnitude) | 0.1697 ± 0.0144 | 0.0967 ± 0.0023 |
| PreT-OceanPINN (magnitude) | 0.2150 ± 0.0037 | 0.0992 ± 0.0033 |
| OceanPINN + CSDM | 0.2708 ± 0.0067 | 0.2254 ± 0.0069 |
| PreT-OceanPINN + CSDM | 0.2470 ± 0.0054 | 0.2263 ± 0.0119 |
| Adaptive PINN + CSDM | 0.2816 ± 0.0053 | 0.2144 ± 0.0152 |
| KRAKEN nominal + Bartlett | 0.2437† | 0.2242† |
| KRAKEN MFI (halfspace) | 0.3142† | 0.2567† |
| KRAKEN MFI (two-layer) | 0.3088† | 0.2716† |

#### 未知距离的离线追踪 RMSE（m）

| 方法 | S5 深源 GPS 校准 | S5 浅源 GPS 校准 | S5 深源纯声学 | S5 浅源纯声学 | S59 高源级纯声学 | S59 低源级纯声学 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MM-CSDM-PINN | 324.2 ± 4.4 | 315.7 ± 2.2 | 418.5 ± 2.9 | 461.4 ± 1.4 | 269.1 ± 9.7 | 523.6 ± 170.6 |
| OceanPINN (magnitude) | 4172.5 ± 347.2 | 5010.5 ± 648.5 | 4070.1 ± 495.3 | 4060.0 ± 179.2 | 1179.3 ± 1328.2 | 2250.0 ± 352.0 |
| PreT-OceanPINN (magnitude) | 2553.3 ± 1445.0 | 4372.6 ± 203.1 | 3667.0 ± 585.2 | 3932.3 ± 328.5 | 1210.4 ± 1005.1 | 2381.3 ± 62.9 |
| OceanPINN + CSDM | 4126.3 ± 4.8 | 1974.6 ± 8.8 | 3986.9 ± 12.0 | 2223.3 ± 83.1 | 791.0 ± 36.5 | 1598.3 ± 111.0 |
| PreT-OceanPINN + CSDM | 4101.2 ± 20.1 | 3465.5 ± 185.5 | 3974.8 ± 28.9 | 2821.9 ± 688.8 | 810.1 ± 24.8 | 1806.6 ± 835.9 |
| Adaptive PINN + CSDM | 4132.1 ± 8.4 | 2021.8 ± 193.9 | 3992.8 ± 10.0 | 2255.7 ± 279.4 | 774.3 ± 12.0 | 2232.6 ± 895.1 |
| KRAKEN nominal + Bartlett | 484.1† | 444.0† | 484.1† | 444.0† | 233.6† | 699.6† |
| KRAKEN MFI (halfspace) | 276.8† | 330.1† | 529.9† | 406.2† | 315.7† | 522.8† |
| KRAKEN MFI (two-layer) | 298.0† | 341.0† | 572.5† | 381.1† | 347.4† | 978.4† |
| KRAKEN nominal + MVDR | 528.6† | 687.9† | 528.6† | 687.9† | 247.9† | 3308.4† |
| KRAKEN nominal + DMR | 1921.8† | 4622.3† | 1921.8† | 4622.3† | 1307.5† | 1110.8† |
| MM-CSDM rank-2 + surface null | — | — | — | — | 290.4 ± 0.7 | 592.8 ± 125.1 |

- **S5 深源联合留出**。本文为 **0.3210 ± 0.0030**，对最高文献 PINN 均值 Adaptive PINN + CSDM 的配对差为 **+0.0395 ± 0.0024**（3/3 种子占优）。对最高经典固定参考 KRAKEN MFI (halfspace) 的差为 **+0.0069 ± 0.0030**（3/3 占优）。
- **S5 浅源联合留出**。本文为 **0.2741 ± 0.0014**，对最高文献 PINN 均值 PreT-OceanPINN + CSDM 的配对差为 **+0.0477 ± 0.0107**（3/3 种子占优）。对最高经典固定参考 KRAKEN MFI (two-layer) 的差为 **+0.0025 ± 0.0014**（3/3 占优）。
- **S5 深源纯声学离线追踪**。本文 **418.5 ± 2.9 m**，最低 RMSE 对照为 KRAKEN nominal + Bartlett，**484.1† m**。同种子或固定参考对比中，本文在 **3/3** 个种子下误差更低。
- **S5 浅源纯声学离线追踪**。本文 **461.4 ± 1.4 m**，最低 RMSE 对照为 KRAKEN MFI (two-layer)，**381.1† m**。同种子或固定参考对比中，本文在 **0/3** 个种子下误差更低。
- **S59 高源级纯声学离线追踪**。本文 **269.1 ± 9.7 m**，最低 RMSE 对照为 KRAKEN nominal + Bartlett，**233.6† m**。同种子或固定参考对比中，本文在 **0/3** 个种子下误差更低。
- **S59 低源级纯声学离线追踪**。本文 **523.6 ± 170.6 m**，最低 RMSE 对照为 KRAKEN MFI (halfspace)，**522.8† m**。同种子或固定参考对比中，本文在 **2/3** 个种子下误差更低。

S59 高源级的秩二零陷配置取得 **290.4 ± 0.7 m** 的逐窗 RMSE，本文单源配置为 **1081.9 ± 260.6 m**。低源级单源配置的离线 RMSE 随种子在 **370.6–707.5 m** 之间波动。给定距离相干度与轨迹峰值选择对训练随机性的敏感程度不同。

§5.1 的区间和 §5.4 的种子排序仅针对原预算下的固定 MFI。训练种子反映网络初始化等随机性，不能代替独立海试。

逐窗峰值 RMSE、中位绝对误差、400 m 锁定率、S59 船只经过子集、场预测的其他留出方式，以及逐种子配对差值均随结果提供。

[三种子复现 Notebook](03b_seatrial_seed_robustness.ipynb) · [场预测均值与标准差](results/03_seatrial/seed_robustness/s5_field_mean_sd.csv) · [定位均值与标准差](results/03_seatrial/seed_robustness/passive_range_mean_sd.csv) · [场预测逐种子](results/03_seatrial/seed_robustness/s5_field_by_seed.csv) · [定位逐种子](results/03_seatrial/seed_robustness/passive_range_by_seed.csv) · [场预测配对差](results/03_seatrial/seed_robustness/s5_field_paired_seed_gains.csv) · [定位配对差](results/03_seatrial/seed_robustness/passive_range_paired_seed_gains.csv) · [运行清单](results/03_seatrial/seed_robustness/seed_summary.json)

### 5.5 新增 S5 已知距离校准的 MFI 搜索预算分析

[03 末尾 D 节](03_seatrial_swellex96.ipynb) 沿用 §5.1 的 14 窗、14 阵元校准及 7 阵元联合留出。深源 33 窗、浅源 39 窗。对每个声源及海底模型进行三次独立差分进化搜索，固定种子 2026，种群倍数与最大代数同时改变。各档从头开始，优化轨迹不嵌套。参数完全依据校准目标选取，停止条件为 SciPy 的相对容差 0.01、绝对容差 0，关闭 polish。满足容差并不保证全局最优。耗时含进程池启动，排除波形预处理和最终评分，不与异机神经网络训练时间直接比较。

| 声源 | MFI | 最大代数 / 种群倍数 | 评估数 | 达到容差 | 搜索 (s) | 校准目标 ↓ | 联合 ↑ | 早段 | 晚段 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| J-15 | 单层 | 12 / 3 | 195 | 否 | 11.8 | 0.54554 | 0.3142 | 0.2267 | 0.4071 |
| J-15 | 单层 | 30 / 5 | 725 | 是 | 41.6 | 0.50909 | 0.3380 | 0.2233 | 0.4598 |
| J-15 | 单层 | 60 / 8 | 960 | 是 | 55.6 | 0.50819 | 0.3368 | 0.2222 | 0.4585 |
| J-15 | 两层 | 12 / 3 | 351 | 否 | 25.4 | 0.52104 | 0.3088 | 0.2257 | 0.3970 |
| J-15 | 两层 | 30 / 5 | 675 | 是 | 57.6 | 0.50573 | 0.3367 | 0.2226 | 0.4580 |
| J-15 | 两层 | 60 / 8 | 1584 | 是 | 109.6 | 0.50383 | 0.3457 | 0.2235 | 0.4755 |
| J-13 | 单层 | 12 / 3 | 195 | 否 | 10.2 | 0.54692 | 0.2567 | 0.2243 | 0.2987 |
| J-13 | 单层 | 30 / 5 | 375 | 是 | 20.1 | 0.55051 | 0.2719 | 0.2428 | 0.3095 |
| J-13 | 单层 | 60 / 8 | 760 | 是 | 36.5 | 0.54598 | 0.2681 | 0.2271 | 0.3211 |
| J-13 | 两层 | 12 / 3 | 351 | 否 | 21.7 | 0.54469 | 0.2716 | 0.2292 | 0.3264 |
| J-13 | 两层 | 30 / 5 | 855 | 是 | 52.2 | 0.54556 | 0.2690 | 0.2168 | 0.3366 |
| J-13 | 两层 | 60 / 8 | 1296 | 是 | 76.3 | 0.54441 | 0.2709 | 0.2159 | 0.3421 |

原预算四次复跑与 §5.1 未舍入相干度的最大绝对差为 1.86e-06。共执行 8322 次宽带目标评估。高预算为预定主比较，未依据测试分数择优。

| 声源 | 高预算 MFI | MM 三种子均值 | MFI | MM − MFI | 95% 分块区间 |
|---|---|---:|---:|---:|---|
| J-13 | 两层 | 0.2741 | 0.2709 | +0.0032 | [-0.0209, +0.0229] |
| J-13 | 单层 | 0.2741 | 0.2681 | +0.0060 | [-0.0135, +0.0202] |
| J-15 | 两层 | 0.3210 | 0.3457 | -0.0246 | [-0.0460, -0.0013] |
| J-15 | 单层 | 0.3210 | 0.3368 | -0.0157 | [-0.0375, +0.0081] |

逐窗逐频先平均三个新增神经种子（17、42、2027）的分数，再求各窗频率平均差。在早、晚航段内分别按 5 分钟块有放回重采样 20,000 次。区间仅描述本次 S5 的窗口变化，未包含 MFI 搜索换种子的不确定性。

**结果解读**　中、高预算各 4 次均达到停止容差。深源的排序随预算改变。高预算两层 MFI 为 0.3457，超过 MM 的 0.3210，差值的单项区间未跨零，未做多重比较校正。深源早段 MM 与高预算两层 MFI 分别为 0.2507 和 0.2235，晚段分别为 0.3958 和 0.4755。超过 5.3 km 的留出窗与早段重合，距离效应和航段差异无法分开。浅源 MM 略高于两组高预算 MFI，两个区间均跨零。更高的计算预算也未让每组校准目标都单调下降。

论文宜报告 MM 在联合留出上优于所测单参考波数 PINN 配置，同时承认深源上充分搜索的两层 MFI 更好。深源高预算两层 MFI 拟合厚度为 79.49 m，接近 80 m 的上界。预测得分和地声参数可信度需要分别评价。本轮未重做未知距离校准、追踪或 S59，不能将新排序外推至这些任务。

[全部参数和耗时](results/03_seatrial/mfi_budget/fits.csv) · [逐代记录](results/03_seatrial/mfi_budget/convergence.csv) · [收敛曲线](results/03_seatrial/mfi_budget/convergence.png) · [逐窗逐频](results/03_seatrial/mfi_budget/window_tones.csv) · [配对区间](results/03_seatrial/mfi_budget/paired.csv)

### 复现说明

两份 Notebook 末尾各增加一段说明及三个代码单元格。从仓库根目录启动新内核可仅运行新增部分，最后一个单元格可直接分析已归档结果。原有单元格保持不变。使用 [OALIB Acoustics Toolbox](https://github.com/oalib-acoustics/Acoustics-Toolbox/tree/8b4682bd719d5d17f5a1c798039d6be8235e3859) 的 KRAKEN 和 FIELD，GNU Fortran 14.2，PyTorch 2.15.0 CPU、PyRAM 1.3.0、SciPy 1.17.0。A6 使用 3 个进程，MFI 使用 7 个进程，内部数值线程为 1。S5 原始波形 SHA-256 为 `ce7bfc44731e6a1a0a9f635f177d6763c5227f53160dd9d72cc915cef2c36525`。
