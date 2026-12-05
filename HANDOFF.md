# Research Handoff — 方向一：多模解调宽带与相位无关水声物理信息神经网络（MM-CSDM-PINN）

> **阶段状态**：第一、二阶段已完成独立求解器仿真与消融。第三阶段已从 SWellEx‑96 原始波形整本重跑，S5 VLA 用严格留出验证和两组物理对照更新。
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

- **声源深与地声盲反演**：B1a 与 B1b 分别盲反演声源深 **`53.53 m`** 与 **`53.52 m`**（真值 `54.0 m`）；7 参数 Geo-Robin 反演出第一沉积层厚度 **`d1 = 21.74 m`**（B1a）与 **`22.71 m`**（B1b），准确逼近 SWellEx-96 真实上层沉积厚度 **`23.5 m`**。而经典 `Broadband MFI` 受限于 1 层等效半空间假设（反演 $c_b \approx 1621\text{–}1624\text{ m/s}$），在宽带全水层重建上限停留在 `0.85–0.86`。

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
> - `MM-CSDM-PINN (Geo-Robin)` 彻底碾压所有单 $k_0$ PINN 基线（`0.354–0.390`）、`Nominal Adiabatic`（`0.3621`）与 `Nominal RAM`（`0.5305`），盲反演声源深 **`53.40 m`** 与沉积层厚 **`d1 = 23.44 m`**（真值 `23.5 m`），且在 **`49–94 Hz` 反超经典全物理 `Broadband MFI + RAM`（`0.9023 / 0.9114` vs `0.8503 / 0.9076`）**——说明两层 Geo-Robin 阻抗边界在低频绝热主导区比 1 层等效 MFI-PE 更精准刻画了多层沉积层色散；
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
   - 在极端 **4 快拍短距轨（`[1.0, 1.37] km -> [1.4, 4.0] km` 盲外推）** 上，`7-Param Geo-Robin` 相比无约束 `w/o Robin (w_rob=0)` 提升盲外推相干度（`0.8318` vs `0.8258`）并同时盲反演出第一沉积层厚 **`d1 = 21.87 m`**（真值 `23.5 m`）；而 `Free Unconstrained Robin-Net`（`0.9397`）虽数据拟合度高但完全丧失物理地声参数辨识能力。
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
| **未建模阵倾 (A5)** | VLA 倾角 **+4.0° / +6.0°** | `0.8702 / 132.9 m (80%)` · `0.0225 / 1211.1 m (22.5%)` | **Fixed Vert**: `0.2693 / 821.7 m` · `0.1894 / 914.1 m`<br>**`+ Diff-Tilt SelfCal`**: **`0.9657 / 0.0 m` ($\hat{\theta}=4.01^\circ$)** · **`0.9490 / 0.0 m` ($\hat{\theta}=6.01^\circ$)** | **仅增 1 个可微阵倾标量即在 `0°–6°` 实现 `0.01°–0.02°` 级盲校准，为第三阶段 TLA 倾斜阵就绪** |

### 4.4 全阶段生成产物索引

- **第一阶段（`01_benchmark_validation.ipynb` & [01_benchmark_validation_results.zip](01_benchmark_validation_results.zip)）**：
  - 图件：[s1_fig1](results/01_benchmark/figures/fig1_swellex_env_and_envelope_motivation.png) · [s1_fig2](results/01_benchmark/figures/fig2_benchmark1_broadband_comparison.png) · [s1_fig3](results/01_benchmark/figures/fig3_dispersion_and_wavenumber_recovery.png) · [s1_fig4](results/01_benchmark/figures/fig4_benchmark2_sloping_wedge_robin.png) · [s1_fig5](results/01_benchmark/figures/fig5_benchmark3_dualsource_sir_localization.png)
  - 指标：`results/01_benchmark/metrics/{benchmark1_coherent_metrics,benchmark1_passive_metrics,benchmark2_sloping_metrics,benchmark3_dualsource_sir_metrics,computational_efficiency}.csv` 与 `summary_report.json`
- **第二阶段（[02_ablation_validation.ipynb](02_ablation_validation.ipynb) & [02_ablation_validation_results.zip](02_ablation_validation_results.zip)）**：
  - 图件：[s2_fig1](results/02_ablation/figures/fig1_architecture_and_robin_ablation.png) · [s2_fig2](results/02_ablation/figures/fig2_dualsource_nulling_ablation.png) · [s2_fig3](results/02_ablation/figures/fig3_modal_cutoff_and_grid_sensitivity.png) · [s2_fig4](results/02_ablation/figures/fig4_sparsity_snr_and_snapshots.png) · [s2_fig5](results/02_ablation/figures/fig5_environmental_mismatch_and_tilt_selfcal.png)
  - 指标：`results/02_ablation/metrics/{ablation1_architecture_and_robin,ablation2_dualsource_nulling,ablation3_modal_and_grid_sensitivity,ablation4_sparsity_snr_snapshots,ablation5_environmental_mismatch}.csv`、`summary_report.json`、`preliminary_conclusions.md`

---

## 五、第三阶段海试数据验证（SWellEx-96）

本次按顺序执行 Stage 3 notebook 的全部代码单元，从 S5、S59 原始波形重新生成 CSDM、拟合模型并导出图表。使用公开 SWellEx‑96 数据及 Acoustics Toolbox 的 KRAKEN 2025.9.6 Linux 构建。运行时通过 `KRAKEN_EXE` 指定可执行文件。以下数值来自本次重跑。

### 5.1 S5 VLA 稀疏校准与测距

从 21 路原始快拍拆出 14 路拟合阵元与 7 路留出阵元，每组独立计算 FFT、选频、SNR 和 CSDM 去噪。在 23–56 分钟区间取 14 个 CW 校准窗，22 分钟前及 57 分钟起共有 **33** 个联合测试窗，其中 **17** 个超过 5.3 km。GPS 仅提供当前阵列响应实验的距离坐标。

MM-CSDM SelfCal 联合留出相干度 **0.3201**，相对两层 MFI 的差值为 **+0.0114（95% 分块区间 [-0.0111, +0.0347]）**，相对平滑模态校正为 **-0.0167（95% 分块区间 [-0.0394, +0.0061]）**。本次联合留出的最高值来自 **Smooth Modal Correction + SelfCal**。配对区间按两个测试航段内的 5 分钟块重采样，结论限于该事件。至少一组同物理条件对照未被稳定超越。该结果尚不足以主张神经色散校正带来稳定的实测外推增益。

完整模型相对单参考波数 CSDM 对照的差值为 **+0.0837（95% 分块区间 [+0.0630, +0.1155]）**。该对照同时改变了空间表示和模型结构。

两层 MFI 用 KRAKEN 对同一组 13 个标称频率和三处水深锚点求模态，拟合七个底质参数、源深和阵倾。平滑模态对照用二次 Chebyshev 基替换神经色散项，并关闭逐模波数与衰减残差，保留逐模幅度、两层 Robin、源深、阵倾与原校准目标。单层 MFI 使用 195 次全宽带目标函数评估，耗尽预设预算，尚未达到停止容差。两层 MFI 使用 351 次全宽带目标函数评估，耗尽预设预算，尚未达到停止容差。

#### 稀疏校准与留出相干度

| 方法 | 校准窗 | 时间留出（校准阵元） | 联合留出 >5.3 km | 联合留出 | 49–94 Hz | 112–201 Hz | 235–388 Hz | 可训练参数 | 耗时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal Halfspace (Chart Bathy) | 0.2339 | 0.1901 | 0.1749 | 0.2437 | 0.3275 | 0.2224 | 0.1866 | 0 | 0.00 |
| Broadband Passive MFI (KRAKEN) | 0.4197 | 0.2807 | 0.2267 | 0.3142 | 0.4939 | 0.2637 | 0.1975 | 5 | 38.38 |
| Two-Layer Broadband MFI (KRAKEN) | 0.4472 | 0.2797 | 0.2257 | 0.3088 | 0.4816 | 0.2446 | 0.2162 | 9 | 75.76 |
| Single-k0 CSDM-PINN (SIREN 900) | 0.9963 | 0.2040 | 0.2250 | 0.2364 | 0.2992 | 0.2238 | 0.1894 | 166,426 | 27.85 |
| MM-CSDM-PINN (Fixed Vertical) | 0.5740 | 0.2774 | 0.2398 | 0.3149 | 0.4779 | 0.2715 | 0.2061 | 5,200 | 24.03 |
| MM-CSDM-PINN + Diff-Tilt SelfCal | 0.5898 | 0.2870 | 0.2505 | 0.3201 | 0.4792 | 0.2720 | 0.2212 | 5,201 | 28.08 |
| Smooth Modal Correction + SelfCal | 0.4934 | 0.3065 | 0.2535 | 0.3369 | 0.5141 | 0.2883 | 0.2204 | 1,729 | 27.14 |
| Bachman 3-Layer KRAKEN (Ref) | 0.3780 | 0.2661 | 0.2149 | 0.3035 | 0.4629 | 0.2649 | 0.1926 | 0 | 0.00 |

#### 事件内离线声学跟踪

整段事件内拟合的深源/浅源原始 GPS RMSE 为 **284.1 / 348.5 m**。沿用已有事件内协议。MFI 使用声学初始距离拟合，并复用按 GPS 范围选取的校准窗。Layback RMSE 使用评分时对照 GPS 得到的常量偏移。原始 GPS RMSE 使用定位直接输出。

| 声源 | 方法 | GPS RMSE (m) | Layback RMSE (m) | 中位绝对误差 (m) | 250 m 内 (%) | 400 m 内 (%) | 中位估计深度 (m) | 原位相干度 | 耗时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 深源 J-15 | Classical Bartlett (Flat 216.5m, Nom) | 257.16 | 225.52 | 248.43 | 50.7 | 91.0 | 64.0 | 0.3130 | 0.40 |
| 深源 J-15 | Classical Bartlett (Chart Bathy, Nom) | 814.85 | 814.85 | 142.90 | 70.1 | 74.6 | 60.0 | 0.3333 | 0.50 |
| 深源 J-15 | Classical MVDR (Chart Bathy, Nom) | 2725.42 | 2694.80 | 917.39 | 37.3 | 40.3 | 56.0 | 0.2192 | 0.70 |
| 深源 J-15 | Broadband Passive MFI (KRAKEN) | 222.95 | 222.95 | 87.81 | 71.6 | 92.5 | 60.0 | 0.5263 | 10.53 |
| 深源 J-15 | MM-CSDM-PINN + Diff-Tilt SelfCal | 284.06 | 284.06 | 129.23 | 71.6 | 82.1 | 60.0 | 0.6433 | 46.22 |
| 浅源 J-13 | Classical Bartlett (Flat 216.5m, Nom) | 766.72 | 766.72 | 259.48 | 43.2 | 82.4 | 12.0 | 0.3020 | 0.40 |
| 浅源 J-13 | Classical Bartlett (Chart Bathy, Nom) | 983.02 | 983.02 | 170.63 | 62.2 | 67.6 | 10.0 | 0.3048 | 0.50 |
| 浅源 J-13 | Classical MVDR (Chart Bathy, Nom) | 2117.78 | 2095.22 | 346.95 | 48.6 | 50.0 | 12.0 | 0.2300 | 0.70 |
| 浅源 J-13 | Broadband Passive MFI (KRAKEN) | 1610.38 | 1610.38 | 219.56 | 54.1 | 68.9 | 6.0 | 0.4954 | 10.53 |
| 浅源 J-13 | MM-CSDM-PINN + Diff-Tilt SelfCal | 348.53 | 348.53 | 152.00 | 70.3 | 77.0 | 10.0 | 0.6931 | 42.77 |

### 5.2 S5 TLA 阵倾自校准

- 深源/浅源估计倾角 **44.7 / 46.0°**，调查值 **43.50°**。浅源沿用深源估计初始化。
- 离线 Viterbi 测距 RMSE **295.2 / 454.6 m**，实测三维阵几何与 Bachman 海底模型参考为 **235.6 / 446.2 m**。

固定垂直阵方法的 0° 为其几何假设。Viterbi RMSE 来自离线航迹，锁定率来自原始定位输出。

| 声源 | 方法 | GPS RMSE (m) | Viterbi RMSE (m) | 400 m 内 (%) | 中位估计深度 (m) | 原位相干度 | 倾角 (°) | 倾角误差 (°) | 径向投影 RMSE | 耗时 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 深源 J-15 | Classical Bartlett (Vert Assumed, Nom) | 2597.38 | 2372.50 | 25.4 | 52.0 | 0.1808 | 0.00 | 43.50 | 0.3458 | 0.50 |
| 深源 J-15 | Classical MVDR (Vert Assumed, Nom) | 3191.60 | 3208.52 | 10.4 | 44.0 | 0.1344 | 0.00 | 43.50 | 0.3458 | 0.70 |
| 深源 J-15 | Broadband Passive MFI (Vert Assumed) | 2641.66 | 2362.59 | 26.9 | 40.0 | 0.1821 | 0.00 | 43.50 | 0.3458 | 12.27 |
| 深源 J-15 | MM-CSDM-PINN (Vert Assumed, No TiltCal) | 4213.39 | 4876.98 | 14.9 | 32.0 | 0.2132 | 0.00 | 43.50 | 0.3458 | 33.60 |
| 深源 J-15 | MM-CSDM-PINN + Diff-Tilt SelfCal (Blind) | 985.17 | 295.16 | 77.6 | 60.0 | 0.5010 | 44.65 | 1.15 | 0.0345 | 50.17 |
| 深源 J-15 | Oracle 3D-Surveyed TLA + Bachman KRAKEN | 1344.08 | 235.64 | 86.6 | 60.0 | 0.4948 | 43.50 | 0.00 | 0.0000 | 2.00 |
| 浅源 J-13 | Classical Bartlett (Vert Assumed, Nom) | 3653.15 | 3850.16 | 14.9 | 7.0 | 0.1827 | 0.00 | 43.50 | 0.3434 | 0.50 |
| 浅源 J-13 | Classical MVDR (Vert Assumed, Nom) | 3872.24 | 3956.65 | 17.6 | 4.0 | 0.1365 | 0.00 | 43.50 | 0.3434 | 0.70 |
| 浅源 J-13 | Broadband Passive MFI (Vert Assumed) | 3570.13 | 3849.89 | 17.6 | 7.0 | 0.1829 | 0.00 | 43.50 | 0.3434 | 12.27 |
| 浅源 J-13 | MM-CSDM-PINN (Vert Assumed, No TiltCal) | 4139.57 | 3850.60 | 12.2 | 7.0 | 0.1851 | 0.00 | 43.50 | 0.3434 | 29.92 |
| 浅源 J-13 | MM-CSDM-PINN + Diff-Tilt SelfCal (Blind) | 1077.70 | 454.64 | 48.6 | 10.0 | 0.5776 | 45.96 | 2.46 | 0.0346 | 42.54 |
| 浅源 J-13 | Oracle 3D-Surveyed TLA + Bachman KRAKEN | 2171.14 | 446.24 | 63.5 | 10.0 | 0.4504 | 43.50 | 0.00 | 0.0000 | 2.00 |

### 5.3 S59 船干扰与变水深航迹

- **原始 Set 1**。双源 GPS RMSE **404.2 m**，Bartlett **370.7 m**，双源零陷门触发 **0** 次。
- **原始 Set 2**。双源处理将中位绝对误差从 **1637.2 m** 降到 **527.0 m**，400 m 内锁定率从 **29.6%** 升至 **48.1%**，RMSE 从 **1629.2 m** 增至 **2250.3 m**。
- **实测协方差受控混合**。−5 dB 与拟合共用录音窗，双源/单源 RMSE 为 **370.3 / 1430.8 m**。−10 dB 双源 RMSE 为 **1888.8 m**。

零陷触发次数按整个处理序列统计。Set 2 的测距指标只统计 CPA 评估时段。

| 工况 | 方法 | GPS RMSE (m) | Layback RMSE (m) | 中位绝对误差 (m) | 400 m 内 (%) | 中位估计深度 (m) | 原位相干度 | 零陷触发次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 Set 1 | Classical Bartlett (Chart, Nom) | 370.74 | 314.07 | 224.28 | 68.8 | 72.0 | 0.3819 | 0 |
| 原始 Set 1 | Classical MVDR (Chart, Nom) | 1399.95 | 1380.77 | 305.10 | 57.8 | 64.0 | 0.2668 | 0 |
| 原始 Set 1 | Classical DMR-MFP (Chart, Nom) | 861.48 | 837.51 | 323.20 | 62.5 | 68.0 | 0.1562 | 0 |
| 原始 Set 1 | Single-Source MM-CSDM-PINN | 404.22 | 339.86 | 213.35 | 68.8 | 72.0 | 0.6694 | 0 |
| 原始 Set 1 | Dual-Source MM-CSDM-PINN (Ours) | 404.22 | 339.86 | 213.35 | 68.8 | 72.0 | 0.6694 | 0 |
| 原始 Set 2（CPA） | Classical Bartlett (Chart, Nom) | 1632.02 | 1632.02 | 1523.93 | 22.2 | 24.0 | 0.2725 | 0 |
| 原始 Set 2（CPA） | Classical MVDR (Chart, Nom) | 3010.93 | 3010.93 | 2581.92 | 11.1 | 28.0 | 0.2060 | 0 |
| 原始 Set 2（CPA） | Classical DMR-MFP (Chart, Nom) | 3143.54 | 3143.54 | 2649.79 | 14.8 | 56.0 | 0.1832 | 0 |
| 原始 Set 2（CPA） | Single-Source MM-CSDM-PINN | 1629.24 | 1629.24 | 1637.22 | 29.6 | 16.0 | 0.3852 | 0 |
| 原始 Set 2（CPA） | Dual-Source MM-CSDM-PINN (Ours) | 2250.32 | 2250.32 | 527.01 | 48.1 | 44.0 | 0.2860 | 42 |
| 受控混合 0 dB | Classical Bartlett (Chart, Nom) | 368.63 | 314.13 | 214.61 | 68.8 | 72.0 | 0.3991 | 0 |
| 受控混合 0 dB | Classical MVDR (Chart, Nom) | 2328.87 | 2328.87 | 2192.21 | 26.6 | 56.0 | 0.2375 | 0 |
| 受控混合 0 dB | Classical DMR-MFP (Chart, Nom) | 2292.71 | 2292.71 | 1322.88 | 23.4 | 60.0 | 0.2290 | 0 |
| 受控混合 0 dB | Single-Source MM-CSDM-PINN | 408.79 | 345.39 | 205.07 | 67.2 | 72.0 | 0.5745 | 0 |
| 受控混合 0 dB | Dual-Source MM-CSDM-PINN (Ours) | 403.17 | 339.63 | 204.93 | 67.2 | 72.0 | 0.6072 | 0 |
| 受控混合 −5 dB | Classical Bartlett (Chart, Nom) | 1191.61 | 1184.23 | 272.96 | 56.2 | 60.0 | 0.3178 | 0 |
| 受控混合 −5 dB | Classical MVDR (Chart, Nom) | 2325.71 | 2325.71 | 1675.50 | 25.0 | 56.0 | 0.2336 | 0 |
| 受控混合 −5 dB | Classical DMR-MFP (Chart, Nom) | 979.85 | 953.39 | 208.40 | 67.2 | 68.0 | 0.2828 | 0 |
| 受控混合 −5 dB | Single-Source MM-CSDM-PINN | 1430.83 | 1413.47 | 460.37 | 48.4 | 56.0 | 0.4622 | 0 |
| 受控混合 −5 dB | Dual-Source MM-CSDM-PINN (Ours) | 370.27 | 308.60 | 201.55 | 71.9 | 72.0 | 0.4263 | 47 |
| 受控混合 −10 dB | Classical Bartlett (Chart, Nom) | 1892.72 | 1892.72 | 999.50 | 18.8 | 24.0 | 0.2861 | 0 |
| 受控混合 −10 dB | Classical MVDR (Chart, Nom) | 2523.23 | 2523.23 | 2090.57 | 12.5 | 52.0 | 0.2115 | 0 |
| 受控混合 −10 dB | Classical DMR-MFP (Chart, Nom) | 1792.31 | 1791.83 | 502.22 | 45.3 | 68.0 | 0.2039 | 0 |
| 受控混合 −10 dB | Single-Source MM-CSDM-PINN | 1853.74 | 1853.74 | 735.59 | 23.4 | 16.0 | 0.4065 | 0 |
| 受控混合 −10 dB | Dual-Source MM-CSDM-PINN (Ours) | 1888.77 | 1888.77 | 903.01 | 23.4 | 32.0 | 0.2989 | 64 |

### 5.4 跨事件 Geo-Robin 参数与调查参考

- 五组上层沉积厚度估计为 **21.56–28.17 m**，调查参考为 **23.5 m**。上层声速约 **1895–1900 m/s**，宜按等效阻抗解释。

| 数据集 / 模型 | d₁ (m) | c₁ (m/s) | ρ₁ (g/cm³) | α₁ (dB/km/Hz) | c₂ (m/s) | ρ₂ (g/cm³) | α₂ (dB/km/Hz) | 临界掠射角 (°) | 反射损失 RMSE (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared Blind Nominal Prior | 0.00 | 1950.00 | 1.850 | 0.150 | 1950.00 | 1.850 | 0.150 | 40.04 | 4.17 |
| S5 VLA Sparse-Cal (MM-CSDM-PINN) | 28.17 | 1896.75 | 1.746 | 0.244 | 1975.03 | 1.768 | 0.178 | 40.89 | 4.04 |
| S5 VLA Blind Deep (MM-CSDM-PINN) | 24.02 | 1894.84 | 1.759 | 0.245 | 1972.69 | 1.786 | 0.184 | 40.81 | 4.03 |
| S5 TLA Blind Deep (MM-CSDM-PINN) | 21.56 | 1894.92 | 1.752 | 0.239 | 1947.90 | 1.776 | 0.180 | 39.96 | 4.02 |
| S59 VLA Blind Set 1 (MM-CSDM-PINN) | 24.12 | 1899.60 | 1.850 | 0.244 | 1926.65 | 1.802 | 0.167 | 39.20 | 4.03 |
| S59 VLA Blind SIR=-5dB (MM-CSDM-PINN) | 26.75 | 1898.25 | 1.845 | 0.243 | 1919.90 | 1.801 | 0.164 | 38.95 | 4.03 |
| Bachman (1996) Survey Reference | 23.50 | 1582.70 | 1.760 | 0.200 | 2060.00 | 2.060 | 0.060 | 43.55 | 0.00 |

### 5.5 交付与复现

- 第三阶段在 .ipynb 内完成建模及导出，仓库保持零 .py 文件。直接再生成报告时，在仓库根目录运行 notebook 的共享设置单元和最后一个导出单元。全量重跑需 SWellEx‑96 官方原始波形、GPS 日志和测深数据。可在 `swellex96.ucsd.edu/downloads/` 下载 notebook 所列文件，GPS 压缩包中仅需解出 `gps/Sproul/PCode/5-13-96z.log`。
- Notebook 和压缩包。[03_seatrial_swellex96.ipynb](03_seatrial_swellex96.ipynb) · [03_seatrial_swellex96_results.zip](03_seatrial_swellex96_results.zip)
- 五张图。[实测概览](results/03_seatrial/figures/fig1_swellex96_seatrial_overview_and_spectrograms.png) · [S5 VLA](results/03_seatrial/figures/fig2_s5_vla_broadband_tracking_and_csdm.png) · [S5 TLA](results/03_seatrial/figures/fig3_s5_tla_blind_tilt_selfcal.png) · [S59](results/03_seatrial/figures/fig4_s59_interference_nulling_and_loop_tracking.png) · [跨事件汇总](results/03_seatrial/figures/fig5_cross_event_synthesis_and_geoacoustic_consistency.png)
- 指标和汇总。[配对分块差值](results/03_seatrial/metrics/seatrial1b_s5_vla_paired_block_deltas.csv) · [逐窗逐频分数](results/03_seatrial/metrics/seatrial1b_s5_vla_test_window_tone_scores.csv) · [VLA 跟踪](results/03_seatrial/metrics/seatrial1_s5_vla_tracking_and_coherence.csv) · [VLA 留出评估](results/03_seatrial/metrics/seatrial1b_s5_vla_hydrophone_extrapolation.csv) · [TLA 校准](results/03_seatrial/metrics/seatrial2_s5_tla_tilt_selfcal.csv) · [S59 定位](results/03_seatrial/metrics/seatrial3_s59_interference_localization.csv) · [Geo-Robin 对照](results/03_seatrial/metrics/seatrial_cross_event_geoacoustic_summary.csv) · [JSON 汇总](results/03_seatrial/metrics/summary_report.json) · [实验结论](results/03_seatrial/metrics/preliminary_conclusions.md)
