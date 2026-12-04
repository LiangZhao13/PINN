# Research Handoff — 方向一：多模解调宽带与相位无关水声物理信息神经网络（MM-CSDM-PINN）

> **阶段状态**：第一阶段 **公平严谨仿真基准（Fair Independent-Solver Benchmark）** 已按审稿级公平标准完成全面重构、独立正演验证与端到端复现（零 `.py` 源码，全流程 `.ipynb` 执行）；本文档完整记录研究问题、方法架构、公平化改造细则、第一阶段实测数据及后续 Ablation / Sea Trial 接力计划。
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

## 四、工程规范与后续两阶段接力计划

1. **硬性约束**：全流程纯 Python `.ipynb` 建模验证，仓库内**零 `.py` 文件**；每次阶段交付包含完整执行的 `.ipynb`、全套图表/CSV 与打包 `.zip`（[01_benchmark_validation_results.zip](01_benchmark_validation_results.zip)）。
2. **第二阶段 — Ablation（`02_ablation_validation.ipynb`）**：在独立 KRAKEN / RAM 基准上逐项消融多模解调、跨频色散共享、CSDM/相对条纹损失与 7 参数 Geo-Robin 边界，并补充模态截断、SNR（`-5..20 dB`）、阵元抽稀与 SSP/地形扰动鲁棒性实验。
3. **第三阶段 — Sea Trial（`03_seatrial_swellex96.ipynb`）**：在真实 SWellEx-96 Event S5（VLA + TLA 倾斜阵，49–400 Hz 深/浅双声源）与 Event S59（近场强干扰水面船 + 转弯变水深航迹）上完成真实海试盲重建与抗干扰定位验证。
