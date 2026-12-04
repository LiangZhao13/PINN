# Research Handoff — 方向一：多模解调宽带与相位无关水声物理信息神经网络（MM-CSDM-PINN）

> **阶段状态**：第一阶段 **Benchmark（仿真基准与 SOTA 横向对比）** 已在纯 Python `.ipynb` 环境完整跑通并验证；本文档记录研究问题、方法架构、研究意义、第一阶段实测结果、工程约定及后续第二阶段（Ablation）与第三阶段（Sea Trial）的接力方案。
> **目标期刊**：*Journal of the Acoustical Society of America (JASA)*（首选）/ *IEEE Journal of Oceanic Engineering (IEEE JOE)* / *Ocean Engineering (OE)*。

---

## 一、研究问题与前沿文献缺口（Research Problem & Gaps）

2024–2026 年水声物理信息神经网络（PINN）以 **OceanPINN 脉络**（Park et al., JASA 2024/2025; Adaptive-PINN, JASA-EL 2025; PreT-OceanPINN, JASA 2025.11; PE-based PIML, JASA 2026.01; SA-PINN, JASA-EL 2026.04; RPINN, JASA 2026.10）为主流，但在物理建模与真实被动声呐工程中仍存在四大硬伤：

1. **单参考波数 $k_0$ 包络解调在 200–400 Hz 失效**：现有方法普遍假设 $p(r,z) = H_0^{(2)}(k_0 r)\psi(r,z)$（$k_0 = \omega/1500$）并逐频独立训练。而在浅海波导（如 SWellEx-96）中高频段，大量简正波共存且干涉剧烈——实测计算表明，**`388 Hz` 时 SWellEx-96 场能量的 99% 分散在前 85 阶简正波中（$c_{\text{ph}} \le 1936\text{ m/s}$）**。单一 $k_0$ 无法消除多模拍频振荡，导致基于坐标 MLP/SIREN 的网络出现严重的**高频频谱偏置（Spectral Bias）**，在水体未观测层（如 VLA 上方 `0–94 m` 温跃层）和远距盲外推段完全失真。
2. **已知发射端绝对相位与声源级的强假设**：几乎所有既有工作直接对复声压 $p(r,z)$ 拟合 MSE，隐含了发射端相干同步参考、已知绝对声源级（SL）与精确声源深度的理想前提，一旦进入真实被动声呐（随机快拍初相 $\varphi_{j,f}^{(\ell)} \sim \mathcal{U}[-\pi,\pi]$、未知宽带源级），复声压 MSE 直接崩溃。
3. **海底物理缺失与斜坡地形外推退化**：纯水柱 PDE 配合简化压力释放截断或硬边界在未知多层沉积层/斜坡海床下无法正确刻画临界角反射与截断模式衰减，导致上坡外推与全水层干涉条纹相位漂移。
4. **缺乏强水面干扰船抗干扰能力**：真实海试（如 SWellEx-96 Event S59）常伴随近场强水面船宽带干扰（$\text{SIR} < 0\text{ dB}$），单源匹配场与普通 PINN 拷贝场会被干扰船俘获而丢失水下目标。

---

## 二、核心方法与验证期关键演进（Methodology: `MM-CSDM-PINN`）

为攻克上述问题，我们在 [01_benchmark_validation.ipynb](file:///home/antigravity/LiangZhao13/PINN/01_benchmark_validation.ipynb) 中构建并验证了 **MM-CSDM-PINN**（*Multi-Mode Demodulated Broadband PINN with Phase-Invariant Cross-Spectral Constraints and Learnable Passive Modal Robin Boundaries*）。所有模型**仅已知水体 CTD 声速剖面 $c_w(z)$ 与地形 $H(r)$，对真实三层地声海床参数完全盲测**。

### 2.1 四大核心模块

1. **物理嵌入的水柱可微 Sturm–Liouville 模态求解 + 跨频共享色散网络**
   - 从盲先验名义半空间（$c_{\text{nom}}=2220\text{ m/s}$、$\rho_{\text{nom}}=1.80\text{ g/cm}^3$、$\alpha_{\text{nom}}=0.12\text{ dB/(km}\cdot\text{Hz)}$，与 SWellEx-96 三层海床完全不同）获取候选模态索引后，由**跨频共享色散 MLP**联合预测各模态波数修正与衰减：
     $$k_m(\omega_f; H_k) = k_{m,0}(\omega_f; H_k) + \Delta k_{r,m}(\omega_f, H_k) - i\alpha_m(\omega_f, H_k), \qquad \alpha_m \ge 0$$
   - 在水体归一化深度网格 $\zeta = z/H(r) \in [0, 1]$ 上嵌入**完全可微的 4 阶 Numerov 水柱 Sturm–Liouville 积分器**（严格满足海面压力释放硬边界 $\Phi_m(0)=0$），仅依赖已知水体 $c_w(z)$ 即可高精度反传梯度至 $k_m$，彻底消除 `0–94 m` 未观测温跃层在 `200–400 Hz` 的垂直方向频谱偏置。
   - **极简参数量**：全宽带 6 个频点联合模型总参数仅 **5,555**（不到逐频坐标 PINN 基线 `76,812` 的 **1/13**）。

2. **可学习被动模态条件化 Robin 海底阻抗边界 + 变地形绝热 WKB 延拓**
   - 在海底 $z = H(r)$ 处嵌入以频率、模态相速度比和局部水深为输入的神经网络导纳 $Y_\phi(\omega_f, k_m/k_0, H)$（通过 `softplus` 保证无源被动性 $\text{Re}(Y_\phi) \ge 0$）：
     $$\mathcal{L}_{\text{Robin}} = \mathbb{E}_{f,m,k}\!\left[\frac{\left|\partial_n \Phi_m|_{z=H_k} + i k_0(\omega_f) Y_\phi(\omega_f, k_m/k_0, H_k)\,\Phi_m|_{z=H_k}\right|^2}{k_0(\omega_f)^2 + 1}\right]$$
   - 面向变水深斜坡（Benchmark 2：$H(r): 216.5\text{ m} \to 156.5\text{ m}$），沿 $H \in [156.5, 216.5]\text{ m}$ 布置 **6 个盲先验水深锚点**进行批量可微 Numerov 求解，并通过绝热 WKB 相位积分 $\Theta_m(r, \omega) = \int_0^r k_m(r', \omega)\,dr'$ 与幅值守恒因子 $\sqrt{k_m(0)/k_m(r)}$ 实现无周波跳跃的斜坡外推：
     $$p_\theta(r, z, \omega_f) = \sum_{m=1}^{M_f} A_{m,\theta}(r, \omega_f)\,\Phi_{m,\theta}(z/H(r), r, \omega_f)\,H_0^{(2)}\big(\Theta_m(r, \omega_f)\big)$$

3. **互易性盲声源深度自校准 + 相位无关去噪互谱密度矩阵（CSDM）与相对干涉条纹损失**
   - 首先利用盲先验在 `[4, 210] m` 执行一次性快速 CSDM 相干扫描（`< 0.2 s`）自动锁定声源深度初值并联合微调，无需已知声源深度或标定参考。
   - 在被动观测下，先通过最小一半特征值中位数估计噪声基底 $\hat{\sigma}_n^2$ 得到去噪互谱矩阵 $\hat{\mathbf{K}}_{j,f}^{\text{den}}$，再联合最小化**归一化特征子空间投影损失**与**频内跨距离相对对数能量条纹损失**（闭式消除未知频率源级 $A_f$ 与快拍随机初相 $\varphi_{j,f}^{(\ell)}$）：
     $$\mathcal{L}_{\text{CSDM}} = \frac{1}{N_r F}\sum_{j,f}\left(\lambda_{\max}\!\left(\tilde{\mathbf{K}}_{j,f}\right) - \frac{\hat{\mathbf{p}}_{j,f}^H \tilde{\mathbf{K}}_{j,f} \hat{\mathbf{p}}_{j,f}}{\|\hat{\mathbf{p}}_{j,f}\|_2^2}\right), \qquad \mathcal{L}_{\text{TL-rel}} = \frac{1}{N_r F}\sum_{j,f}\left(\Delta \log E_{j,f} - \overline{\Delta \log E}_{\cdot, f}\right)^2$$

4. **污染双源流盲学习与离格海面干扰局部 Rank-2 SVD 子空间零陷投影（Benchmark 3）**
   - 直接从 `SIR = -5 dB` 强干扰污染的被动互谱流（无干净标定帧、无轨迹与海床真值）中，通过**盲交替秩-2 信号子空间一致性**（频域延拓 `3 -> 6` 频点）优化格林函数流形 $\hat{\mathbf{g}}(r, z_s, \omega_f)$。
   - 定位阶段当全局主峰落入近海面带（$z < 18\text{ m}$）时，在 `2 m` 精细搜索网格上对 $(\hat{r}_I, z \in \{4,6,8,10\}\text{ m})$ 局部邻域构造 **Rank-2 SVD 正交零陷投影算子** $\mathbf{P}_\perp(f) = \mathbf{I} - \mathbf{U}_{I,2}(f)\mathbf{U}_{I,2}(f)^H$，再对投影后水下区间（$z \ge 18\text{ m}$）执行宽带非相干 Bartlett 测距定深。

### 2.2 第一阶段验证期间打磨出的三项关键技术演进（相较初始构想）

1. **由“纯坐标分支 MLP”演进为“可微 Numerov 水柱物理射击 + 互易性源深自校准”**：实测发现 388 Hz 有 ~85 个有效传播模态，纯黑箱神经网络在 VLA 上方无传感器区间（`0–94 m`）极难收敛；引入可微 4 阶 Numerov 水柱 ODE 后，从 `z=0` 向下精确积分至 `z=H`，使 `0–90 m` 上层盲区重建相干度达到 **0.88–0.92**。
2. **由“单锚点启发式斜坡波数偏移”演进为“6 水深锚点盲先验 + 频域延拓”**：初版固定 `dk_H` 启发式偏置给低阶截获模态引入了假相位累积（导致 B2 斜坡外推相干度仅 `0.147`）；修正为基于盲先验的 6 锚点绝热 WKB 积分与 `3 -> 5 -> 6` 频域延拓后，B2 全场相干度跃升至 **0.8032**，盲区斜坡外推相干度跃升至 **0.8270**。
3. **由“单点 Rank-1 干扰消去”演进为“2 m 精细网格 Rank-2 局部海面 SVD 零陷”**：真实水面干扰船（$z_I = 6\text{ m}$）位于 `4/8 m` 离散搜索格点之间，Rank-1 单点消去会在远距目标后期（`3.3–3.6 km`）残留约 5–10% 离格海面泄漏；升级为 `2 m` 细栅格 `3x4` 海面邻域 Rank-2 SVD 投影后，**`SIR = -5 dB` 与 `-10 dB` 下的跟踪成功率均从 84%/40% 提升至 100.0%（Range RMSE = 38.8 m）**。

---

## 三、学术与工程意义（Significance）

| 维度 | 既有 JASA / JASA-EL 主流工作（2024–2026） | 本文 `MM-CSDM-PINN` 突破点 |
| :--- | :--- | :--- |
| **物理调制机制** | 单一 $k_0 = \omega/1500$ 包络，逐频独立训练 | 跨频共享色散 + 可微水柱 Numerov 多模解析物理融合 |
| **高频段适用性** | `200–400 Hz` 相干度急剧恶化（实测 `388 Hz` 仅 `0.09–0.45`） | `49–388 Hz` 全频段稳定保持 `0.86–0.97`（均使用仅 5,555 参数） |
| **相位与源级假设** | 依赖复声压 MSE（隐含发射同步相干参考与已知源级） | 仅需去噪被动互谱 CSDM 与相对条纹，无同步参考下仍达 `0.9327` |
| **海底与地形适应** | 仅水柱约束或简化的压力释放/刚性截断边界 | 被动模态条件化 Robin 阻抗边界 + 绝热 WKB，盲区斜坡外推 `0.8270` |
| **抗干扰定位能力** | 仅限干净单源（如 SWellEx-96 Event S5） | 从 `SIR = -5 dB` 污染流盲学流形，`SIR = -10 dB` 仍实现 100% 定位 |

---

## 四、第一阶段 Benchmark 实测结果总览

### 4.1 前置数学与正演求解器校验

- **PyTorch 复数 Hankel 函数 `hankel2_asymp`（4 项 DLMF `10.17.6`，`torch.complex128`）**：在 $|z| \in [150, 7000]$ 与 `scipy.special.hankel2` 对比最大相对误差：$H_0^{(2)} = 2.993 \times 10^{-12}$，$H_1^{(2)} = 3.647 \times 10^{-12}$。
- **Solver A（SWellEx-96 三层海床守恒有限差分简正波求解器）**：`388 Hz`（111 阶模态）下柱面 Helmholtz 离散相对残差为 **$2.004 \times 10^{-3}$**。
- **Solver B（Collins Split-Step Padé `[2/2]` 宽角 PE 求解器）**：`148 Hz` 平底波导 `[1, 4] km` 全水层与 Solver A 空间复相干度达 **0.99980**。

### 4.2 Benchmark 1：SWellEx-96 宽带波导重构与定位（`49, 94, 148, 201, 283, 388 Hz`）

> 实验设定：采用真实 `i9606.prn` CTD 与 `positions_vla.txt`（21 元 `94.125–212.25 m`），在 `[1.0, 3.4] km` 取 40 个稀疏距点观测（`SNR = 15 dB`，`L = 10` 快拍）；`0–90 m` 上层温跃层与 `(3.4, 4.0] km` 远距段完全未观测；所有 PINN 对真实三层海床盲测。

| 场景 | 方法 | `Coh_All` | `Coh_Upper` (0–90 m) | `Coh_Extrap` (3.4–4.0 km) | `388 Hz Coh` | `TL_MAE` (dB) | `MFP_RMSE` (m) | 参数量 | 6频耗时 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1a 相干** | `OceanPINN` | 0.3629 | 0.3173 | 0.3300 | 0.0929 | 5.95 | 72.64 | 76,812 | 24.31 |
| | `Adaptive-PINN` | 0.3462 | 0.3266 | 0.3363 | 0.1041 | 6.73 | 483.49 | 76,812 | 22.46 |
| | `SA-PINN` | 0.5292 | 0.3108 | 0.3273 | 0.4530 | 4.86 | 466.69 | 76,812 | 23.04 |
| | `PreT-OceanPINN` | 0.3417 | 0.3296 | 0.3146 | 0.1049 | 6.88 | 63.99 | 76,812 | 24.83 |
| | **`MM-CSDM-PINN` (本文)** | **0.8961** | **0.8809** | **0.9022** | **0.8573** | **3.13** | **0.00** | **5,555** | 25.96 |
| **B1b 被动** | `OceanPINN (MSE)` | 0.2664 | 0.2989 | 0.2648 | 0.1194 | 7.68 | 1016.42 | 76,812 | 22.63 |
| | `SA-PINN (MSE)` | 0.4140 | 0.3257 | 0.2429 | 0.3552 | 5.89 | 548.00 | 76,812 | 22.75 |
| | `PreT-OceanPINN (MSE)` | 0.3008 | 0.3153 | 0.3357 | 0.1125 | 7.81 | 181.74 | 76,812 | 24.75 |
| | `Single-k0 CSDM-PINN` | 0.3117 | 0.3016 | 0.2382 | 0.1762 | 7.41 | 75.82 | 76,812 | 26.56 |
| | **`MM-CSDM-PINN` (本文)** | **0.9327** | **0.9165** | **0.9531** | **0.8819** | **2.59** | **0.00** | **5,555** | 28.30 |

*注：本文方法同时盲反演出声源深度 `56.04 m`（B1a）与 `55.62 m`（B1b），真值为 `54.0 m`。*

### 4.3 Benchmark 2：上坡楔形变水深波导（$H(r): 216.5\text{ m} \to 156.5\text{ m}$，被动未知相位）

| 方法 | `Coh_All` | `Coh_Upper` (0–90 m) | `Coh_Extrap` (3.4–4.0 km) | `NMSE_Aligned` | `TL_MAE` (dB) | 6频耗时 (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `OceanPINN (MSE)` | 0.2487 | 0.3301 | 0.3417 | 0.9947 | 7.38 | 18.98 |
| `Single-k0 CSDM (Neumann BC)` | 0.2709 | 0.3066 | 0.2597 | 0.9954 | 7.41 | 27.58 |
| `Single-k0 CSDM (Trunc BC)` | 0.2975 | 0.3225 | 0.3014 | 0.9864 | 7.49 | 26.26 |
| **`MM-CSDM-PINN (Robin)` (本文)** | **0.8032** | **0.8783** | **0.8270** | **0.4367** | **3.11** | 62.41 |

*注：盲反演声源深度 `53.73 m`（真值 `54.0 m`）。*

### 4.4 Benchmark 3：强水面船干扰下的被动双源测距定深（Event S59 预演）

目标深 `54.0 m`（`1450 -> 3750 m`，25 个时刻），近场干扰船深 `6.0 m`（掠过 CPA `1050 m`），`L = 12` 随机快拍、`SNR = 15 dB`：

| 方法 | `SIR = +5 dB` | `SIR = 0 dB` | `SIR = -3 dB` | `SIR = -5 dB` | `SIR = -6 dB` | `SIR = -10 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mismatched Pekeris MFP` | 23.63 m / 100.0% / 8.15 dB | 24.73 m / 100.0% / 7.07 dB | 1424.37 m / 4.0% / 7.45 dB | 1425.10 m / 4.0% / 8.18 dB | 1423.96 m / 4.0% / 8.49 dB | 1424.61 m / 4.0% / 9.35 dB |
| `OceanPINN (B1b Replica)` | 866.14 m / 24.0% / 2.40 dB | 911.32 m / 20.0% / 2.16 dB | 905.38 m / 20.0% / 2.04 dB | 992.34 m / 24.0% / 1.76 dB | 1134.54 m / 12.0% / 1.66 dB | 1394.62 m / 8.0% / 2.10 dB |
| `Single-Source MM-CSDM` | 37.02 m / 100.0% / 7.46 dB | 1279.44 m / 40.0% / 6.92 dB | 1437.40 m / 4.0% / 8.52 dB | 1436.61 m / 4.0% / 9.39 dB | 1437.40 m / 4.0% / 9.80 dB | 1436.52 m / 4.0% / 10.94 dB |
| **`Dual-Source MM-CSDM` (本文)** | **37.72 m / 100.0% / 7.12 dB** | **38.93 m / 100.0% / 7.02 dB** | **39.67 m / 100.0% / 6.86 dB** | **38.75 m / 100.0% / 6.68 dB** | **39.22 m / 100.0% / 6.64 dB** | **38.76 m / 100.0% / 5.94 dB** |

*注：表中指标格式为 `Range RMSE / 成功率 (<=100 m) / PSR`（源自 [benchmark3_dualsource_sir_metrics.csv](results/01_benchmark/metrics/benchmark3_dualsource_sir_metrics.csv)）；`Dual-Source MM-CSDM (Ours)` 在 `+5 dB` 至 `-10 dB` 全部 6 档下 `Depth RMSE` 均稳定在 `2.0 m`，从 `SIR = -5 dB` 污染流盲学习格林函数流形耗时 `33.10 s`。*

### 4.5 生成图件索引

1. [fig1_swellex_env_and_envelope_motivation.png](results/01_benchmark/figures/fig1_swellex_env_and_envelope_motivation.png) — SWellEx-96 实测 CTD、部分孔径 VLA 与 388 Hz 空间频谱动机图
2. [fig2_benchmark1_broadband_comparison.png](results/01_benchmark/figures/fig2_benchmark1_broadband_comparison.png) — B1a/B1b 全频段相干曲线、上层/外推柱状图与 388 Hz 二维 TL 重建对比
3. [fig3_dispersion_and_wavenumber_recovery.png](results/01_benchmark/figures/fig3_dispersion_and_wavenumber_recovery.png) — 跨频色散曲线 $c_m(f)$ 与被动 Robin 边界反演模态衰减
4. [fig4_benchmark2_sloping_wedge_robin.png](results/01_benchmark/figures/fig4_benchmark2_sloping_wedge_robin.png) — 上坡楔形波导 201 Hz 二维 TL 与 `3.4–4.0 km` 外推精度曲线
5. [fig5_benchmark3_dualsource_sir_localization.png](results/01_benchmark/figures/fig5_benchmark3_dualsource_sir_localization.png) — 双源 `SIR = -5 dB` 模糊度图、航迹跟踪与 `+5 → -10 dB` 鲁棒性扫描

---

## 五、仓库结构与后续阶段接力计划（Repo Map & Next Stages）

### 5.1 工程规范（硬性约定）

- **全流程纯 Python `.ipynb` 建模与验证，仓库内不保留任何 `.py` 文件**。
- 每个阶段完成后输出完整执行后 `.ipynb`、图表/CSV 汇总及打包 `.zip`。
- 大体积原始声学二进制（如 `data/swellex96/J1312315.vla.21els.sio.gz`，331 MB）通过 `.gitignore` 排除在 Git 版本库之外；可从 `https://swellex96.ucsd.edu/downloads/` 直接拉取复现。

### 5.2 仓库文件清单

- `01_benchmark_validation.ipynb`：第一阶段全量仿真与基线对比可执行 Notebook（CPU 约 8 分钟可完整重现）。
- `01_benchmark_validation_results.zip`：第一阶段全部产物归档压缩包（含 Notebook、5 张图、5 张 CSV、JSON、Conclusions 与 `HANDOFF.md`）。
- `results/01_benchmark/{figures,metrics}/`：所有图件与量化指标。
- `data/swellex96/`：已纳入仓库的轻量级 SWellEx-96 官方环境/阵型/航迹文件（`ctds/`、`positions_vla.txt`、`positions_tla.txt`、`RangeEventS5/`、`RangeEventS59/`、`sioread.m`）。

### 5.3 后续两阶段工作接力计划

1. **第二阶段 — Ablation（`02_ablation_validation.ipynb`）**
   - 在统一基准上逐项消融 4 个核心组件：（a）退回单 $k_0$ 解调、（b）关闭跨频色散共享、（c）关闭 CSDM / 相对条纹损失、（d）关闭模态条件化 Robin 边界（对比统一导纳 $Y_\phi(r,\omega)$ vs 模态条件化 $Y_\phi(r,\omega,k_m)$）。
   - 补齐机理与边界敏感性测试：模态数截断敏感度、SNR（`-5` 到 `20 dB`）、阵元抽稀（21 → 11 → 7 元）、SSP/水深微扰失配分析。
2. **第三阶段 — Sea Trial（`03_seatrial_swellex96.ipynb`）**
   - **SWellEx-96 Event S5（VLA 21 元 + TLA 22 元倾斜阵）**：解析已下载到沙箱的 `J1312315.vla.21els.sio.gz`（并拉取对应 TLA `.sio.gz`）提取真实 49–400 Hz 线谱 CSDM，评估深源（54 m）与浅源（9 m）全宽带重构、倾斜几何鲁棒性及 MFP 跟踪精度。
   - **SWellEx-96 Event S59（强干扰水面船 + 转弯变水深航迹）**：解析 `J1341145.*.sio.gz` 与 `SproulToVLA.S59.txt`，验证 Rank-2 局部海面子空间零陷 + 变水深 Robin 边界在真实强干扰海试下的目标跟踪成功率与 PSR 增益。
