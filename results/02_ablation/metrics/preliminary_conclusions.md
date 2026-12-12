# Stage 2 Ablation & Sensitivity Validation — Preliminary Conclusions

1. **Component & Robin BC Ablations (Block A1)**:
   - On passive flat `KRAKEN` (40 ranges), `Full MM-CSDM-PINN` scores `0.9684` (`MFP_RMSE = 0.0 m`). Replacing CSDM with direct MSE collapses coherence to `0.0723`; dropping multi-mode demodulation (`Single-k0 CSDM`) collapses to `0.3984`; disabling cross-frequency sharing (`Indep`) drops to `0.9315`; fixing $z_s=80$ m drops to `0.6857`.
   - With four calibration ranges from 1.00 to 1.36 km, coherence beyond 3.4 km is 0.8318 for Geo-Robin, 0.8782 for the fixed one-layer model, 0.9397 for free admittance and 0.8258 without Robin. The effect depends on the comparator.
   - On the `RAM v1.5` sloping wedge, dropping `A_slope` reduces coherence from `0.8080` to `0.8048`.

2. **Dual-Source Nulling Dissection (Block A2) & Modal/Grid Sensitivity (Block A3)**:
   - At `SIR = -5 dB / -10 dB`, disabling subspace nulling fails (`1430.9 m`), whereas `Full Dual-Source MM-CSDM (Ours)` sustains `33.5 m` and `31.2 m` (`100%` success), outperforming coarse Rank-1 projection, un-gated nulling, Rank-1 training, and nominal-manifold nulling.
   - Sweeping $c_{\max}$ confirms broadband coherence plateaus above `1800–1950 m/s` (`>0.95`), and `Nz_shot = 180` sits cleanly in the converged Numerov plateau.

3. **Sparsity/SNR Limits (Block A4) & Environmental Mismatch / Tilt Self-Calibration (Block A5)**:
   - At `SNR = -5 dB`, `MM-CSDM-PINN` maintains `0.9176` (`MFP_RMSE = 3.4 m`); with just `5` VLA elements it sustains `0.9561`; even with a single snapshot (`L=1` at `SNR=10 dB`) it reaches `0.9649`.
   - Under unmodeled `+4.0 m` bathymetry error, `MM-CSDM-PINN` substantially outperforms hard `Broadband Passive MFI` (`12.8 m` vs `75.7 m`).
   - Adding 1 scalar differentiable tilt parameter (`Diff-Tilt SelfCal`) recovers `4.01` deg (true `4.0` deg) and `6.01` deg (true `6.0` deg), boosting ocean field coherence and restoring `0.0 m` (`100%`) MFP localization directly validating Stage 3 TLA readiness.

4. **Initialization sensitivity (A6)**
   - The multistart experiment shows strong dependence of fitted layer thickness and speed on initialization. Treat the boundary parameters as effective values. See [all starts](../geo_identifiability/diagnostics.csv) and [the grid summary](../geo_identifiability/summary.csv).
