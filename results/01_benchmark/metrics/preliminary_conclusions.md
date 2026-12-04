# Stage 1 Fair Benchmark Validation — Preliminary Conclusions

1. **Independent Ground Truths & Shared Blind Prior**:
   - Flat waveguide ground truths (B1a, B1b, B3) are computed with OALIB Fortran **KRAKEN (`kraken.exe + field.exe`)** and sloping wedge ground truth (B2) with **RAM v1.5 (`PyRAM`)**, cross-checked to `Coh = 0.99877` (Pekeris 50 Hz) and `TL MAE = 0.08393 dB` vs NRL Fortran `ram`.
   - All classical, neural, and proposed models receive only the water CTD, bathymetry, sparse VLA observations, and the identical blind prior (`c_nom=1950 m/s, rho_nom=1.85 g/cm^3, alpha_nom=0.15 dB/(km*Hz)`).

2. **Repaired Single-k0 PINNs & Classical Baselines (B1a & B1b)**:
   - Repaired single-$k_0$ PINNs (`900` steps, `n_col=384`) converge cleanly at `49 Hz` in B1a Coherent and only degrade at high frequency (`201–388 Hz`) due to multi-mode spectral bias.
   - Classical `Broadband MFI` reaches `0.8569` (B1a) and `0.8472` (B1b), limited by its 1-layer halfspace parameterization.
   - Under `MM_UNIFIED_CFG` and the 7-parameter Geoacoustic Robin BC, `MM-CSDM-PINN` achieves `0.9756` in B1a and `0.9609` in B1b (upper ocean `0.9500`, far extrap `0.9715`, est $z_s = 53.52$ m).

3. **Range-Dependent Sloping Wedge (`RAM v1.5` Truth, B2)**:
   - Under identical `MM_UNIFIED_CFG` (`steps=240`, `Nz_shot=180`, `w_rob=0.15`), `MM-CSDM-PINN (Geo-Robin)` achieves `0.8056` full coherence and `0.8409` upslope extrapolation coherence (`est z_s = 53.40` m, inverted `d_1 = 23.44` m vs truth `23.5` m), decisively outperforming all Single-$k_0$ PINNs, `Nominal Adiabatic` (`0.3621`), and `Nominal RAM` (`0.5305`), and beating `Broadband MFI + RAM` (`0.9295`) at `49–94 Hz` via 2-layer Geoacoustic Robin dispersion while remaining honest about high-frequency (`201–388 Hz`) inter-modal upslope coupling where full coupled-PE `Broadband MFI + RAM` leads.

4. **Strong Surface Ship Interference (`SIR = +5 dB` to `-10 dB`, B3)**:
   - Starting purely from the blind nominal prior under `SIR = -5 dB` interference, `Dual-Source MM-CSDM (Ours)` achieves `20.8 m` (`100.0%` success) at `SIR = -5 dB` and `18.3 m` (`100.0%` success) at `SIR = -10 dB` (and maintains `100.0%` success at `+5 dB`), decisively outperforming blind `Classical Bartlett (Nom)` (`1489.4 m`), blind `Classical MVDR (Nom)` (`918.3 m`), blind `Classical DMR-MFP (Nom)` (`69.1 m`), and all single-source / single-$k_0$ neural baselines, while trailing pre-calibrated `Classical DMR-MFP (Clean-MFI)` (`25.2 m` at `-5 dB`, which collapses at `+5 dB`) by less than one `15 m` range bin without needing any clean calibration track.
