# Stage 1 Benchmark Validation — Preliminary Conclusions

1. **High-Frequency Multi-Mode Breakdown of Single-k0 PINNs & Multi-Mode Resolution**:
   - In SWellEx-96 at 388 Hz, 99% of acoustic field energy is distributed across ~85 propagating modes (`c_ph <= 1936 m/s`).
   - Single-$k_0$ envelope PINNs (`OceanPINN`, `Adaptive-PINN`, `SA-PINN`, `PreT-OceanPINN`) fail to accurately reconstruct the unobserved upper thermocline (`0-90 m`) and far-range blind extrapolation zone (`3.4-4.0 km`) above 200 Hz.
   - `MM-CSDM-PINN` combines joint broadband dispersion, differentiable 4th-order Numerov water-column Sturm-Liouville modes, and a learnable passive modal Robin boundary, achieving `0.8961` mean coherence in B1a Coherent and `0.9327` in B1b Passive while running **~4-5x faster** than per-frequency coordinate PINNs.

2. **Passive Unknown-Phase & Unknown-Source-Level Robustness (B1b)**:
   - Under realistic unsynchronized random phases and frequency-dependent source amplitudes, complex-MSE PINNs collapse (`Coh_All < 0.25`), whereas `MM-CSDM-PINN` preserves full-waveguide coherence (`0.9327`), upper-ocean reconstruction (`0.9165`), far-range extrapolation (`0.9531`), and blindly recovers source depth (`55.62 m` vs `54.0 m` truth).

3. **Range-Dependent Sloping Wedge & Learnable Passive Modal Robin BC (B2)**:
   - On the `216.5 m -> 156.5 m` upslope wedge, Adiabatic WKB phase integration + Learnable Passive Modal Robin BC achieves `0.8032` mean water-column coherence and `0.8270` blind upslope extrapolation coherence (`est zs=53.73 m`), dramatically outperforming truncated pressure-release (`0.3014`) and Neumann (`0.2597`) bottom BCs.

4. **Strong Surface Ship Interference Cancellation (B3, Event S59 Precursor)**:
   - Trained blindly on contaminated rank-2 passive CSDM snapshots (`SIR = -5 dB`), `Dual-Source MM-CSDM-PINN` achieves `38.8 m` target range RMSE (`100.0%` success rate) at `SIR = -5 dB` and `38.8 m` at `SIR = -10 dB`, overcoming interferer capture where single-source MFP fails.
