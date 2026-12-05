# Stage 3 Preliminary Conclusions

This report was generated from the saved metric tables in the executed SWellEx-96 notebook.

## S5 VLA

- In the strict joint window/array split, MM-CSDM SelfCal reached **0.3201**, compared with **0.3088** for two-layer MFI and **0.3369** for smooth modal correction. At ranges above 5.3 km, their joint holdout scores were **0.2505**, **0.2257**, and **0.2535**. Paired intervals resample five-minute groups within the two S5 test segments.
- In GPS-free fitting and tracking, the model's raw GPS range RMSE was **284.1 m** on deep J-15 and **348.5 m** on shallow J-13. MFI reached **223.0 m** and **1610.4 m**, respectively. In-situ CSDM coherence is a fit metric; the sparse-calibration block reports the held-out comparisons.

## S5 TLA

- Estimated tilt was **44.65°** for deep J-15 and **45.96°** for shallow J-13, against a surveyed **43.50°**. The blind method uses the nominal along-array sensor spacing. The shallow fit inherits tilt and radial-projection initialization from the deep fit.
- Blind SelfCal Viterbi RMSE was **295.2 / 454.6 m** (deep/shallow). The surveyed-geometry/Bachman reference was lower on both at **235.6 / 446.2 m**. SelfCal improved both over the fixed-vertical MM baseline.

## S59 interference

- On the recorded high-level Set 1, dual-source raw GPS range RMSE was **404.2 m**, versus **370.7 m** for Bartlett. The null gate triggered 0 times.
- On the recorded quiet Set 2 window, dual-source processing reduced median absolute range error from **1637.2 m** to **527.0 m**, with 400 m lock increasing from **29.6%** to **48.1%**. Raw RMSE increased from **1629.2 m** to **2250.3 m**. Both processors use the same learned array response in these two recorded regimes.
- In the **−5 dB controlled mixture of measured tone and off-tone CSDMs**, dual-source raw GPS RMSE was **370.3 m**, versus **1430.8 m** for the single-source method. The −5 dB mixture was also used for fitting. At **−10 dB**, dual-source RMSE rose to **1888.8 m**.

## Geo-Robin estimates

- Across the five reported fits, estimated upper-layer thickness ranged from **21.56 to 28.17 m**, compared with **23.5 m** from the survey. Upper-layer sound speeds remained near **1895–1900 m/s**. The estimates describe an effective impedance and provide limited evidence for independent recovery of the individual sediment parameters.
