# Stage 3 Preliminary Conclusions

This report was generated from the five saved metric tables in the executed SWellEx-96 notebook.

## S5 VLA

- With sparse calibration at GPS ranges, Diff-Tilt SelfCal reached **0.4161** on joint held-out windows and hydrophones, versus **0.3966** for passive MFI. On 5.3–8.6 km windows, it reached **0.2258**, versus **0.2327** for MFI.
- In GPS-free fitting and tracking, the model's raw GPS range RMSE was **284.1 m** on deep J-15 and **347.5 m** on shallow J-13. MFI reached **223.0 m** and **1610.4 m**, respectively. In-situ CSDM coherence is a fit metric; the sparse-calibration block reports the held-out comparisons.

## S5 TLA

- Estimated tilt was **44.67°** for deep J-15 and **45.76°** for shallow J-13, against a surveyed **43.50°**. The blind method uses the nominal along-array sensor spacing. The shallow fit inherits tilt and radial-projection initialization from the deep fit.
- Blind SelfCal Viterbi RMSE was **297.9 / 466.5 m** (deep/shallow). The surveyed-geometry/Bachman reference was lower on both at **235.6 / 446.2 m**. SelfCal improved both over the fixed-vertical MM baseline.

## S59 interference

- On the recorded high-level Set 1, dual-source raw GPS range RMSE was **404.2 m**, versus **370.7 m** for Bartlett. The null gate triggered 0 times.
- On the recorded quiet Set 2 window, dual-source processing reduced median absolute range error from **1642.3 m** to **527.0 m**, with 400 m lock increasing from **25.9%** to **48.1%**. Raw RMSE increased from **1769.8 m** to **2250.3 m**. Both processors use the same learned array response in these two recorded regimes.
- In the **−5 dB controlled mixture of measured tone and off-tone CSDMs**, dual-source raw GPS RMSE was **370.3 m**, versus **1370.4 m** for the single-source method. The −5 dB mixture was also used for fitting. At **−10 dB**, dual-source RMSE rose to **1886.0 m**.

## Geo-Robin estimates

- Across the five reported fits, estimated upper-layer thickness ranged from **21.48 to 26.75 m**, compared with **23.5 m** from the survey. Upper-layer sound speeds remained near **1895–1900 m/s**. The estimates describe an effective impedance and provide limited evidence for independent recovery of the individual sediment parameters.
