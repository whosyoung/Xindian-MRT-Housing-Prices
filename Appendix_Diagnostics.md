# Appendix B. Diagnostics

We assessed the M5 regression from Appendix A using the same 331 training transactions. The response is the natural log of unit price, and the predictors are log MRT distance, house age, its square, transaction date, store count, latitude, and longitude. We reserved the 83 test transactions for the final validation. [Appendix A](Appendix_Model_Selection.md)

## B.1 Functional form, variance, and normality

The residual smoother stays close to zero across most fitted values and bends down slightly at the upper end. A quadratic Ramsey RESET check using HC3 standard errors gives $p = 0.817$. The scale–location plot shows a fairly flat spread across most fitted values, and the Breusch–Pagan LM test gives $p = 0.525$. This is consistent with the improvement after taking the log of unit price in Figure 8. [Figure 8](model_selection_output/figure8_residuals_raw_vs_log.png) · [Diagnostic statistics](model_diagnostics_output/table_diagnostics_summary.csv)

The normal Q–Q plot shows clear departures at both ends, particularly the lowest residual. Residual kurtosis is 15.58, and the Jarque–Bera test gives $p < 0.001$. The heavy tails motivate checking how the distance coefficient changes when the most influential cases are omitted. The Q–Q plot uses internally studentized residuals, while the influence table uses externally studentized residuals for case screening.

![Figure 9. M5 residuals versus fitted values, normal Q–Q plot, scale–location plot, and Cook’s distance](model_diagnostics_output/figure9_m5_diagnostics.png)

## B.2 Multicollinearity

The age and age-squared terms each have a VIF above 16 in the original parameterization. We centered age at its training-set mean (17.6266 years) before squaring it and retained both powers. Their VIFs drop to 1.25 and 1.43. The other VIFs range from 1.03 to 3.14. Centering is a reparameterization of the same quadratic model, so the fitted values, adjusted $R^2$ (0.730), and log-distance coefficient are identical up to numerical precision. [Full VIF table](model_diagnostics_output/table_vif.csv)

## B.3 Influential observations

With $n = 331$ and eight coefficients including the intercept, 19 observations exceed the Cook’s distance screening line $4/n = 0.0121$, 14 exceed the leverage line $2p/n = 0.0483$, and two have absolute externally studentized residuals above 3. The cutoffs identify transactions for review. The two largest Cook’s distances correspond to transactions 114 and 149 in the original Excel workbook. Their input values match the training CSV. The available data support treating them as unusual transactions and keeping them in the main fit. [Full influence table](model_diagnostics_output/table_influence.csv) · [Source workbook](data/Real%20estate%20valuation%20data%20set.xlsx)

| Training row¹ | Workbook `No` | MRT distance (m) | Unit price² | External studentized residual | Leverage | Cook’s distance |
|---:|---:|---:|---:|---:|---:|---:|
| 103 | 114 | 393.26 | 7.6 | −8.75 | 0.0126 | 0.0989 |
| 122 | 149 | 3,780.59 | 45.1 | 4.92 | 0.0333 | 0.0971 |

¹ The first observation in the training CSV is row 1. ² In NT$10,000 per ping.

We refit M5 omitting each transaction individually and then both together. The log-distance coefficient changes from −0.1436 in the full training set to between −0.1470 and −0.1435. The HC3 intervals exclude zero in all four fits. These intervals show sensitivity to case removal under heteroskedasticity-robust inference. Section B.4 checks sensitivity to spatial dependence. [Full case-deletion results](model_diagnostics_output/table_distance_sensitivity.csv)

| Training rows omitted | $n$ | Log-distance coefficient | HC3 95% CI |
|---|---:|---:|---:|
| None | 331 | −0.1436 | [−0.1741, −0.1132] |
| 103 | 330 | −0.1470 | [−0.1769, −0.1170] |
| 122 | 330 | −0.1435 | [−0.1742, −0.1129] |
| 103 and 122 | 329 | −0.1469 | [−0.1769, −0.1168] |

## B.4 Spatial and temporal patterns

The residual plot by transaction date shows medians fluctuating near zero across the 12 dates, with no clear sustained trend. Multiple transactions share coordinates, and the residual map suggests some local clustering. We used Moran’s $I$ on the log-scale OLS residuals with symmetric nearest-neighbor weights, including ties at the neighbor boundary. The one-sided exploratory $p$-values use 999 residual permutations with reprojection onto the M5 residual space after each permutation. We found evidence of positive local clustering at four neighbors ($I = 0.093$, $p = 0.002$) and eight neighbors ($I = 0.041$, $p = 0.008$). At 12 neighbors the estimate was smaller ($I = 0.009$, $p = 0.100$), so the result depends on the neighborhood definition. [Spatial autocorrelation results](model_diagnostics_output/table_residual_spatial_autocorrelation.csv)

![Figure 10. M5 residuals by location and transaction date](model_diagnostics_output/figure10_m5_spatial_temporal.png)

We checked whether nearby dependence changes the inference for the distance coefficient using a spatial HAC covariance estimate with a compact taper and bandwidths of 0.5, 1, and 2 km. The distance coefficient remains −0.1436. The spatial standard errors are 0.0184, 0.0164, and 0.0129, respectively, and all three approximate 95% intervals exclude zero. At 1 km the interval is [−0.1757, −0.1116]. The bandwidth comparison documents sensitivity to spatial covariance in this dataset. [Spatial standard errors and intervals](model_diagnostics_output/table_distance_spatial_se.csv)

## B.5 Model handoff

We propose retaining M5 with centered age and all 331 training transactions. The negative adjusted association between MRT distance and unit price is stable in the case-deletion and spatial covariance checks. The final report should describe the heavy tails and short-range residual clustering, and present the spatial HAC sensitivity alongside the distance inference. For holdout predictions, use the training-set age mean of 17.6266 years and the training-based back-transformation documented in Appendix A. [Appendix A](Appendix_Model_Selection.md)

To regenerate Figures 9–10 and all six tables, run from the repository root in Windows PowerShell with the project’s Python environment active.

```powershell
python -m pip install numpy pandas scipy "matplotlib>=3.6" "statsmodels>=0.14"
python model_diagnostics.py
```
