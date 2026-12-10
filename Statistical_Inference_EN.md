---
title: "MRT Access and House Prices"
subtitle: "Research Question, Statistical Model and Statistical Inference"
---

# 1. Research Question

Homes close to an MRT station are generally expected to sell for more, but they also tend to be in different parts of the district and to have more shops nearby. A raw comparison by distance therefore mixes MRT access with these other characteristics. The UCI Real Estate Valuation data (414 sales in Sindian District, New Taipei City, August 2012 to July 2013) record **price per unit area** (NT\$10,000 per ping) but not floor area or total price, so the whole analysis is about unit-area price.

> *After controlling for house age, transaction date, the number of convenience stores and location (latitude and longitude), is distance to the nearest MRT station still associated with unit-area price, and how large is the association?*

With $\beta_1$ the coefficient on $\ln(\text{distance})$ in the final model M5, the research question is the two-sided test
$$
H_0:\ \beta_1 = 0 \qquad \text{versus} \qquad H_A:\ \beta_1 \neq 0, \qquad \alpha = 0.05 .
$$
We also test whether the model as a whole is informative (overall F-test) and whether each group of controls belongs in it (partial F-tests).

# 2. Statistical Model

M5 is the model selected in Appendix A. We fit it by OLS on the 331 training transactions:
$$
\begin{aligned}
\ln P_i = {}& \beta_0 + \beta_1 \ln D_i + \beta_2 A_i + \beta_3 A_i^2 + \beta_4 T_i \\
&+ \beta_5 S_i + \beta_6 L_i + \beta_7 G_i + \varepsilon_i, \qquad i = 1,\dots,331,
\end{aligned}
\tag{1}
$$
where $P$ is unit price, $D$ distance to the nearest MRT station (m), $A$ house age centered at its training mean of 17.6266 years, $T$ transaction date (decimal years), $S$ the number of convenience stores, and $L$, $G$ latitude and longitude. The choice of terms follows Appendices A and B:

1. **Log price** removes the heteroskedasticity of the raw-price model (Breusch–Pagan $p = 0.002 \to 0.525$).
2. **Log distance** captures the steep fall in price within the first kilometre, and it makes $\beta_1$ an elasticity.
3. **Age²** captures a decline that levels off after about 25–30 years. Centering age reduces its VIFs from about 16 to below 1.5 without changing the fit.
4. **No interactions**: all six candidates were non-significant ($p = 0.13$–$0.69$).

The fit gives $R^2 = 0.736$, adjusted $R^2 = 0.730$ and $\hat\sigma = 0.2015$ on 323 degrees of freedom. Appendix B supports linearity and constant variance, but the residuals are heavy-tailed (kurtosis 15.6) and mildly clustered in space. We therefore report each key test with both classical and **HC3 heteroskedasticity-robust** standard errors, and we check the distance coefficient with spatial HAC errors.

# 3. Statistical Inference

All tests use $323$ residual df, with critical values $t_{0.975,323} = 1.967$ and $F_{0.95}(q,323)$. A partial F-test compares a reduced model (R) with M5 (F):
$$
F = \frac{(\text{RSS}_R - \text{RSS}_F)/q}{\text{RSS}_F/323}, \qquad \text{RSS}_F/323 = 13.11607/323 = 0.040607 . \tag{2}
$$

## 3.1 Overall F-test

$H_0: \beta_1 = \cdots = \beta_7 = 0$. The intercept-only model has RSS 49.66795, so
$$
F = \frac{(49.66795 - 13.11607)/7}{0.040607} = 128.59, \qquad p = 1.95\times10^{-89}
$$
(HC3 Wald $F = 120.54$). We reject $H_0$: the predictors jointly explain 73.6% of the variation in log unit price.

## 3.2 t-test and partial F-test for MRT distance

The estimate is $\hat\beta_1 = -0.143646$, with SE 0.017575 (OLS) and 0.015491 (HC3):
$$
\begin{aligned}
t_{\text{OLS}} &= \frac{-0.143646}{0.017575} = -8.17, &\qquad p &= 6.9\times10^{-15},\\[3pt]
t_{\text{HC3}} &= \frac{-0.143646}{0.015491} = -9.27, &\qquad p &= 2.7\times10^{-18}.
\end{aligned}
$$
Both $|t|$ values far exceed 1.967, so we reject $H_0$. The same hypothesis as a partial F-test compares M5 with the model that drops $\ln D$ (RSS 15.82874):
$$
F = \frac{(15.82874 - 13.11607)/1}{0.040607} = 66.80 = (-8.17)^2, \qquad p = 6.9\times10^{-15}.
$$
Dropping distance lowers adjusted $R^2$ from 0.730 to 0.675. **Distance remains significant after all the controls.**

## 3.3 Confidence interval for $\beta_1$

$$
\begin{aligned}
\text{OLS:}&\quad -0.143646 \pm 1.967\times0.017575 = [-0.1782,\ -0.1091],\\
\text{HC3:}&\quad -0.143646 \pm 1.967\times0.015491 = [-0.1741,\ -0.1132].
\end{aligned}
$$
Multiplying distance by $k$ changes the fitted unit price by $100(k^{\hat\beta_1}-1)\%$. For a 10% increase, $100(1.10^{-0.1436}-1) = -1.36\%$. Transforming the interval endpoints in the same way gives the CIs in Table 1.

: Table 1. Estimated difference in unit price for given changes in distance

| Change in distance | Estimate | 95% CI (HC3) | Fitted price at typical values* |
|---|---:|---|---|
| 10% farther | −1.36% | [−1.65%, −1.07%] | — |
| Twice as far | −9.48% | [−11.37%, −7.54%] | — |
| 300 m → 1,000 m | −15.88% | [−18.91%, −12.74%] | 37.8 → 31.8 |

\*NT\$10,000 per ping, for a home of mean age sold in early 2013 with four nearby stores, at the mean coordinates.

![Figure 1. (a) Fitted unit price against MRT distance, other predictors at typical values, with 95% confidence band. (b) M5 coefficients per one-SD change in each predictor, with 95% CIs.](inference_output/figure11_inference.png){width=78%}

Without controls the elasticity is $-0.265$. Adding store count and, above all, latitude and longitude roughly halves it, because stations lie mostly in the higher-priced northern part of the district. The adjusted estimate is stable across sensitivity checks. Spatial HAC intervals (0.5–2 km bandwidths) and the fit without the two most influential sales all lie between $-0.180$ and $-0.107$.

## 3.4 Tests for the control variables

: Table 2. Partial F-tests against M5 (RSS$_F$ = 13.11607, df = 323)

| $H_0$ | $q$ | RSS$_R$ | $F$ | $p$ | HC3 $F$ |
|---|---:|---:|---:|---:|---:|
| Age: $\beta_2=\beta_3=0$ | 2 | 15.22394 | 25.95 | $3.5\times10^{-11}$ | 40.90 |
| Curvature: $\beta_3=0$ | 1 | 13.90323 | 19.38 | $1.5\times10^{-5}$ | 18.57 |
| Date: $\beta_4=0$ | 1 | 13.91453 | 19.66 | $1.3\times10^{-5}$ | 20.60 |
| Stores: $\beta_5=0$ | 1 | 13.30476 | 4.65 | 0.032 | 5.36 |
| Location: $\beta_6=\beta_7=0$ | 2 | 17.36037 | 52.26 | $2.2\times10^{-20}$ | 35.35 |
| All controls: $\beta_2=\cdots=\beta_7=0$ | 6 | 20.57330 | 30.61 | $4.8\times10^{-29}$ | 33.43 |

Every null hypothesis is rejected at 5% under both classical and HC3 tests. Store count is the weakest term and would not survive a Bonferroni correction across these six tests. We keep it because the research question asks for the distance effect net of stores.

## 3.5 Coefficient estimates

: Table 3. M5 estimates with HC3 standard errors (classical results lead to the same conclusions)

| Term | Estimate | HC3 SE | $t$ | $p$ | 95% CI |
|---|---:|---:|---:|---:|---|
| Intercept | −1002.40 | 119.60 | −8.38 | $<0.001$ | [−1237.70, −767.10] |
| $\ln D$ | −0.14365 | 0.01549 | −9.27 | $<0.001$ | [−0.17412, −0.11317] |
| $A$ (centered) | −0.007635 | 0.000904 | −8.45 | $<0.001$ | [−0.009413, −0.005857] |
| $A^2$ | 0.000413 | 0.000096 | 4.31 | $<0.001$ | [0.000224, 0.000601] |
| $T$ | 0.17637 | 0.03886 | 4.54 | $<0.001$ | [0.09992, 0.25282] |
| $S$ | 0.01165 | 0.00503 | 2.32 | 0.021 | [0.00175, 0.02155] |
| $L$ | 9.26494 | 1.43790 | 6.44 | $<0.001$ | [6.43610, 12.09377] |
| $G$ | 3.45906 | 0.83661 | 4.13 | $<0.001$ | [1.81318, 5.10495] |

# 4. Interpretation of the Coefficients

Each statement compares two sales that differ in one predictor only. Because the response is in logs, the effects are percentage differences in unit price.

* **Distance** ($-0.144$). A home 10% farther from its station sells for 1.36% less per ping, and one twice as far for 9.5% less (HC3 CI: 7.5% to 11.4%). This is the MRT premium over and above stores, age, date and location.
* **Age** ($-0.0076$, $+0.00041$). At the mean age of 17.6 years, one more year lowers the price by 0.76%. The decline is steeper for new buildings (about 2.2% per year) and stops at about 26.9 years (95% CI: 23.1 to 30.7). A 20-year-old home sells for about 24% less than a new one. The slight rise after 30 years rests on few sales.
* **Date** ($0.176$ per year). Prices rose about 1.5% per month, roughly 19% over the sample year. This describes the market in 2012–13 and should not be read as a long-run trend.
* **Stores** ($0.0117$). Each extra store is associated with a 1.2% higher price (HC3 CI: 0.2% to 2.2%), which is the least precise effect in the model.
* **Latitude and longitude** ($9.26$, $3.46$ per degree). A move of 0.01° north (about 1.1 km) raises the price by 9.7%, and 0.01° east (about 1.0 km) by 3.5%, towards central Taipei. Latitude has the largest partial $R^2$ (0.19).
* **Intercept**. This is the fitted log price at year 0 and coordinates (0°, 0°). It lies far outside the data and has no practical meaning.

# 5. Conclusion and Limitations

Holding age, date, store count and location fixed, sales farther from an MRT station still have lower unit prices. The elasticity is $-0.144$ (95% CI $-0.178$ to $-0.109$), so doubling the distance lowers the unit price by about 9.5%. About half of the raw distance gradient is explained by location and nearby shops, and the remaining half holds under robust and spatial standard errors and after removing influential sales.

The estimate is an adjusted association rather than a causal effect. Building quality, floor level or school catchment are not recorded and may be correlated with distance. Because floor area is missing, the results apply to price per ping, not total price. The linear latitude–longitude terms control for location only coarsely, the p-values are approximate given the heavy-tailed and spatially clustered residuals, and the data cover one district over one year. Finally, the model was selected on the same training data, so the 83 held-out sales are needed for an independent check.
