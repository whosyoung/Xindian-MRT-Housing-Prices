# MRT Access and House Prices

*Research Question, Statistical Model and Statistical Inference*

# 1. Research Question

Homes close to an MRT station are generally expected to sell for more, but they also tend to be in different parts of the district and to have more shops nearby. A raw comparison by distance therefore mixes MRT access with these other characteristics. The UCI Real Estate Valuation data (414 sales in Sindian District, New Taipei City, August 2012 to July 2013) record **price per unit area** (NT\$10,000 per ping) but not floor area or total price, so the whole analysis is about unit-area price.

> *After controlling for house age, transaction date, the number of convenience stores and location (latitude and longitude), is distance to the nearest MRT station still associated with unit-area price, and how large is the association?*

With $`\beta_1`$ the coefficient on $`\ln(\text{distance})`$ in the final model M5, the research question is the two-sided test

```math
H_0:\ \beta_1 = 0 \qquad \text{versus} \qquad H_A:\ \beta_1 \neq 0, \qquad \alpha = 0.05 .
```

We also test whether the model as a whole is informative (overall F-test) and whether each group of controls belongs in it (partial F-tests).

# 2. Statistical Model

M5 is the model selected in Appendix A. We fit it by OLS on the 331 training transactions:

```math
\begin{aligned}
\ln P_i = {}& \beta_0 + \beta_1 \ln D_i + \beta_2 A_i + \beta_3 A_i^2 + \beta_4 T_i \\
&+ \beta_5 S_i + \beta_6 L_i + \beta_7 G_i + \varepsilon_i, \qquad i = 1,\dots,331,
\end{aligned} \qquad (1)
```

where $`P`$ is unit price, $`D`$ distance to the nearest MRT station (m), $`A`$ house age centered at its training mean of 17.6266 years, $`T`$ transaction date (decimal years), $`S`$ the number of convenience stores, and $`L`$, $`G`$ latitude and longitude. The choice of terms follows Appendices A and B:

1. **Log price.** After logging unit price, the Breusch–Pagan p-value increased from 0.002 to 0.525, suggesting that the residual variance became more uniform.
2. **Log distance** captures the steep fall in price within the first kilometre, and it makes $`\beta_1`$ an elasticity.
3. **Age²** captures a decline that levels off after about 25–30 years. Centering age reduces its VIFs from about 16 to below 1.5 without changing the fit.
4. **No interactions**: all six candidates were non-significant ($`p = 0.13`$–$`0.69`$).

The fit gives $`R^2 = 0.736`$, adjusted $`R^2 = 0.730`$ and $`\hat\sigma = 0.2015`$ on 323 degrees of freedom. Appendix B supports linearity and constant variance, but the residuals are heavy-tailed (kurtosis 15.6) and mildly clustered in space. We therefore report each key test with both classical and **HC3 heteroskedasticity-robust** standard errors, and we check the distance coefficient with spatial HAC errors.

# 3. Statistical Inference

All tests use $`323`$ residual df, with critical values $`t_{0.975,323} = 1.967`$ and $`F_{0.95}(q,323)`$. A partial F-test compares a reduced model (R) with M5 (F):

```math
F = \frac{(\text{RSS}_R - \text{RSS}_F)/q}{\text{RSS}_F/323}, \qquad \text{RSS}_F/323 = 13.11607/323 = 0.040607 . \qquad (2)
```

The robust counterpart is the HC3 Wald statistic $`F_{\text{HC3}} = \hat{\mathbf b}^{\top}\hat{\mathbf V}_{\text{HC3}}^{-1}\hat{\mathbf b}/q`$, compared with an approximate $`F(q,323)`$ reference distribution.

## 3.1 Overall F-test

$`H_0: \beta_1 = \cdots = \beta_7 = 0`$ against $`H_A`$: at least one of the seven slopes is non-zero. The intercept-only model has RSS 49.66795, so

```math
\begin{aligned}
F &= \frac{(49.66795 - 13.11607)/7}{0.040607} = 128.59, &\qquad p &= 1.95\times10^{-89},\\
F_{\text{HC3}}(7,323) &= 120.54, &\qquad p &= 3.78\times10^{-86}.
\end{aligned}
```

Both tests reject $`H_0`$, so the predictors are jointly significant. Separately, the model accounts for $`R^2 = 0.736`$ of the in-sample variation in log unit price.

## 3.2 t-test and partial F-test for MRT distance

The estimate is $`\hat\beta_1 = -0.143646`$, with SE 0.017575 (OLS) and 0.015491 (HC3):

```math
\begin{aligned}
t_{\text{OLS}} &= \frac{-0.143646}{0.017575} = -8.17, &\qquad p &= 6.9\times10^{-15},\\
t_{\text{HC3}} &= \frac{-0.143646}{0.015491} = -9.27, &\qquad p &= 2.7\times10^{-18}.
\end{aligned}
```

Both $`|t|`$ values far exceed 1.967, so we reject $`H_0`$. As a partial F-test, M5 is compared with the model that drops $`\ln D`$ (RSS 15.82874):

```math
\begin{aligned}
F_{\text{OLS}} &= \frac{(15.82874 - 13.11607)/1}{0.040607} = t_{\text{OLS}}^2 \approx 66.80, &\qquad p &= 6.9\times10^{-15},\\
F_{\text{HC3}}(1,323) &= t_{\text{HC3}}^2 \approx 85.98, &\qquad p &= 2.67\times10^{-18}.
\end{aligned}
```

Each t-test and partial F-test pair tests the same restriction $`\beta_1 = 0`$, so with the same standard errors their p-values are identical. Dropping distance lowers adjusted $`R^2`$ from 0.730 to 0.675. **Distance remains significant after all the controls.**

## 3.3 Confidence interval for $`\beta_1`$

```math
\begin{aligned}
\text{OLS:}&\quad -0.143646 \pm 1.967\times0.017575 = [-0.1782,\ -0.1091],\\
\text{HC3:}&\quad -0.143646 \pm 1.967\times0.015491 = [-0.1741,\ -0.1132].
\end{aligned}
```

We use the HC3 interval in what follows. Multiplying distance by $`k`$ changes the fitted unit price by $`100(k^{\hat\beta_1}-1)\%`$. For a 10% increase, $`100(1.10^{-0.1436}-1) = -1.36\%`$. Applying the same transformation to the interval endpoints gives the CIs in Table 1.

**Table 1.** Model-based difference in fitted unit price by distance

| Change in distance | Estimate | 95% HC3 CI | Fitted unit price* |
|---|---:|---|---|
| 10% farther | −1.36% | [−1.65%, −1.07%] | — |
| Twice as far | −9.48% | [−11.37%, −7.54%] | — |
| 300 m → 1,000 m | −15.88% | [−18.91%, −12.74%] | 37.8 → 31.8 |

\*NT\$10,000 per ping, at mean age (17.6 years), date 2013.167, four stores and mean coordinates; back-transformed as $`\exp(\widehat{\ln P})\times1.0192`$ (Duan smearing factor from the training residuals).

The estimated distance elasticity changed from $`-0.265`$ in the unadjusted model to $`-0.144`$ after adjustment. After excluding the two most influential transactions, the MRT-distance coefficient was $`-0.1469`$ (95% HC3 CI $`[-0.1769, -0.1168]`$). The spatial HAC interval at a 1 km bandwidth was $`[-0.1757, -0.1116]`$, and the intervals at 0.5 and 2 km also excluded zero.

## 3.4 Tests for the control variables

**Table 2.** Partial F-tests against M5 (RSS$`_F`$ = 13.11607, df = 323)

| $`H_0`$ | $`q`$ | RSS$`_R`$ | $`F`$ | Classical $`p`$ | HC3 $`F`$ | HC3 $`p`$ |
|---|---:|---:|---:|---:|---:|---:|
| Age: $`\beta_2=\beta_3=0`$ | 2 | 15.22394 | 25.95 | $`3.5\times10^{-11}`$ | 40.90 | $`1.5\times10^{-16}`$ |
| Curvature: $`\beta_3=0`$ | 1 | 13.90323 | 19.38 | $`1.5\times10^{-5}`$ | 18.57 | $`2.2\times10^{-5}`$ |
| Date: $`\beta_4=0`$ | 1 | 13.91453 | 19.66 | $`1.3\times10^{-5}`$ | 20.60 | $`8.0\times10^{-6}`$ |
| Stores: $`\beta_5=0`$ | 1 | 13.30476 | 4.65 | 0.0319 | 5.36 | 0.0212 |
| Location: $`\beta_6=\beta_7=0`$ | 2 | 17.36037 | 52.26 | $`2.2\times10^{-20}`$ | 35.35 | $`1.3\times10^{-14}`$ |
| All controls: $`\beta_2=\cdots=\beta_7=0`$ | 6 | 20.57330 | 30.61 | $`4.8\times10^{-29}`$ | 33.43 | $`2.6\times10^{-31}`$ |

Every null hypothesis is rejected at 5% by both the classical and the HC3 test. Store count is the weakest term and would not survive a Bonferroni correction across these six tests. We keep it because the research question asks for the distance association net of stores.

## 3.5 Coefficient estimates

**Table 3.** M5 estimates with HC3 standard errors

| Term | Estimate | HC3 SE | $`t`$ | $`p`$ | 95% HC3 CI |
|---|---:|---:|---:|---:|---|
| Intercept | −1002.40 | 119.60 | −8.38 | $`<0.001`$ | [−1237.70, −767.10] |
| $`\ln D`$ | −0.14365 | 0.01549 | −9.27 | $`<0.001`$ | [−0.17412, −0.11317] |
| $`A`$ (centered) | −0.007635 | 0.000904 | −8.45 | $`<0.001`$ | [−0.009413, −0.005857] |
| $`A^2`$ | 0.000413 | 0.000096 | 4.31 | $`<0.001`$ | [0.000224, 0.000601] |
| $`T`$ | 0.17637 | 0.03886 | 4.54 | $`<0.001`$ | [0.09992, 0.25282] |
| $`S`$ | 0.01165 | 0.00503 | 2.32 | 0.021 | [0.00175, 0.02155] |
| $`L`$ | 9.26494 | 1.43790 | 6.44 | $`<0.001`$ | [6.43610, 12.09377] |
| $`G`$ | 3.45906 | 0.83661 | 4.13 | $`<0.001`$ | [1.81318, 5.10495] |

<img src="inference_output/figure11_inference.png" width="56%">

Figure 1. (a) Fitted unit price against MRT distance, other predictors at the values in Table 1. The band is the 95% confidence interval for the fitted mean, back-transformed in the same way; it is not a prediction interval for individual sales. (b) M5 coefficients per one-SD change in each predictor, with 95% CIs.

# 4. Interpretation of the Coefficients

Each estimate is a model-based comparison with the other predictors held fixed. Because the response is in logs, the effects are percentage differences in fitted unit price. All intervals are 95% HC3 intervals.

* **Distance** ($`-0.144`$). A 10% greater distance is associated with a 1.36% lower fitted unit price, and twice the distance with a 9.48% lower fitted unit price (CI for the decrease: 7.54% to 11.37%).
* **Age** ($`-0.0076`$, $`+0.00041`$). $`\hat\beta_2`$ is the local slope at the mean age of 17.6 years ($`-0.76\%`$ per year). Moving from the mean age to one year older changes $`A`$ from 0 to 1 and $`A^2`$ from 0 to 1, so the fitted log price changes by $`\hat\beta_2 + \hat\beta_3`$, a difference of $`-0.72\%`$ (CI: $`[-0.89\%, -0.54\%]`$). The fitted price curve reaches its minimum at 26.9 years (delta-method CI: 22.4 to 31.4 years). A 20-year-old home is associated with a 24% lower fitted unit price than a new one (CI: 19% to 30%). The slight rise after 30 years rests on few sales.
* **Date** ($`0.176`$ per year). One additional month is associated with a 1.48% higher fitted unit price (CI: 0.84% to 2.13%), about 19% over a 12-month period implied by the model. The sample's earliest and latest dates are 11 months apart, which corresponds to about 17.5%.
* **Stores** ($`0.0117`$). Each additional store is associated with a 1.17% higher fitted unit price (CI: 0.18% to 2.18%). The store-count coefficient had the largest individual HC3 p-value among the slope terms ($`p = 0.0212`$).
* **Latitude and longitude** ($`9.26`$, $`3.46`$ per degree). A position 0.01° farther north (about 1.1 km) is associated with a 9.7% higher fitted unit price (CI: 6.6% to 12.9%), and 0.01° farther east (about 1.0 km) with a 3.5% higher one (CI: 1.8% to 5.2%). Latitude has the largest partial $`R^2`$ (0.19).
* **Intercept**. This is the fitted log price at year 0 and coordinates (0°, 0°). It lies far outside the data and has no practical meaning.

# 5. Conclusion and Limitations

After adjusting for house age, transaction date, nearby convenience stores, latitude, and longitude, the estimated MRT-distance elasticity was $`-0.144`$ (95% HC3 CI $`[-0.174, -0.113]`$). Doubling the distance was associated with a 9.48% lower fitted unit sale price (95% HC3 CI for the decrease, 7.54% to 11.37%). This estimate holds under spatial HAC standard errors and after removing influential sales.

These are associations in observational data, not causal effects: unrecorded features such as building quality or floor level may be correlated with distance. The results apply to price per ping, not total price. Location enters only as a linear latitude–longitude surface, the p-values are approximate given the heavy-tailed and spatially clustered residuals, and the data cover one district over one year. The 83 held-out transactions were reserved for out-of-sample prediction assessment.
