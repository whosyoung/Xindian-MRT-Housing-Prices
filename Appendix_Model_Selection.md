# Appendix A. Model Selection

All model selection was carried out on the training set only (n = 331, 80% split with `random_state = 42`). The test set (n = 83) was held out for model validation. Because our research question concerns MRT distance, distance was kept in every candidate model, and selection focused on its functional form, the response transformation, the other covariates, and possible interactions.

## A.1 Candidate models

| Model | Response | Predictors | p | Adj. R² | AIC | BIC | Cp | 5-fold CV MSE* |
|---|---|---|---|---|---|---|---|---|
| M0 | price | distance | 2 | 0.484 | 2421.0 | 2428.6 | 234.0 | 87.74 |
| M1 | price | distance + age + date + stores + lat + lon | 7 | 0.605 | 2337.4 | 2364.0 | 105.9 | 67.67 |
| M2 | price | log(distance) + covariates | 7 | 0.675 | 2272.5 | 2299.2 | 30.6 | 55.54 |
| M3 | price | log(distance) + age² + covariates | 8 | 0.697 | 2250.2 | 2280.7 | 8.0 | 51.88 |
| M4 | log(price) | log(distance) + covariates | 7 | 0.715 | −95.9 | −69.3 | 25.4 | 55.45 |
| **M5** | **log(price)** | **log(distance) + age² + covariates** | **8** | **0.730** | **−113.2** | **−82.8** | **8.0** | **51.07** |

\*CV MSE is computed on the original price scale (log models back-transformed with Duan's smearing estimator), so all six models can be compared. AIC, BIC and Cp are comparable only among models with the same response.

**Covariates (M0 → M1).** Adding house age, transaction date, convenience stores, latitude and longitude improves the fit substantially (partial F = 21.17 on 5 df, p < 0.001). This agrees with the EDA, which showed that store counts, house age and location all differ across distance groups.

**Distance: raw versus log (M1 → M2).** Figure 5 shows that price falls steeply over the first kilometre and then levels off. Against log(distance) the relationship is close to linear. Replacing distance with log(distance) raises adjusted R² from 0.605 to 0.675, lowers AIC by 65 and CV MSE from 67.7 to 55.5. Yeh and Hsu (2018) also used a log specification for distance.

**House age: quadratic term (M2 → M3, M4 → M5).** The partial residual plot for age (Figure 6) is convex rather than linear. Prices fall over roughly the first 25–30 years and then level off, with a slight rise for the oldest buildings. Adding age² is significant on both response scales (F = 24.61, p < 0.001 for price; F = 19.38, p < 0.001 for log(price)), and age is kept for hierarchy.

## A.2 Transformation of the response

Residuals from M3 fan out as fitted values increase (Figure 8, left), and the Breusch–Pagan test rejects constant variance (p = 0.002). The Box–Cox profile (Figure 7) gives λ̂ = 0.44 with 95% CI [0.28, 0.62], so λ = 1 (no transformation) is rejected and a concave transformation is indicated.

We compared log(price) with √price. Both remove the heteroscedasticity (Breusch–Pagan p = 0.53 for log, 0.20 for √price) and predict almost equally well (CV MSE 51.07 vs 50.56). We chose **log(price)** because, with log(distance), the slope is an elasticity: the percentage change in price for a 1% change in distance. This is much easier to interpret for our research question than a coefficient on the √price scale. The Box–Cox interval does not include 0, so this choice trades a small loss in optimality for interpretability.

## A.3 Interactions

Each interaction was added to M5 one at a time and tested with a partial F-test:

| Added term | F | p-value | Adj. R² | BIC |
|---|---|---|---|---|
| log(distance) × age | 0.63 | 0.427 | 0.730 | −77.7 |
| log(distance) × stores | 1.68 | 0.196 | 0.731 | −78.7 |
| log(distance) × date | 0.22 | 0.639 | 0.730 | −77.2 |
| log(distance) × latitude | 2.28 | 0.132 | 0.731 | −79.3 |
| log(distance) × longitude | 0.16 | 0.687 | 0.730 | −77.2 |
| age × stores | 0.16 | 0.687 | 0.730 | −77.2 |

None is significant at the 5% level, and each one increases BIC relative to M5 (−82.8). We therefore kept an additive model, so the distance effect does not depend on house age, store count or location.

## A.4 Covariate selection

Starting from M5, we dropped each covariate in turn (log(distance) always kept):

| Dropped | Adj. R² | AIC | BIC |
|---|---|---|---|
| age² | 0.715 | −95.9 | −69.3 |
| date | 0.715 | −95.7 | −69.0 |
| stores | 0.727 | −110.5 | −83.9 |
| latitude | 0.667 | −44.3 | −17.7 |
| longitude | 0.721 | −102.8 | −76.2 |

Dropping latitude, longitude, date or age² clearly worsens all three criteria. Dropping stores lowers BIC slightly (−83.9 vs −82.8) but lowers adjusted R² and raises AIC, and stores is significant in M5 (p = 0.032). Since our research question asks for the distance association *after adjusting for* the number of convenience stores, we keep it.

## A.5 Selected model

$$
\log(\text{price}) = \beta_0 + \beta_1 \log(\text{distance}) + \beta_2\,\text{age} + \beta_3\,\text{age}^2 + \beta_4\,\text{date} + \beta_5\,\text{stores} + \beta_6\,\text{latitude} + \beta_7\,\text{longitude} + \varepsilon
$$

On the training set this model has adjusted R² = 0.730, and the estimated coefficient on log(distance) is −0.144 (SE 0.018). The full output is in `model_selection_output/final_model_summary.txt`.

**Notes for Part 3 (diagnostics).** The residuals are heavy-tailed (kurtosis ≈ 15.6), which points to a few outlying transactions to examine with studentized residuals and Cook's distance. The large condition number (2.6 × 10⁷) partly comes from the scale of date, latitude and longitude; VIFs should be checked, especially for log(distance), stores, latitude and longitude, which are related geographically.
