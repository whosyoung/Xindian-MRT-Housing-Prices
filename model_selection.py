import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.model_selection import KFold

os.makedirs("model_selection_output", exist_ok=True)

# Part 2: Model Selection, training set only
train = pd.read_csv("train_data.csv")
train["log_distance"] = np.log(train["distance"])
train["log_price"] = np.log(train["price"])
n = len(train)

cov = "age + date + stores + latitude + longitude"
formulas = {
    "M0": "price ~ distance",
    "M1": "price ~ distance + " + cov,
    "M2": "price ~ log_distance + " + cov,
    "M3": "price ~ log_distance + I(age**2) + " + cov,
    "M4": "log_price ~ log_distance + " + cov,
    "M5": "log_price ~ log_distance + I(age**2) + " + cov,
}
log_response = {"M0": False, "M1": False, "M2": False, "M3": False, "M4": True, "M5": True}
fits = {k: smf.ols(f, train).fit() for k, f in formulas.items()}


# 5-fold CV MSE on the original price scale (log models back-transformed with smearing)
def cv_mse(formula, is_log):
    errors = []
    for tr_idx, va_idx in KFold(5, shuffle=True, random_state=42).split(train):
        tr = train.iloc[tr_idx]
        va = train.iloc[va_idx]
        m = smf.ols(formula, tr).fit()
        pred = m.predict(va)
        if is_log:
            pred = np.exp(pred) * np.mean(np.exp(m.resid))
        errors.append(np.mean((va["price"] - pred) ** 2))
    return np.mean(errors)


# Cp uses the largest model on the same response scale (M3 for price, M5 for log price)
rows = []
for k, m in fits.items():
    p = int(m.df_model) + 1
    mse_full = fits["M5"].mse_resid if log_response[k] else fits["M3"].mse_resid
    rows.append({
        "model": k,
        "formula": formulas[k],
        "p": p,
        "R2": m.rsquared,
        "adj_R2": m.rsquared_adj,
        "AIC": m.aic,
        "BIC": m.bic,
        "Cp": m.ssr / mse_full - (n - 2 * p),
        "CV_MSE": cv_mse(formulas[k], log_response[k]),
    })
comp = pd.DataFrame(rows)
comp.round(4).to_csv("model_selection_output/table_model_comparison.csv", index=False)
print(comp.drop(columns="formula").round(3).to_string(index=False))

# Partial F-tests
print("\nM0 vs M1 (add covariates)")
print(sm.stats.anova_lm(fits["M0"], fits["M1"]))
print("\nM2 vs M3 (add age^2)")
print(sm.stats.anova_lm(fits["M2"], fits["M3"]))
print("\nM4 vs M5 (add age^2, log scale)")
print(sm.stats.anova_lm(fits["M4"], fits["M5"]))

# Interactions added one at a time to M5
inter_rows = []
for term in ["log_distance:age", "log_distance:stores", "log_distance:date",
             "log_distance:latitude", "log_distance:longitude", "age:stores"]:
    m = smf.ols(formulas["M5"] + " + " + term, train).fit()
    a = sm.stats.anova_lm(fits["M5"], m)
    inter_rows.append({"term": term, "F": a["F"][1], "p_value": a["Pr(>F)"][1],
                       "adj_R2": m.rsquared_adj, "AIC": m.aic, "BIC": m.bic})
inter = pd.DataFrame(inter_rows)
inter.round(4).to_csv("model_selection_output/table_interactions.csv", index=False)
print("\nM5: adj_R2 = %.4f, AIC = %.2f, BIC = %.2f" % (fits["M5"].rsquared_adj, fits["M5"].aic, fits["M5"].bic))
print(inter.round(4).to_string(index=False))

# Drop each covariate from M5 once (log_distance always kept)
drop_rows = []
for term in ["I(age**2)", "date", "stores", "latitude", "longitude"]:
    rest = [t for t in ["log_distance", "I(age**2)", "age", "date", "stores", "latitude", "longitude"] if t != term]
    m = smf.ols("log_price ~ " + " + ".join(rest), train).fit()
    drop_rows.append({"dropped": term, "adj_R2": m.rsquared_adj, "AIC": m.aic, "BIC": m.bic})
drop = pd.DataFrame(drop_rows)
drop.round(4).to_csv("model_selection_output/table_drop_one.csv", index=False)
print("\nDrop one term from M5")
print(drop.round(3).to_string(index=False))

# Figure 5: price vs raw and log distance
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(train["distance"], train["price"], s=12, alpha=0.6)
lw = sm.nonparametric.lowess(train["price"], train["distance"], frac=0.4)
ax[0].plot(lw[:, 0], lw[:, 1], color="red", lw=2)
ax[0].set_xlabel("Distance to nearest MRT (m)")
ax[0].set_ylabel("Unit price (NT$10,000 per ping)")
ax[0].set_title("Raw distance")
ax[1].scatter(train["log_distance"], train["price"], s=12, alpha=0.6)
lw = sm.nonparametric.lowess(train["price"], train["log_distance"], frac=0.4)
ax[1].plot(lw[:, 0], lw[:, 1], color="red", lw=2)
ax[1].set_xlabel("log(distance)")
ax[1].set_ylabel("Unit price (NT$10,000 per ping)")
ax[1].set_title("Log distance")
fig.suptitle("Figure 5. Unit price against raw and log MRT distance (red: LOWESS)")
fig.tight_layout()
fig.savefig("model_selection_output/figure5_distance_vs_logdistance.png", dpi=300, bbox_inches="tight")

# Figure 6: partial residuals for age from M4
pr = fits["M4"].resid + fits["M4"].params["age"] * train["age"]
lw = sm.nonparametric.lowess(pr, train["age"], frac=0.4)
plt.figure(figsize=(6, 4))
plt.scatter(train["age"], pr, s=12, alpha=0.6)
plt.plot(lw[:, 0], lw[:, 1], color="red", lw=2)
plt.xlabel("House age (years)")
plt.ylabel("Partial residual, log(price)")
plt.title("Figure 6. Partial residuals for house age (M4)")
plt.savefig("model_selection_output/figure6_age_partial_residual.png", dpi=300, bbox_inches="tight")

# Figure 7: Box-Cox profile log-likelihood, X from M3
X = fits["M3"].model.exog
y = train["price"].values
gm = np.exp(np.mean(np.log(y)))
lams = np.linspace(-0.5, 1.5, 200)
llf = np.array([-n / 2 * np.log(sm.OLS((y ** l - 1) / (l * gm ** (l - 1)), X).fit().ssr / n) for l in lams])
lam_hat = lams[np.argmax(llf)]
ci = lams[llf >= llf.max() - stats.chi2.ppf(0.95, 1) / 2]
print("\nBox-Cox lambda = %.2f, 95%% CI = [%.2f, %.2f]" % (lam_hat, ci.min(), ci.max()))
plt.figure(figsize=(6, 4))
plt.plot(lams, llf)
plt.axvline(lam_hat, color="red", ls="--", label="lambda hat = %.2f" % lam_hat)
plt.axvspan(ci.min(), ci.max(), color="red", alpha=0.1, label="95% CI")
plt.xlabel("lambda")
plt.ylabel("Profile log-likelihood")
plt.title("Figure 7. Box-Cox profile for the response")
plt.legend()
plt.savefig("model_selection_output/figure7_boxcox.png", dpi=300, bbox_inches="tight")

# Figure 8: residuals vs fitted, M3 vs M5
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(fits["M3"].fittedvalues, fits["M3"].get_influence().resid_studentized_internal, s=12, alpha=0.6)
ax[0].axhline(0, color="red")
ax[0].set_xlabel("Fitted values")
ax[0].set_ylabel("Studentized residuals")
ax[0].set_title("M3: response = price")
ax[1].scatter(fits["M5"].fittedvalues, fits["M5"].get_influence().resid_studentized_internal, s=12, alpha=0.6)
ax[1].axhline(0, color="red")
ax[1].set_xlabel("Fitted values")
ax[1].set_ylabel("Studentized residuals")
ax[1].set_title("M5: response = log(price)")
fig.suptitle("Figure 8. Residuals against fitted values")
fig.tight_layout()
fig.savefig("model_selection_output/figure8_residuals_raw_vs_log.png", dpi=300, bbox_inches="tight")

print("\nBreusch-Pagan M3: p = %.4f" % sm.stats.diagnostic.het_breuschpagan(fits["M3"].resid, fits["M3"].model.exog)[1])
print("Breusch-Pagan M5: p = %.4f" % sm.stats.diagnostic.het_breuschpagan(fits["M5"].resid, fits["M5"].model.exog)[1])

# Alternative suggested by Box-Cox: sqrt(price)
train["sqrt_price"] = np.sqrt(train["price"])
sqrt_formula = "sqrt_price ~ log_distance + I(age**2) + " + cov
m_sqrt = smf.ols(sqrt_formula, train).fit()
errors = []
for tr_idx, va_idx in KFold(5, shuffle=True, random_state=42).split(train):
    m = smf.ols(sqrt_formula, train.iloc[tr_idx]).fit()
    pred = m.predict(train.iloc[va_idx]) ** 2 + m.mse_resid
    errors.append(np.mean((train["price"].iloc[va_idx] - pred) ** 2))
print("\nsqrt(price) model: adj_R2 = %.4f, CV_MSE = %.2f, Breusch-Pagan p = %.4f"
      % (m_sqrt.rsquared_adj, np.mean(errors), sm.stats.diagnostic.het_breuschpagan(m_sqrt.resid, m_sqrt.model.exog)[1]))

# Selected model: M5
with open("model_selection_output/final_model_summary.txt", "w") as f:
    f.write("Selected model: " + formulas["M5"] + "\n\n")
    f.write(fits["M5"].summary().as_text())
print(fits["M5"].summary())
