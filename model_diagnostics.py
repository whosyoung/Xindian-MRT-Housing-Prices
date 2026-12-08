from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
import statsmodels.formula.api as smf
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "model_diagnostics_output"
CONTROLS = "date + stores + latitude + longitude"
M5 = f"log_price ~ log_distance + age + I(age**2) + {CONTROLS}"
M5_CENTERED = f"log_price ~ log_distance + age_centered + I(age_centered**2) + {CONTROLS}"
DISTANCE_TERM = "log_distance"


def vif_table(original, centered):
    rows = []
    for original_term, centered_term in zip(original.model.exog_names, centered.model.exog_names):
        if original_term == "Intercept":
            continue
        original_vif = variance_inflation_factor(
            original.model.exog, original.model.exog_names.index(original_term)
        )
        centered_vif = variance_inflation_factor(
            centered.model.exog, centered.model.exog_names.index(centered_term)
        )
        rows.append((original_term, original_vif, centered_term, centered_vif))
    return pd.DataFrame(rows, columns=["original_term", "vif_original", "centered_term", "vif_centered"])


def influence_table(train, model):
    n, p = model.model.exog.shape
    influence = model.get_influence()
    table = train[["date", "age", "distance", "stores", "latitude", "longitude", "price"]].copy()
    table.insert(0, "training_row", train.index + 1)
    table["studentized_external"] = influence.resid_studentized_external
    table["leverage"] = influence.hat_matrix_diag
    table["cooks_distance"] = influence.cooks_distance[0]
    table["large_residual"] = table["studentized_external"].abs() > 3
    table["high_leverage"] = table["leverage"] > 2 * p / n
    table["high_cooks_distance"] = table["cooks_distance"] > 4 / n
    return table.sort_values("cooks_distance", ascending=False)


def coefficient_table(train, model, top_two):
    scenarios = [
        ("all_training_rows", []),
        ("omit_first_by_cook", [top_two[0]]),
        ("omit_second_by_cook", [top_two[1]]),
        ("omit_top_two_by_cook", top_two),
    ]
    term = model.model.exog_names.index(DISTANCE_TERM)
    rows = []
    for scenario, excluded in scenarios:
        subset = train.drop(index=[row - 1 for row in excluded])
        fit = smf.ols(M5_CENTERED, subset).fit() if excluded else model
        robust = fit.get_robustcov_results(cov_type="HC3")
        lower, upper = robust.conf_int()[term]
        rows.append({
            "scenario": scenario,
            "excluded_training_rows": ", ".join(map(str, excluded)),
            "n": int(fit.nobs),
            "distance_coefficient": fit.params[DISTANCE_TERM],
            "ols_se": fit.bse[DISTANCE_TERM],
            "hc3_se": robust.bse[term],
            "hc3_ci_lower": lower,
            "hc3_ci_upper": upper,
        })
    return pd.DataFrame(rows)


def neighborhood_checks(train, model):
    # Equirectangular distances are a local approximation suitable for this study area.
    coords = np.deg2rad(train[["latitude", "longitude"]].to_numpy())
    coords[:, 1] *= np.cos(coords[:, 0].mean())
    distance_km = 6371 * cdist(coords, coords)
    neighbor_distance = distance_km.copy()
    np.fill_diagonal(neighbor_distance, np.inf)

    x = model.model.exog
    residuals = model.resid.to_numpy()
    q, _ = np.linalg.qr(x)
    rng = np.random.default_rng(42)
    permuted = np.column_stack([rng.permutation(residuals) for _ in range(999)])
    # Project onto the residual space so each permutation includes the effect of refitting M5.
    simulated = permuted - q @ (q.T @ permuted)
    samples = np.column_stack([residuals, simulated])
    sum_squares = np.square(samples).sum(axis=0)

    rows = []
    for k in (4, 8, 12):
        kth_distance = np.partition(neighbor_distance, k - 1, axis=1)[:, k - 1]
        within = neighbor_distance <= kth_distance[:, None]
        weights = within | within.T
        moran_i = len(train) / weights.sum() * (samples * (weights @ samples)).sum(axis=0) / sum_squares
        p = (1 + np.count_nonzero(moran_i[1:] >= moran_i[0])) / len(moran_i)
        rows.append((k, int(weights.sum()) // 2, moran_i[0], p))
    moran = pd.DataFrame(rows, columns=["k", "neighbor_pairs", "moran_i", "positive_clustering_p"])

    # The row of X+ maps scores back to the distance coefficient in the OLS sandwich.
    term = model.model.exog_names.index(DISTANCE_TERM)
    score = np.linalg.pinv(x)[term] * residuals
    rows = []
    for bandwidth in (0.5, 1.0, 2.0):
        scaled = distance_km / bandwidth
        kernel = np.maximum(1 - scaled, 0) ** 4 * (1 + 4 * scaled)
        se = np.sqrt(score @ kernel @ score)
        estimate = model.params[DISTANCE_TERM]
        margin = stats.norm.ppf(0.975) * se
        rows.append((bandwidth, estimate, se, estimate - margin, estimate + margin))
    spatial = pd.DataFrame(rows, columns=["bandwidth_km", "distance_coefficient", "spatial_hac_se",
                                          "ci_lower", "ci_upper"])
    return moran, spatial


def plot_model_checks(model, influence):
    fitted = model.fittedvalues
    standardized = model.get_influence().resid_studentized_internal
    scale = np.sqrt(np.abs(standardized))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
    residual_ax, qq_ax, scale_ax, cook_ax = axes.flat

    for ax, y, title, label in [
        (residual_ax, standardized, "Residuals vs. fitted", "Internally studentized residual"),
        (scale_ax, scale, "Scale–location", "Square root of |studentized residual|"),
    ]:
        ax.scatter(fitted, y, s=13, alpha=0.55, color="#286b91")
        smooth = lowess(y, fitted, frac=0.5)
        ax.plot(smooth[:, 0], smooth[:, 1], color="#bf502e", label="LOWESS")
        ax.set(title=title, xlabel="Fitted log(unit price)", ylabel=label)
    residual_ax.legend(loc="upper center")
    scale_ax.legend(loc="upper left")
    residual_ax.axhline(0, color="0.4", lw=1, ls="--")

    quantiles, ordered = stats.probplot(standardized, fit=False)
    qq_ax.scatter(quantiles, ordered, s=13, alpha=0.65, color="#286b91")
    qq_ax.plot([quantiles[0], quantiles[-1]], [quantiles[0], quantiles[-1]], color="0.4", ls="--")
    qq_ax.set(title="Normal Q–Q", xlabel="Theoretical standard normal quantile",
              ylabel="Internally studentized residual")
    order = np.argsort(standardized)
    for idx in influence.head(2).index:
        rank = np.flatnonzero(order == idx)[0]
        offset = (5, 4) if quantiles[rank] < 0 else (-25, -11)
        qq_ax.annotate(str(idx + 1), (quantiles[rank], ordered[rank]),
                       xytext=offset, textcoords="offset points")

    rows, cook = influence["training_row"], influence["cooks_distance"]
    cook_ax.vlines(rows, 0, cook, color="#286b91", alpha=0.7, linewidth=0.8)
    cook_ax.axhline(4 / model.nobs, color="#bf502e", ls="--", label="4/n screening line")
    top_rows = influence.head(2).sort_values("training_row")
    for row, offset in zip(top_rows.itertuples(), [(-23, 4), (4, 4)]):
        cook_ax.annotate(str(row.training_row), (row.training_row, row.cooks_distance),
                         xytext=offset, textcoords="offset points")
    cook_ax.set(title="Influence by training row", xlabel="Training row (first observation = 1)",
                ylabel="Cook’s distance", ylim=(0, 1.2 * cook.max()))
    cook_ax.legend(loc="upper right")
    fig.suptitle("Figure 9. Regression diagnostics for M5")
    fig.savefig(OUTPUT / "figure9_m5_diagnostics.png", dpi=300)
    plt.close(fig)


def plot_residuals_by_location_and_time(train, model):
    residuals = model.get_influence().resid_studentized_internal
    fig, (map_ax, time_ax) = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    order = np.argsort(np.abs(residuals))
    points = map_ax.scatter(train.loc[order, "longitude"], train.loc[order, "latitude"],
                            c=residuals[order], vmin=-3, vmax=3, cmap="coolwarm", s=21,
                            alpha=0.8, edgecolors="white", linewidths=0.25)
    map_ax.set(title="Residuals by location", xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    map_ax.set_aspect(1 / np.cos(np.deg2rad(train["latitude"].mean())))
    map_ax.ticklabel_format(useOffset=False)
    fig.colorbar(points, ax=map_ax, label="Studentized residual", extend="both", shrink=0.85)

    dates = train["date"]
    medians = pd.Series(residuals).groupby(dates).median()
    time_ax.scatter(dates, residuals, s=15, alpha=0.45, color="#286b91")
    time_ax.plot(medians.index, medians, color="#bf502e", marker="o", ms=3, label="Date median")
    time_ax.axhline(0, color="0.4", lw=1, ls="--")
    time_ax.set(title="Residuals by transaction date", xlabel="Transaction date (decimal year)",
                ylabel="Studentized residual", xticks=medians.index[::2])
    time_ax.xaxis.set_major_formatter("{x:.2f}")
    time_ax.legend(loc="upper left")
    fig.suptitle("Figure 10. Spatial and temporal residual patterns for M5")
    fig.savefig(OUTPUT / "figure10_m5_spatial_temporal.png", dpi=300)
    plt.close(fig)


def main():
    train = pd.read_csv(ROOT / "data" / "train_data.csv")
    age_mean = train["age"].mean()
    train = train.assign(age_centered=train["age"] - age_mean,
                         log_distance=np.log(train["distance"]), log_price=np.log(train["price"]))
    original = smf.ols(M5, train).fit()
    centered = smf.ols(M5_CENTERED, train).fit()
    influence = influence_table(train, centered)
    top_two = influence["training_row"].head(2).tolist()
    n, p = centered.model.exog.shape
    moran, spatial = neighborhood_checks(train, centered)
    _, jb_p, skew, kurtosis = jarque_bera(centered.resid)
    summary = pd.DataFrame([{
        "n": n,
        "parameters": p,
        "mean_age_training": age_mean,
        "adjusted_r2": centered.rsquared_adj,
        "distance_coefficient": centered.params[DISTANCE_TERM],
        "breusch_pagan_lm_p": het_breuschpagan(centered.resid, centered.model.exog)[1],
        "reset_hc3_f_p": float(linear_reset(centered, power=2, use_f=True, cov_type="HC3").pvalue),
        "jarque_bera_p": jb_p,
        "residual_skewness": skew,
        "residual_kurtosis": kurtosis,
        "cooks_cutoff": 4 / n,
        "leverage_cutoff": 2 * p / n,
        "large_residual_count": int(influence["large_residual"].sum()),
        "high_leverage_count": int(influence["high_leverage"].sum()),
        "high_cooks_distance_count": int(influence["high_cooks_distance"].sum()),
        "unique_coordinate_pairs": len(train.drop_duplicates(["latitude", "longitude"])),
    }])

    OUTPUT.mkdir(exist_ok=True)
    tables = {
        "table_diagnostics_summary": summary,
        "table_vif": vif_table(original, centered),
        "table_influence": influence,
        "table_distance_sensitivity": coefficient_table(train, centered, top_two),
        "table_residual_spatial_autocorrelation": moran,
        "table_distance_spatial_se": spatial,
    }
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False, float_format="%.10g")
    plot_model_checks(centered, influence)
    plot_residuals_by_location_and_time(train, centered)
    print(f"M5 diagnostics for {n} training observations written to {OUTPUT}")


if __name__ == "__main__":
    main()
