"""Evaluate the prespecified M5 fit and the M0-M4 benchmarks on the saved split."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "validation_output"
CONTROLS = ["date", "stores", "latitude", "longitude"]


def read_split():
    train = pd.read_csv(ROOT / "data/train_data.csv")
    test = pd.read_csv(ROOT / "data/test_data.csv")
    source = pd.read_csv(ROOT / "data/cleaned_data.csv")
    # Verify the saved partition including row order. Use the saved CSVs for all fits.
    reference = source.sample(frac=0.8, random_state=42)
    held_out = source.drop(reference.index)
    pd.testing.assert_frame_equal(train, reference.reset_index(drop=True))
    pd.testing.assert_frame_equal(test, held_out.reset_index(drop=True))
    if not np.isfinite(source.to_numpy()).all() or (source[["distance", "price"]] <= 0).any().any():
        raise ValueError("Expected finite values and strictly positive prices and distances.")
    return train, test, held_out.index.to_numpy() + 1


def features(frame, age_mean):
    age = frame["age"] - age_mean
    return frame[CONTROLS].assign(
        intercept=1.0, distance=frame["distance"], log_distance=np.log(frame["distance"]),
        age_c=age, age_squared=age ** 2,
    )


def validate(train, test, row_numbers):
    age_mean = train["age"].mean()
    x_train = features(train, age_mean)
    x_test = features(test, age_mean)
    y_train = train["price"].to_numpy()
    y_test = test["price"].to_numpy()
    controls = ["age_c", *CONTROLS]
    linear = ["log_distance", *controls]
    quadratic = ["log_distance", "age_c", "age_squared", *CONTROLS]
    specifications = {
        "M0": (["distance"], False),
        "M1": (["distance", *controls], False),
        "M2": (linear, False),
        "M3": (quadratic, False),
        "M4": (linear, True),
        "M5": (quadratic, True),
    }
    locations = ["latitude", "longitude"]
    seen = pd.MultiIndex.from_frame(test[locations]).isin(pd.MultiIndex.from_frame(train[locations]))
    predictions = pd.DataFrame({
        "workbook_no": row_numbers, "distance_m": test["distance"],
        "seen_coordinates": seen, "observed_price": y_test,
    })
    results = []
    for name, (terms, use_log) in specifications.items():
        cols = ["intercept", *terms]
        design = x_train[cols].to_numpy()
        response = np.log(y_train) if use_log else y_train
        beta, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
        if rank != len(cols) or rank >= len(train):
            raise ValueError(f"Invalid design rank for {name}")
        residuals = response - design @ beta
        fitted_test = x_test[cols].to_numpy() @ beta
        errors = (np.log(y_test) if use_log else y_test) - fitted_test
        mse = residuals @ residuals / (len(train) - rank)
        mspr = np.mean(errors ** 2)

        # Duan's factor is estimated from training residuals only.
        smear = np.exp(residuals).mean() if use_log else 1.0
        price_hat = np.exp(fitted_test) * smear if use_log else fitted_test
        price_error = y_test - price_hat
        predictions[f"{name}_price"] = price_hat
        results.append({
            "model": name, "response": "log_price" if use_log else "price",
            "n_train": len(train), "n_test": len(test), "p": rank,
            "train_sse": residuals @ residuals, "train_mse": mse,
            "test_sse": errors @ errors, "test_mspr": mspr, "mspr_over_mse": mspr / mse,
            "smearing_factor": smear, "price_mspr": np.mean(price_error ** 2),
            "price_rmse": np.sqrt(np.mean(price_error ** 2)),
            "price_mae": np.mean(np.abs(price_error)),
        })
        if name == "M5":
            predictions["M5_predicted_log_price"] = fitted_test
            predictions["M5_log_error"] = errors
            predictions["M5_price_error"] = price_error
    return pd.DataFrame(results), predictions


def main():
    metrics, predictions = validate(*read_split())
    OUTPUT.mkdir(exist_ok=True)
    metrics.to_csv(OUTPUT / "table_validation.csv", index=False, float_format="%.12g")
    predictions.to_csv(OUTPUT / "test_predictions.csv", index=False, float_format="%.12g")
    print(metrics.round(6).to_string(index=False))
    print("Test rows sharing coordinates with training:", predictions.seen_coordinates.sum())
    squared = predictions.M5_price_error ** 2
    largest = squared.idxmax()
    log_squared = predictions.M5_log_error ** 2
    print("Largest absolute price error, workbook No.", predictions.workbook_no.loc[largest])
    print(f"Share of squared price error: {squared.loc[largest] / squared.sum():.2%}")
    print(f"Share of squared log error: {log_squared.loc[largest] / log_squared.sum():.2%}")
    print(f"RMSE excluding that sale for sensitivity only: {np.sqrt(squared.drop(largest).mean()):.4f}")
    print(f"Median absolute price error: {predictions.M5_price_error.abs().median():.4f}")
    print("Price errors use units of NT$10,000 per ping.")


if __name__ == "__main__":
    main()
