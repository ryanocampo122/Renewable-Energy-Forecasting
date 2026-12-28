"""Test how well the models estimate and forecast wind power. Writes results/ and figures/."""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Folder of this script, so it runs from anywhere
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "app"))
from genetic_search import FOREST_GRID, XGBOOST_GRID, GeneticAlgorithmOptimizer

DATA_FILE = os.path.join(ROOT, "data", "wind_turbine.csv")
TARGET = "ActivePower"

# Wind and weather only: no rotor, generator or reactive power sensors, which give the answer away
WEATHER_COLUMNS = ["WindSpeed", "WindDirection", "AmbientTemperatue"]


def score(actual, predicted):
    """R^2 (1 = perfect), RMSE and MAE in kW (0 = perfect)."""
    return {
        "R-squared": float(r2_score(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
    }


def save_scatter(actual, predicted, title, file_name):
    """Actual against predicted power. On the line = perfect."""
    plt.figure(figsize=(6, 6))
    plt.scatter(actual, predicted, s=5, alpha=0.25, color="#1d4ed8")
    plt.plot([0, 1800], [0, 1800], color="#d9730d", linewidth=2)
    plt.xlabel("Actual power (kW)")
    plt.ylabel("Predicted power (kW)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(ROOT, "figures", file_name), dpi=130)
    plt.close()


def tuned_model(model_class, grid, x_train, y_train, train_end):
    """Genetic search: fit on [0, train_end), choose on [train_end, end)."""
    search = GeneticAlgorithmOptimizer(model_class, grid)
    settings = search.optimize(x_train[:train_end], y_train[:train_end],
                               x_train[train_end:], y_train[train_end:])

    # Refit the best settings on train + validation
    model = model_class(**settings, random_state=42, n_jobs=-1).fit(x_train, y_train)
    return model, settings


def estimate_power(turbine):
    """Same-moment power from weather only (a learned power curve)."""
    inputs = turbine[WEATHER_COLUMNS]
    power = turbine[TARGET]

    # Time order: first 60% train, next 20% validation, last 20% test
    train_end = int(0.6 * len(turbine))
    test_start = int(0.8 * len(turbine))
    x_known, y_known = inputs[:test_start], power[:test_start]
    x_test, y_test = inputs[test_start:], power[test_start:]

    # Default models
    models = {}
    models["Random Forest"] = (RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                               .fit(x_known, y_known), {"n_estimators": 100})
    models["XGBoost"] = (xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                         .fit(x_known, y_known), {"n_estimators": 100})

    # Models tuned with the genetic algorithm
    models["Random Forest (GA)"] = tuned_model(RandomForestRegressor, FOREST_GRID,
                                               x_known, y_known, train_end)
    models["XGBoost (GA)"] = tuned_model(xgb.XGBRegressor, XGBOOST_GRID,
                                         x_known, y_known, train_end)

    # Score every model on the test rows, in the format the app reads
    results = {}
    for name in models:
        model, settings = models[name]
        predicted = model.predict(x_test)
        file_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".png"
        save_scatter(y_test, predicted, name, file_name)
        results[name] = {
            "hyperparameters": settings,
            "metrics": score(y_test, predicted),
            "plot_data": {"image_path": "../figures/" + file_name},
        }
    return results


def check_all_sensors(turbine):
    """R^2 when the turbine's own sensors are inputs too (looks great, but is not a forecast)."""
    inputs = turbine.select_dtypes(include=np.number).drop(columns=[TARGET])
    test_start = int(0.8 * len(turbine))
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(inputs[:test_start], turbine[TARGET][:test_start])
    return score(turbine[TARGET][test_start:], model.predict(inputs[test_start:]))


def forecast(turbine, steps_ahead):
    """Power(t + h) from power, wind and temperature known at time t.

    :param steps_ahead: h, in 10-minute steps.
    """
    # Even 10-minute grid, gaps stay empty
    grid = turbine[[TARGET, "WindSpeed", "AmbientTemperatue"]].asfreq("10min")
    table = pd.DataFrame(index=grid.index)

    # Power and wind at t, t - 10, t - 20 and t - 50 minutes
    for lag in [0, 1, 2, 5]:
        table["power_lag_" + str(lag)] = grid[TARGET].shift(lag)
        table["wind_lag_" + str(lag)] = grid["WindSpeed"].shift(lag)

    # Temperature and hour of day
    table["temperature"] = grid["AmbientTemperatue"]
    table["hour"] = grid.index.hour

    # What we want: power h steps later
    table["future_power"] = grid[TARGET].shift(-steps_ahead)
    table = table.dropna()

    # First 80% train, last 20% test; drop h training rows so no answer falls in the test period
    test_start = table.index[int(0.8 * len(table))]
    train = table[table.index < test_start - pd.Timedelta(minutes=10 * steps_ahead)]
    test = table[table.index >= test_start]

    # Persistence (simple baseline): power(t + h) = power(t)
    results = {"Persistence": score(test["future_power"], test["power_lag_0"])}

    # Same two model families as the app, fixed settings (not tuned)
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05,
                                    random_state=42, n_jobs=-1),
    }
    for name in models:
        models[name].fit(train.drop(columns=["future_power"]), train["future_power"])
        predicted = models[name].predict(test.drop(columns=["future_power"]))
        results[name] = score(test["future_power"], predicted)
    return results


def main():
    """Run every test and save the numbers."""
    # Load the data, time order, no missing values
    turbine = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True).sort_index().dropna()
    print(len(turbine), "rows,", turbine.index[0], "to", turbine.index[-1])

    # Small table for the app: power + weather columns only
    turbine[[TARGET] + WEATHER_COLUMNS].to_csv(os.path.join(ROOT, "data", "weather_and_power.csv"),
                                               index=False)

    # 1. Estimate: weather now -> power now
    estimates = estimate_power(turbine)

    # 2. Forecast: 10 minutes, 1 hour and 6 hours ahead
    forecasts = {}
    for steps_ahead in [1, 6, 36]:
        forecasts[str(10 * steps_ahead) + " min"] = forecast(turbine, steps_ahead)

    # Scores for the app's "View Metrics" window
    with open(os.path.join(ROOT, "app", "metrics_data.json"), "w", encoding="utf-8") as file:
        json.dump(estimates, file, indent=2)

    # Everything else
    summary = {"rows": len(turbine), "all_sensors": check_all_sensors(turbine),
               "forecast": forecasts}
    with open(os.path.join(ROOT, "results", "results.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    for name in estimates:
        print(name, estimates[name]["metrics"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
