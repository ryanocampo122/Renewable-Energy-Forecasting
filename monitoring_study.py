"""Can a model of normal turbine power find lost power? Writes results/monitoring.json."""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy.stats
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Folder of this script, so it runs from anywhere
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "app"))
from genetic_search import FOREST_GRID, XGBOOST_GRID, GeneticAlgorithmOptimizer

# Early stopping decides when the network is done, so hide the "not converged" notes
warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_FILE = os.path.join(ROOT, "data", "wind_turbine.csv")

# Inputs: wind and weather only. Blade angle, rotor speed and status are kept out,
# so they can be used afterwards to check what the model found.
INPUTS = ["WindSpeed", "AmbientTemperatue", "direction_sin", "direction_cos"]

# Status 2 is the turbine's usual state (88% of rows)
NORMAL_STATUS = 2

# Development data: before this date. Final test data: from this date on, used once.
TEST_START = pd.Timestamp("2020-01-01", tz="UTC")

# Months used to choose settings: train on everything before, score on the month
VALIDATION_MONTHS = ["2019-09-01", "2019-10-01", "2019-11-01"]

# The turbine starts making power at about 3 to 4 m/s
MIN_WIND = 4.0

# Health score: energy ratio over this many windy days
WINDOW_DAYS = 5

# An alarm has to come within this many windy days after a loss starts
ALARM_DAYS = 14

# Power losses added to the 2020 data: 3% to 20%
LOSSES = [0.03, 0.05, 0.08, 0.10, 0.15, 0.20]


class BinnedCurve:
    """Industry baseline: average power in each wind speed bin."""

    def __init__(self, bin_width=0.5, correct_for_air=True):
        """Save the settings.

        :param bin_width: Bin width in m/s.
        :param correct_for_air: Adjust wind speed for air density (warm air is thinner).
        """
        self.bin_width = bin_width
        self.correct_for_air = correct_for_air
        self.centres = None
        self.averages = None

    def _wind(self, inputs):
        """v_n = v * (rho / rho_0)^(1/3), with rho / rho_0 = 288.15 / T(kelvin)."""
        wind = inputs["WindSpeed"].to_numpy()
        if self.correct_for_air:
            wind = wind * (288.15 / (inputs["AmbientTemperatue"].to_numpy() + 273.15)) ** (1 / 3)
        return wind

    def fit(self, inputs, power):
        """averages(b) = mean power of the rows in bin b."""
        bin_number = np.floor(self._wind(inputs) / self.bin_width)
        averages = pd.Series(np.asarray(power)).groupby(bin_number).mean()
        self.centres = (averages.index.to_numpy() + 0.5) * self.bin_width
        self.averages = averages.to_numpy()
        return self

    def predict(self, inputs):
        """Straight line between neighbouring bin averages."""
        return np.interp(self._wind(inputs), self.centres, self.averages)


def make_model(name, settings):
    """Build one model from its name and settings."""
    if name == "Binned power curve":
        return BinnedCurve(**settings)
    if name == "Linear regression":
        # Basis functions (splines) of each input, then ridge: MSE + alpha * |theta|^2
        return make_pipeline(SplineTransformer(n_knots=settings["n_knots"], extrapolation="linear"),
                             StandardScaler(), Ridge(alpha=settings["alpha"]))
    if name == "Neural network":
        # Layer sizes, e.g. width 64 and depth 2 -> [64, 64]
        layer_sizes = [settings["width"]] * settings["depth"]

        # Multilayer perceptron, early stopping on 10% of the training rows
        return make_pipeline(StandardScaler(),
                             MLPRegressor(hidden_layer_sizes=layer_sizes, alpha=settings["alpha"],
                                          early_stopping=True, max_iter=300, random_state=0))
    if name == "Random Forest":
        # Average of many decision trees
        return RandomForestRegressor(**settings, random_state=0, n_jobs=-1)
    # XGBoost: each new tree corrects the errors of the trees before it
    return xgb.XGBRegressor(**settings, random_state=0, n_jobs=-1)


def load_data():
    """Turbine table in time order, wind direction as (sin, cos)."""
    # Load the table, oldest row first, no missing values
    turbine = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True).sort_index().dropna()

    # Direction is a circle (359 is next to 0) -> use sin and cos of the angle
    angle = np.deg2rad(turbine["WindDirection"])
    turbine["direction_sin"] = np.sin(angle)
    turbine["direction_cos"] = np.cos(angle)
    return turbine


def validation_error(name, settings, normal):
    """Mean absolute error averaged over the validation months."""
    errors = []
    for month in VALIDATION_MONTHS:
        month_start = pd.Timestamp(month, tz="UTC")
        month_end = month_start + pd.DateOffset(months=1)

        # Train on everything before the month, score on the month itself
        train = normal[normal.index < month_start]
        valid = normal[(normal.index >= month_start) & (normal.index < month_end)]
        model = make_model(name, settings).fit(train[INPUTS], train["ActivePower"])

        # MAE = mean |y - y_hat|
        errors.append(np.mean(np.abs(valid["ActivePower"] - model.predict(valid[INPUTS]))))
    return float(np.mean(errors))


def candidate_settings(name, development):
    """Settings to try for one method (every method gets tuned, the baseline too)."""
    candidates = []
    if name == "Binned power curve":
        for bin_width in [0.25, 0.5, 1.0]:
            for correct_for_air in [True, False]:
                candidates.append({"bin_width": bin_width, "correct_for_air": correct_for_air})
    elif name == "Linear regression":
        for n_knots in [5, 8, 12, 20]:
            for alpha in [0.1, 10.0, 1000.0]:
                candidates.append({"n_knots": n_knots, "alpha": alpha})
    elif name == "Neural network":
        for width in [16, 64]:
            for depth in [1, 2]:
                for alpha in [0.001, 1.0]:
                    candidates.append({"width": width, "depth": depth, "alpha": alpha})
    else:
        # Genetic search: fit on the first 80% of the development data, choose on the rest.
        # Three seeds give three candidates; the validation months pick between them.
        cut = int(0.8 * len(development))
        model_class = RandomForestRegressor
        grid = FOREST_GRID
        if name == "XGBoost":
            model_class = xgb.XGBRegressor
            grid = XGBOOST_GRID
        for seed in range(3):
            search = GeneticAlgorithmOptimizer(model_class, grid, seed=seed)
            candidates.append(search.optimize(
                development[INPUTS][:cut], development["ActivePower"][:cut],
                development[INPUTS][cut:], development["ActivePower"][cut:]))
    return candidates


def mean_and_sem(values):
    """X_bar and SEM = sigma_hat / sqrt(n)."""
    return float(np.mean(values)), float(scipy.stats.sem(values))


def compare_models(normal):
    """Tune every method on 2019, then score each week of 2020 once."""
    development = normal[normal.index < TEST_START]
    test = normal[normal.index >= TEST_START]
    names = ["Binned power curve", "Linear regression", "Neural network", "Random Forest", "XGBoost"]

    # Scores, fitted models and weekly errors of each method
    results = {}
    models = {}
    weekly = {}
    for name in names:

        # Settings with the lowest validation error
        best_error = np.inf
        best_settings = None
        for settings in candidate_settings(name, development):
            error = validation_error(name, settings, normal)
            if error < best_error:
                best_error = error
                best_settings = settings

        # Refit on all of 2019, predict 2020
        models[name] = make_model(name, best_settings).fit(development[INPUTS],
                                                           development["ActivePower"])
        predicted = models[name].predict(test[INPUTS])
        absolute_errors = (test["ActivePower"] - predicted).abs()

        # One error per week -> n measurements -> mean +- SEM
        weekly[name] = absolute_errors.resample("7D").mean()
        average, error_bar = mean_and_sem(weekly[name])
        results[name] = {
            "settings": best_settings, "validation_mae": best_error,
            "test_mae": average, "test_mae_sem": error_bar, "weeks": len(weekly[name]),
            "test_r2": float(r2_score(test["ActivePower"], predicted)),
        }

    # Paired t-test: is the weekly error difference to the baseline 0 on average?
    for name in names[1:]:
        test_result = scipy.stats.ttest_rel(weekly["Binned power curve"], weekly[name])
        results[name]["p_value_vs_baseline"] = float(test_result.pvalue)
    return results, models


def daily_energy(turbine, expected):
    """Actual and expected energy per day in kWh, rows with enough wind only."""
    windy = turbine["WindSpeed"] >= MIN_WIND

    # energy = power * time, each row covers 1/6 hour
    days = pd.DataFrame({
        "actual": turbine["ActivePower"][windy].resample("D").sum() / 6,
        "expected": expected[windy].resample("D").sum() / 6,
        "rows": windy[windy].resample("D").count(),
    })

    # Keep days with at least 6 windy hours
    return days[days["rows"] >= 36]


def energy_ratio(days, num_days):
    """ratio(t) = actual / expected energy over the last num_days windy days."""
    totals = days[["actual", "expected"]].rolling(num_days).sum()
    return (totals["actual"] / totals["expected"]).dropna()


def find_real_events(turbine, normal, name, settings):
    """Look through September to December 2019, each month with a model trained on earlier months."""
    pieces = []
    for month in VALIDATION_MONTHS + ["2019-12-01"]:
        month_start = pd.Timestamp(month, tz="UTC")
        month_end = month_start + pd.DateOffset(months=1)

        # Learn normal power from the months before, then predict every row of this month
        train = normal[normal.index < month_start]
        rows = turbine[(turbine.index >= month_start) & (turbine.index < month_end)]
        model = make_model(name, settings).fit(train[INPUTS], train["ActivePower"])
        pieces.append(pd.Series(model.predict(rows[INPUTS]), rows.index))

    # Expected power for September to December, and the same rows of the real data
    expected = pd.concat(pieces)
    rows = turbine.loc[expected.index]

    # Stopped: real power below 10% of an expected power that is worth having (> 100 kW)
    stopped = (expected > 100) & (rows["ActivePower"] < 0.1 * expected)

    # Per day: stopped hours, lost energy, and the blade angle the model never saw
    events = pd.DataFrame({
        "stopped_hours": stopped.resample("D").sum() / 6,
        "lost_kwh": (expected - rows["ActivePower"])[stopped].resample("D").sum() / 6,
        "blade_angle": rows["Blade1PitchAngle"][stopped].resample("D").median(),
        "wind_speed": rows["WindSpeed"][stopped].resample("D").mean(),
    }).dropna()

    # Keep days with at least 1 stopped hour
    events = events[events["stopped_hours"] >= 1]
    events.index = events.index.strftime("%Y-%m-%d")

    # Also return the daily energy, for the chart
    return events, daily_energy(rows, expected)


def ratios_of_2019(normal, name, settings):
    """ratio(t) for each validation month, model trained on earlier months only."""
    pieces = []
    for month in VALIDATION_MONTHS:
        month_start = pd.Timestamp(month, tz="UTC")
        month_end = month_start + pd.DateOffset(months=1)

        # Train on everything before the month
        train = normal[normal.index < month_start]
        rows = normal[(normal.index >= month_start) & (normal.index < month_end)]
        model = make_model(name, settings).fit(train[INPUTS], train["ActivePower"])

        # Expected power -> daily energy -> ratio
        expected = pd.Series(model.predict(rows[INPUTS]), rows.index)
        pieces.append(energy_ratio(daily_energy(rows, expected), WINDOW_DAYS))
    return pd.concat(pieces)


def days_to_alarm(days, start, loss, threshold):
    """Windy days from the start of a loss to the first alarm (None = missed)."""
    # actual(t) = actual(t) * (1 - loss) from the start day on
    damaged = days.copy()
    damaged.iloc[start:, damaged.columns.get_loc("actual")] *= 1 - loss
    ratio = energy_ratio(damaged, WINDOW_DAYS)

    # Keep the ratios of the ALARM_DAYS days after the start
    first_day = days.index[start]
    last_day = days.index[start + ALARM_DAYS]
    after = ratio[(ratio.index >= first_day) & (ratio.index < last_day)]

    # Alarm if ratio(t) < threshold
    alarm_days = after.index[after < threshold]
    if len(alarm_days) == 0:
        return None
    return days.index.get_loc(alarm_days[0]) - start + 1


def detection_test(normal, models, results, best):
    """Add a known power loss to 2020 and count how often it is caught."""
    normal_2020 = normal[normal.index >= TEST_START]
    output = {}
    for name in ["Binned power curve", best]:

        # Healthy 2020 data: any alarm here is a false alarm
        expected = pd.Series(models[name].predict(normal_2020[INPUTS]), normal_2020.index)
        days = daily_energy(normal_2020, expected)
        healthy = energy_ratio(days, WINDOW_DAYS)
        output[name] = {"healthy_mean": float(healthy.mean()), "healthy_std": float(healthy.std()),
                        "healthy_days": len(healthy), "rules": {}}

        # Alarm rules, all set on 2019 only. The first one is the main rule,
        # the other two check that the result does not depend on that choice.
        ratios = ratios_of_2019(normal, name, results[name]["settings"])
        rules = {
            "mean - 3 std": float(ratios.mean() - 3 * ratios.std()),
            "mean - 2 std": float(ratios.mean() - 2 * ratios.std()),
            "lowest 2019 ratio": float(ratios.min()),
        }
        for rule in rules:
            threshold = rules[rule]
            caught = {}
            for loss in LOSSES:

                # Start the loss on every possible day
                num_starts = len(days) - ALARM_DAYS
                waits = []
                for start in range(num_starts):
                    wait = days_to_alarm(days, start, loss, threshold)
                    if wait is not None:
                        waits.append(wait)

                # Share caught, and the median wait
                median_wait = None
                if len(waits) > 0:
                    median_wait = float(np.median(waits))
                caught[str(loss)] = {"caught": len(waits) / num_starts, "starts": num_starts,
                                     "median_days": median_wait}

            output[name]["rules"][rule] = {
                "threshold": threshold, "false_alarm_days": int((healthy < threshold).sum()),
                "loss": caught}
    return output


def main():
    """Run the study and save every number."""
    # All rows, and the rows where the turbine reports its usual state
    turbine = load_data()
    normal = turbine[turbine["TurbineStatus"] == NORMAL_STATUS]
    print(len(turbine), "rows,", len(normal), "in normal operation")

    # 1. Which model describes normal power best?
    results, models = compare_models(normal)
    for name in results:
        print(name, results[name])

    # 2. Does it find real problems?
    others = list(results)[1:]
    best = others[int(np.argmin([results[other]["validation_mae"] for other in others]))]
    events, days = find_real_events(turbine, normal, best, results[best]["settings"])
    print("Best model on validation data:", best)
    print(events.round(1).to_string())

    # 3. How small a loss can it catch?
    detection = detection_test(normal, models, results, best)
    print(json.dumps(detection, indent=1))

    # Save everything
    days.index = days.index.strftime("%Y-%m-%d")
    summary = {"rows": len(turbine), "normal_rows": len(normal), "best_model": best, "models": results,
               "events": events.to_dict("index"), "days_2019": days.to_dict("index"),
               "detection": detection}
    with open(os.path.join(ROOT, "results", "monitoring.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=1)


if __name__ == "__main__":
    main()
