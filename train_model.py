"""Train the wind power model and save it to model/wind_power_model.joblib.

The model is a Random Forest. Its settings are chosen by the genetic algorithm in
app/genetic_search.py.
"""
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# evaluate.py also makes the app folder importable, so it has to come first
from evaluate import DATA_FILE, ROOT, TARGET, WEATHER_COLUMNS, score
from genetic_search import FOREST_GRID, GeneticAlgorithmOptimizer

# Where the trained model and its description are saved
MODEL_FOLDER = os.path.join(ROOT, "model")


def main():
    """Load -> split by time -> choose settings -> train -> test -> save."""
    # 1. Load the data, oldest row first, no missing values
    turbine = pd.read_csv(DATA_FILE, index_col=0, parse_dates=True).sort_index().dropna()

    # 3 inputs -> 1 output (power in kW)
    inputs = turbine[WEATHER_COLUMNS]
    power = turbine[TARGET]

    # 2. Split by time: first 60% train, next 20% validation, last 20% test
    train_end = int(0.6 * len(turbine))
    test_start = int(0.8 * len(turbine))

    # 3. Genetic search: train on the 60%, choose the settings on the next 20%
    search = GeneticAlgorithmOptimizer(RandomForestRegressor, FOREST_GRID)
    settings = search.optimize(inputs[:train_end], power[:train_end],
                               inputs[train_end:test_start], power[train_end:test_start])

    # 4. Train the final model on the first 80% with the best settings
    model = RandomForestRegressor(**settings, random_state=42, n_jobs=-1)
    model.fit(inputs[:test_start], power[:test_start])

    # 5. Test once on the last 20%, which the model has never seen
    scores = score(power[test_start:], model.predict(inputs[test_start:]))

    # 6. Save the model
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_FOLDER, "wind_power_model.joblib"), compress=3)

    # and its description
    description = {
        "model": "RandomForestRegressor",
        "inputs": WEATHER_COLUMNS,
        "output": "power in kW",
        "settings": settings,
        "training_rows": test_start,
        "test_rows": len(turbine) - test_start,
        "test_scores": scores,

        # Smallest and largest value of each input the model has learned from
        "input_range": {
            "min": inputs[:test_start].min().to_dict(),
            "max": inputs[:test_start].max().to_dict(),
        },
    }
    with open(os.path.join(MODEL_FOLDER, "model_info.json"), "w", encoding="utf-8") as file:
        json.dump(description, file, indent=2)

    print("Settings:", settings)
    print("Test scores:", scores)


if __name__ == "__main__":
    main()
