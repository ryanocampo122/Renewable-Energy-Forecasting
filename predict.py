"""Predict wind turbine power with the trained model.

Example: python predict.py --wind-speed 8 --wind-direction 180 --temperature 28
"""
import argparse
import json
import os

import joblib
import pandas as pd

# Folder with the trained model (made by train_model.py)
MODEL_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def main():
    """Read the weather -> load the model -> print the predicted power."""
    # Read the three inputs from the command line
    parser = argparse.ArgumentParser(description="Predict wind turbine power in kW.")
    parser.add_argument("--wind-speed", type=float, required=True, help="in m/s")
    parser.add_argument("--wind-direction", type=float, required=True, help="in degrees, 0 to 360")
    parser.add_argument("--temperature", type=float, required=True, help="in degrees Celsius")
    arguments = parser.parse_args()

    # Load the trained model
    model = joblib.load(os.path.join(MODEL_FOLDER, "wind_power_model.joblib"))

    # Load its description
    with open(os.path.join(MODEL_FOLDER, "model_info.json"), encoding="utf-8") as file:
        description = json.load(file)

    # One row with the column names the model was trained on
    weather = pd.DataFrame({
        "WindSpeed": [arguments.wind_speed],
        "WindDirection": [arguments.wind_direction],
        "AmbientTemperatue": [arguments.temperature],
    })[description["inputs"]]

    # Go through every input column
    for column in description["inputs"]:
        smallest = description["input_range"]["min"][column]
        largest = description["input_range"]["max"][column]

        # If value < min or value > max of the training data -> warn (the model can't extrapolate)
        if not smallest <= weather[column][0] <= largest:
            print(f"Careful: {column} is outside the training data ({smallest:.1f} to {largest:.1f}).")

    # y_hat = average prediction of all the trees
    predicted_power = model.predict(weather)[0]
    print(f"Predicted power: {predicted_power:.0f} kW")


if __name__ == "__main__":
    main()
