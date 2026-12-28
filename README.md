# Renewable Energy Forecasting

Machine learning models and a desktop app for predicting wind turbine power, from a 2025 undergraduate research project at the University of Saskatchewan.

[Project summary on my portfolio](https://ryanocampo122.github.io/Portfolio/energy.html)

Funded by the **Collaborative Energy, Minerals and Society Research Award (CEMSRA), 2025**, through the Global Institute for Energy, Minerals and Society (GIEMS). Supervised by Dr. Varuni Jayasooriya (University of Saskatchewan) and Dr. Jacob Muthu (University of Regina).

![From turbine and weather data, through a genetic search and two models, to forecasts in a desktop app](figures/pipeline.png)

## What is in this project

- **A literature review** of machine learning for solar and wind forecasting, which guided the choice of models.
- **A desktop app** (`app/app.py`) for people who don't code: load a table, pick a model, and see the predictions, error scores and most important inputs.
- **A genetic algorithm** (`app/genetic_search.py`) that searches for good Random Forest and XGBoost settings.
- **An evaluation script** (`evaluate.py`) that tests how well the models really forecast.

The app and the genetic algorithm were built in summer 2025. In December 2026 I added the evaluation script and fixed the app: it now tests on later data instead of shuffled rows, the genetic search no longer sees the test data, and every saved score comes from this turbine.

## Results

All tests keep the data in time order: the models learn from the first 80% and are scored on the last 20%, which they never saw.

**Forecasting power ahead of time.** Persistence is the simple guess that power stays the same, and any useful forecast has to beat it. MAE is the average error in kW (this turbine's peak is about 1,780 kW).

| How far ahead | Persistence MAE | XGBoost MAE | Persistence R² | XGBoost R² |
|---|---|---|---|---|
| 10 minutes | 85.6 | 86.0 | 0.93 | 0.93 |
| 1 hour | 194.9 | 181.1 | 0.66 | 0.73 |
| 6 hours | 546.3 | 351.0 | -0.85 | 0.24 |

![Average error of persistence and XGBoost at 10 minutes, 1 hour and 6 hours ahead](figures/forecast_error.png)

- 10 minutes ahead, the model is no better than persistence.
- 1 hour ahead, its error is 7% lower. 6 hours ahead, it is 36% lower, but the forecast is still weak (R² 0.24).

**Estimating power from the wind and temperature at the same moment.** Wind speed, wind direction and temperature are measured at the turbine, so this is a learned power curve, not a forecast.

| Model | R² | MAE (kW) |
|---|---|---|
| Random Forest | 0.979 | 48.8 |
| Random Forest, genetic search | 0.981 | 46.4 |
| XGBoost | 0.978 | 48.8 |
| XGBoost, genetic search | 0.979 | 52.5 |

The genetic search helped Random Forest slightly and did not help XGBoost. With only three inputs, the default settings already work well.

**A result to be careful with.** Giving the model every turbine sensor pushes R² to 0.996. That is because rotor speed, generator speed and reactive power are measured while the turbine is already producing power, so they nearly give the answer away.

## Data

The turbine data is the public [Wind Power Forecasting](https://www.kaggle.com/datasets/theforcecoder/wind-power-forecasting) dataset on Kaggle: one turbine, recorded every 10 minutes. After removing rows with missing values, 32,728 rows from May 2019 to March 2020 remain.

- The dataset does not say where the turbine is. Its temperatures (monthly averages of 24 to 35 °C) are far too warm for Saskatchewan, so these results are not about Saskatchewan's climate.
- It is wind only. Solar was covered in the literature review, not in these models.

The data is not copied here. See [`data/README.md`](data/README.md) to download it.

## Run it

```bash
pip install -r requirements.txt

python evaluate.py      # repeat every test above (about 2 minutes)
python app/app.py       # open the desktop app
```

In the app: **Browse** for `data/weather_and_power.csv` (`evaluate.py` creates it), choose `ActivePower` as the **Target Variable** and pick a model, then press **Run**. Any other CSV or Excel file works too, if its rows are in time order. The app uses every number column as an input, so leave out columns that give the answer away.

## Limits

- One turbine and less than one year of data, so the results may not carry over to other turbines or seasons.
- No weather forecasts are used as inputs, which is the main thing a 6-hour forecast is missing.
