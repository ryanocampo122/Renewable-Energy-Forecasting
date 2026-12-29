# Renewable Energy Forecasting

A machine learning model that predicts how much power a wind turbine makes from wind speed, wind direction and temperature, with a desktop app for people who don't code. From a 2025 undergraduate research project at the University of Saskatchewan.

[Project summary, with animations of the algorithms](https://ryanocampo122.github.io/Portfolio/energy.html)

Funded by the **Collaborative Energy, Minerals and Society Research Award (CEMSRA), 2025**, through the Global Institute for Energy, Minerals and Society (GIEMS). Supervised by Dr. Varuni Jayasooriya (University of Saskatchewan) and Dr. Jacob Muthu (University of Regina).

![Weather goes through a genetic algorithm into a Random Forest, which gives the predicted power](figures/pipeline.png)

## Random Forest model

A **Random Forest** with 50 decision trees. Each tree learns simple rules from the weather, and the prediction is the average of all the trees.

| | |
|---|---|
| Inputs | Wind speed (m/s), wind direction (degrees), temperature (°C) |
| Output | Power (kW) |
| Learned from | 26,182 readings, the first 80% in time order |
| Tested on | 6,546 later readings it had never seen |
| R² | **0.981** |
| Average error (MAE) | **46.4 kW**, on a turbine with a peak of about 1,780 kW |
| Settings | 50 trees, maximum depth 10, at least 10 rows to split and 4 per leaf |

![Left: real power by wind speed. Right: Random Forest predictions for the same readings](figures/real_and_predicted.png)

The trained model is included, in [`model/wind_power_model.joblib`](model), so you can use it without the data or any training:

```bash
pip install -r requirements.txt
python predict.py --wind-speed 8 --wind-direction 180 --temperature 28
# Predicted power: 1306 kW
```

### How the settings were chosen

I wrote a **genetic algorithm** ([`app/genetic_search.py`](app/genetic_search.py)) that:

1. starts with 10 random sets of settings,
2. trains a model with each one and scores it on validation data,
3. keeps the best two, mixes the better half to make new sets, and changes a few settings at random,
4. repeats this for 5 rounds.

It trains on the first 60% of the data and is scored on the next 20%. It never sees the test data.

### Comparing models (`evaluate.py`)

| Model | R² | MAE (kW) |
|---|---|---|
| **Random Forest, genetic algorithm** (saved model) | **0.981** | **46.4** |
| Random Forest | 0.979 | 48.8 |
| XGBoost | 0.978 | 48.8 |
| XGBoost, genetic algorithm | 0.979 | 52.5 |

The genetic search helped Random Forest slightly and did not help XGBoost. With only three inputs, the default settings already work well. Wind speed does almost all of the work (99% of the model's feature importance).

**A result to be careful with.** Giving the model every turbine sensor pushes R² to 0.996. That is because rotor speed, generator speed and reactive power are measured while the turbine is already producing power, so they nearly give the answer away.

## What is in this project

| File | What it does |
|---|---|
| `model/` | The trained model, with its settings, scores and input ranges |
| `predict.py` | Predicts power from wind speed, wind direction and temperature |
| `train_model.py` | Runs the genetic search, trains the model and saves it |
| `app/genetic_search.py` | The genetic algorithm |
| `app/app.py` | The desktop app: load a table, pick a model, and see the predictions, scores and most important inputs |
| `evaluate.py` | Compares the models and tests forecasting |
| `monitoring_study.py` | Follow-up study on spotting lost power |

The models, the genetic algorithm, the app and a literature review of solar and wind forecasting are from summer 2025. In December 2026 I added the saved model, the prediction script, the forecasting tests and the follow-up study. I also fixed the testing: it now uses later data instead of shuffled rows, and the genetic search no longer sees the test data.

## Forecasting ahead of time (`evaluate.py`)

The model above estimates power from the wind at the same moment. These tests ask a harder question: how much power will there be later?

Persistence is the simple guess that power stays the same, and any useful forecast has to beat it. MAE is the average error in kW (this turbine's peak is about 1,780 kW).

| How far ahead | Persistence MAE | XGBoost MAE | Persistence R² | XGBoost R² |
|---|---|---|---|---|
| 10 minutes | 85.6 | 86.0 | 0.93 | 0.93 |
| 1 hour | 194.9 | 181.1 | 0.66 | 0.73 |
| 6 hours | 546.3 | 351.0 | -0.85 | 0.24 |

![Average error of persistence and XGBoost at 10 minutes, 1 hour and 6 hours ahead](figures/forecast_error.png)

- 10 minutes ahead, the model is no better than persistence.
- 1 hour ahead, its error is 7% lower. 6 hours ahead, it is 36% lower, but the forecast is still weak (R² 0.24).

## Follow-up study: spotting lost power (`monitoring_study.py`)

In December 2026 I used the same idea to ask a new question: wind turbines can lose power without anyone noticing, because low output looks the same as low wind. Can a model of normal power tell the two apart?

1. **It found a real shutdown.** From 6 to 11 December 2019 the turbine stood still for 65 of the recorded hours while there was enough wind to run, losing an estimated **17.6 MWh**. The blade angle sensor, which the model never saw, confirms it: the blades were turned out of the wind (near 89 degrees). The data does not say why it stopped, so it may have been planned maintenance.
2. **It catches small losses.** With a 10% power loss added to the 2020 data, it raised an alarm in **89%** of 71 trials, after 6 windy days (median). The industry's standard power curve, tuned the same way, caught none of them.
3. **No false alarms** in 81 windy-day checks of the unchanged 2020 data, for either method.

![Expected and actual energy per day around the December 2019 shutdown](figures/december_stop.png)

### How the study works

- **Inputs:** wind speed, wind direction and temperature only. Blade angle, rotor speed and status are kept aside to check what the model finds.
- **Model of normal power:** learned from rows where the turbine reports its usual status (28,686 of 32,728 rows).
- **Fair comparison:** five methods, all tuned the same way on September to November 2019, always training on earlier months. The baseline is the standard power curve (average power per wind speed bin).
- **Final test:** January to March 2020, scored once with the settings chosen on 2019.
- **Health score:** actual energy / expected energy over the last 5 windy days (at least 6 hours of wind above 4 m/s). An alarm goes off below the 2019 mean minus 3 standard deviations.
- **Known losses:** power is cut by 3% to 20% from every possible start day, and the alarm has 14 windy days to react.

**Error on normal power, January to March 2020** (mean of 13 weeks ± standard error):

| Method | Validation MAE (kW) | Test MAE (kW) | Test R² | p-value against the power curve |
|---|---|---|---|---|
| Standard power curve | 42.7 | 50.2 ± 2.2 | 0.980 | |
| Linear regression with splines | 42.2 | 51.7 ± 2.4 | 0.979 | 0.10 |
| Neural network | 41.7 | 52.2 ± 2.6 | 0.978 | 0.12 |
| **Random Forest** (chosen) | **37.1** | 48.6 ± 2.2 | 0.980 | 0.13 |
| XGBoost | 39.1 | 48.7 ± 2.3 | 0.980 | 0.21 |

On average error alone, no method is clearly better than the standard curve. The gain is in steadiness: in autumn 2019 the Random Forest's health score stayed close to 1 from month to month, while the standard curve's drifted, so its alarm had to be set much looser.

**Share of added power losses caught:**

| Power loss | Standard power curve | Random Forest | Median days to alarm (Random Forest) |
|---|---|---|---|
| 5% | 0% | 0% | |
| 8% | 0% | 41% | 10 |
| 10% | 0% | 89% | 6 |
| 15% | 14% | 100% | 4 |
| 20% | 100% | 100% | 3 |

![Share of simulated power losses caught by the standard power curve and by the Random Forest](figures/losses_caught.png)

Two other alarm rules, also set on 2019 only, give the same picture: the Random Forest catches 94% to 100% of the 10% losses and the standard curve none, with no false alarms. All numbers are in `results/monitoring.json`.

## Data

The turbine data is the public [Wind Power Forecasting](https://www.kaggle.com/datasets/theforcecoder/wind-power-forecasting) dataset on Kaggle: one turbine, recorded every 10 minutes. After removing rows with missing values, 32,728 rows from May 2019 to March 2020 remain.

- The dataset does not say where the turbine is. Its temperatures (monthly averages of 24 to 35 °C) are far too warm for Saskatchewan, so these results are not about Saskatchewan's climate.
- It is wind only. Solar was covered in the literature review, not in these models.

The data is not copied here. See [`data/README.md`](data/README.md) to download it.

## Run it

You need Python 3.12 or newer. Everything except `predict.py` also needs the data file from [`data/README.md`](data/README.md).

```bash
pip install -r requirements.txt

python train_model.py        # retrain and save the model (about 1 minute)
python evaluate.py           # compare models and test forecasting (about 2 minutes)
python monitoring_study.py   # the follow-up study (about 5 minutes)
python app/app.py            # open the desktop app
```

In the app: **Browse** for `data/weather_and_power.csv` (`evaluate.py` creates it), choose `ActivePower` as the **Target Variable** and pick a model, then press **Run**. Any other CSV or Excel file works too, if its rows are in time order. The app uses every number column as an input, so leave out columns that give the answer away.

## Limits

- The model needs the wind at the same moment. To predict tomorrow's power, it would need a weather forecast as its input.
- It can't predict beyond the weather it has learned from (`predict.py` warns about this).
- One turbine and less than one year of data, so the results may not carry over to other turbines or seasons.
- The power losses are simulated as a steady cut. Real faults can grow slowly or come and go.
- The 71 trials overlap in time, so 89% describes this winter, not a guaranteed rate.
- Losses under 8% are mostly missed.
- The 2020 months were also part of the earlier forecasting tests, so I had seen that data before. No setting of the monitoring study was chosen on it.
- No weather forecasts are used as inputs, which is the main thing a 6-hour forecast is missing.
