# Renewable Energy Forecasting

Machine learning that learns how much power a healthy wind turbine should make, then spots when it makes less. It grew out of a 2025 undergraduate research project at the University of Saskatchewan.

[Project summary on my portfolio](https://ryanocampo122.github.io/Portfolio/energy.html)

Funded by the **Collaborative Energy, Minerals and Society Research Award (CEMSRA), 2025**, through the Global Institute for Energy, Minerals and Society (GIEMS). Supervised by Dr. Varuni Jayasooriya (University of Saskatchewan) and Dr. Jacob Muthu (University of Regina).

![Weather goes through a genetic search into a model of expected power, which is compared with the turbine's actual power](figures/pipeline.png)

## Main results

**Question.** Wind turbines can lose power without anyone noticing, because low output looks the same as low wind. Can a model of normal power tell the two apart?

1. **It found a real shutdown.** From 6 to 11 December 2019 the turbine stood still for 65 of the recorded hours while there was enough wind to run, losing an estimated **17.6 MWh**. The blade angle sensor, which the model never saw, confirms it: the blades were turned out of the wind (near 89 degrees). The data does not say why it stopped, so it may have been planned maintenance.
2. **It catches small losses.** With a 10% power loss added to the 2020 data, it raised an alarm in **89%** of 71 trials, after 6 windy days (median). The industry's standard power curve, tuned the same way, caught none of them.
3. **No false alarms** in 81 windy-day checks of the unchanged 2020 data, for either method.

![Expected and actual energy per day around the December 2019 shutdown](figures/december_stop.png)

## How the study works (`monitoring_study.py`)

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

## What is in this project

- **The monitoring study** (`monitoring_study.py`), described above.
- **A genetic algorithm** (`app/genetic_search.py`) that searches for good Random Forest and XGBoost settings.
- **A desktop app** (`app/app.py`) for people who don't code: load a table, pick a model, and see the predictions, error scores and most important inputs.
- **An earlier evaluation** (`evaluate.py`) of forecasting and power estimation, below.
- **A literature review** of machine learning for solar and wind forecasting, which guided the choice of models.

The app, the genetic algorithm and the literature review are from summer 2025. In December 2026 I added the monitoring study and the evaluation script, and fixed the app: it now tests on later data instead of shuffled rows, the genetic search no longer sees the test data, and every saved score comes from this turbine.

## Forecasting and estimation tests (`evaluate.py`)

These keep the data in time order: the models learn from the first 80% and are scored on the last 20%.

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

You need Python 3.12 or newer, and the data file from [`data/README.md`](data/README.md).

```bash
pip install -r requirements.txt

python monitoring_study.py   # the monitoring study (about 5 minutes)
python evaluate.py           # forecasting and estimation tests (about 2 minutes)
python app/app.py            # open the desktop app
```

In the app: **Browse** for `data/weather_and_power.csv` (`evaluate.py` creates it), choose `ActivePower` as the **Target Variable** and pick a model, then press **Run**. Any other CSV or Excel file works too, if its rows are in time order. The app uses every number column as an input, so leave out columns that give the answer away.

## Limits

- One turbine and less than one year of data, so the results may not carry over to other turbines or seasons.
- The power losses are simulated as a steady cut. Real faults can grow slowly or come and go.
- The 71 trials overlap in time, so 89% describes this winter, not a guaranteed rate.
- Losses under 8% are mostly missed.
- The 2020 months were also part of the earlier forecasting tests, so I had seen that data before. No setting of the monitoring study was chosen on it.
- No weather forecasts are used as inputs, which is the main thing a 6-hour forecast is missing.
