# Household Energy Forecasting and Anomaly Detection

[![CI](https://github.com/ASSIAbouamir/energy-forecasting-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/ASSIAbouamir/energy-forecasting-anomaly/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-orange)

Forecasts a home's electricity use up to 72 hours ahead and flags unusual consumption, with an interactive Streamlit app. [Version française](README.fr.md)

- [Overview](#overview)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Results](#results)
- [Methodology](#methodology)
- [Limitations](#limitations)

## Overview

Household consumption changes from hour to hour, which makes it hard to plan and hard to spot problems. This project covers the whole path, from raw minute-level readings to an app:

- **Forecasting:** an LSTM, compared with Prophet and a "same as last week" baseline
- **Anomaly detection:** Isolation Forest with an adjustable detection rate
- **App:** history, detected anomalies and forecasts from 1 to 72 hours

![Anomalies detected on hourly power, 2006 to 2010](anomaly_results/anomalies_plot.png)

## Architecture

```mermaid
flowchart LR
    A[UCI dataset<br/>1 reading per minute] --> B[Interpolation<br/>hourly average]
    B --> C[Calendar features]
    C --> D[LSTM]
    C --> E[Prophet]
    C --> F[Weekly baseline]
    C --> G[Isolation Forest]
    D --> H[Same dates, same horizon<br/>RMSE and MAE]
    E --> H
    F --> H
    D --> I[Streamlit app]
    G --> I
```

| Path | Role |
| --- | --- |
| `src/config.py` | Paths and settings |
| `src/data_loader.py` | Loading and hourly aggregation |
| `src/forecasting_model.py` | LSTM and Prophet |
| `src/evaluation.py` | Time split, forecasting and fair comparison |
| `src/train_forecast.py` | Training and comparison |
| `src/anomaly_detector.py`, `src/detect_anomalies.py` | Anomaly detection |
| `src/app.py` | Streamlit app |
| `checkpoints/` | Trained LSTM and its loss curve |
| `notebooks/01_EDA.ipynb` | Data exploration |
| `docs/rapport.fr.md` | Original project report, in French |

## Quick start

```bash
git clone https://github.com/ASSIAbouamir/energy-forecasting-anomaly.git
cd energy-forecasting-anomaly
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Data

The project uses [Individual Household Electric Power Consumption](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption) from the UCI repository: 2,075,259 readings, one per minute, from December 2006 to November 2010.

Download it and place `household_power_consumption.txt` in `data/`. To keep it elsewhere, set `ENERGY_DATA_PATH` to its full path.

### Run

```bash
streamlit run src/app.py                      # interactive app
python src/train_forecast.py --skip-training  # compare models with the saved LSTM
python src/train_forecast.py                  # retrain (replaces the saved LSTM), then compare
python src/detect_anomalies.py                # rebuild the anomaly plot
```

## Results

The 48-hour comparison has to be run again. The earlier figures are kept here for transparency:

| Model | RMSE | MAE | What was measured |
| --- | --- | --- | --- |
| LSTM | 0.50 kW | 0.37 kW | One hour ahead, over the whole test period |
| Prophet | 0.73 kW | 0.63 kW | Invalid: forecasts for April 2010 compared with values from November 2010 |

**These two rows cannot be compared**, so they do not show that one model beats the other. `src/train_forecast.py` now tests every model on the same dates and writes the scores to `results/forecast_comparison.json`.

<details>
<summary>LSTM training curve</summary>

![Training and validation loss](checkpoints/loss_curve.png)

</details>

## Methodology

1. **Preparation.** Missing minutes (1.25 %) are interpolated, then averaged into 34,589 hourly rows. Hour, weekday, month and weekend are added.
2. **Split.** Chronological: 70 % training, 15 % validation, 15 % test.
3. **LSTM.** Reads the previous 48 hours of 10 features. Two layers (64 and 32 units), dropout, Adam, early stopping. It predicts one hour, then moves forward step by step.
4. **Prophet.** Yearly, weekly and daily seasonality, with French holidays. Refitted at each start date.
5. **Comparison.** 48-hour forecasts from 20 dates spread over the test period. Each model sees only earlier data.
6. **Anomalies.** Isolation Forest on standardised power, reactive power, voltage and current.

## Limitations

- The data comes from a single home in France, so results may not transfer to others.
- When forecasting several hours, the LSTM reuses the last known electrical readings, because future ones are unknown.
- Interpolation also fills long gaps, which creates artificial values.
- There are no labelled anomalies, so detection quality cannot be measured.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

## Roadmap

- [ ] Run the corrected comparison and publish the scores
- [ ] Give past consumption to the LSTM as an input
- [ ] Add weather data
- [ ] Package the app with Docker

## Author

**Assia Bouamir** · [GitHub](https://github.com/ASSIAbouamir) · [LinkedIn](https://www.linkedin.com/in/assiabouamir)

No license has been chosen yet, so all rights are reserved for now.
