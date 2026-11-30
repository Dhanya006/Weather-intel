# WeatherIntel AI

Experimental weather forecasting, predictive analytics and travel intelligence using machine learning and multi-agent AI.

## Overview

WeatherIntel AI combines historical meteorological data, machine learning, external weather forecasts and agentic intelligence to provide transparent weather predictions and intelligent travel recommendations.

The platform analyses ten years of historical weather data across five cities:

- Bengaluru, India
- Mumbai, India
- Hanoi, Vietnam
- Da Nang, Vietnam
- Ho Chi Minh City, Vietnam

## Architecture

Open-Meteo API → Data Preprocessing → Feature Engineering → Random Forest / XGBoost → Multi-model Forecast Comparison → LangGraph Multi-agent Analysis → Streamlit Dashboard.

The system supports live weather retrieval, local model inference, automated tool selection, execution retries, partial failure recovery and optional LLM-generated explanations.

A rule-based supervisor enables zero-token workflow execution without requiring a language model.

## Technology

Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, LangGraph, Groq, Open-Meteo API, Streamlit and Plotly.

## Dataset

| Parameter | Details |
| :--- | ---: |
| Historical period | 2016–2025 |
| Supported cities | 5 |
| Hourly weather records | 438,360 |
| Aggregated daily records | 18,265 |
| Final ML samples | 18,230 |
| Engineered input features | 45 |
| Prediction targets | 6 |
| Trained ML models | 12 |
| Hyperparameter experiments | 27 |

### Dataset Partitioning

| Partition | Period | Samples |
| :--- | :---: | ---: |
| Training | 2016–2022 | 12,750 |
| Validation | 2023 | 1,825 |
| Testing | 2024–2025 | 3,655 |

Chronological partitioning preserves temporal ordering and prevents training on future target values.

## Model Evaluation

### Rainfall Classification

Rain is defined as daily precipitation of at least 1 mm.

| Metric | Persistence | Random Forest | XGBoost |
| :--- | ---: | ---: | ---: |
| Accuracy | 82.68% | 83.86% | **84.62%** |
| Precision | 82.58% | 83.06% | **83.74%** |
| Recall | 82.63% | 84.88% | **85.76%** |
| F1 Score | 0.8261 | 0.8396 | **0.8474** |
| ROC-AUC | 0.8268 | 0.9177 | **0.9214** |
| Brier Score | 0.1732 | 0.1155 | **0.1121** |

XGBoost achieved the highest classification accuracy and lowest Brier Score on the held-out test dataset.

### Weather Parameter Regression

Mean Absolute Error (MAE) on the 2024–2025 test dataset:

| Prediction Target | Persistence | Random Forest | XGBoost | Improvement |
| :--- | ---: | ---: | ---: | ---: |
| Rainfall (mm) | 5.3651 | 4.9234 | 4.8818 | 9.01% |
| Minimum temperature (°C) | 0.7292 | 0.6133 | 0.5963 | 18.23% |
| Maximum temperature (°C) | 1.0897 | 1.0515 | 1.0296 | 5.52% |
| Humidity (%) | 3.7905 | 3.6793 | 3.6645 | 3.32% |
| Wind speed (km/h) | 1.8562 | 1.7418 | 1.7334 | 6.62% |

Improvement represents the percentage reduction in XGBoost MAE compared with the persistence baseline.

Both machine learning approaches reduced test MAE across all five regression targets.

Rainfall quantity prediction remains challenging, with an XGBoost test R² of 0.3465.

## Multi-Agent Architecture

| Component | Responsibility |
| :--- | :--- |
| Supervisor | Intent detection, tool selection and dependency resolution |
| Data Retrieval | Live weather and supplementary meteorological information |
| ML Prediction Engine | Random Forest, XGBoost and persistence predictions |
| Forecast Comparison | Comparison with ECMWF and GFS forecasts |
| Forecast Analysis | Model agreement, statistical spread and consistency checks |
| Weather Risk Analysis | Project-defined weather screening indicators |
| Travel Advisory | Packing recommendations and outdoor suitability |
| Explanation Agent | Rule-based and optional LLM-generated explanations |

The LangGraph workflow supports conditional execution, bounded retries, dependency checks and graceful degradation when individual tools fail.

## Workflow Evaluation

| Validation Scenario | Result |
| :--- | :---: |
| Complete weather analysis | Passed |
| Transient API failure recovery | Passed |
| Persistent external forecast failure | Passed |
| Internal ML prediction failure | Passed |
| Future-date forecast routing | Passed |
| Invalid date handling | Passed |
| LLM failure and rule-based fallback | Passed |

**Backend workflow tests passed: 7/7**

Standard execution requires zero LLM tokens. AI-enhanced execution supports selectable language models and session-level token tracking.

## Features

- Live weather conditions and seven-day external forecasts
- Hourly temperature, rainfall, humidity, wind and UV visualisation
- Comparison of five forecasting methods
- Twelve trained machine learning models
- Forecast disagreement and statistical spread analysis
- Historical rainfall and temperature trends
- Seasonal heatmaps and weather correlation analysis
- Weather-informed packing recommendations
- Outdoor activity suitability and travel precautions
- AI weather assistant with optional LLM explanations
- Agent execution logs, retries and token tracking
- Interactive research and model evaluation dashboard

## Dashboard

The Streamlit dashboard contains eight interactive sections:

1. Overview
2. Live Weather & Forecast
3. Model Comparison
4. Historical Analytics
5. Travel Intelligence
6. AI Weather Assistant
7. Agent Activity
8. Research Lab

The interface uses pastel glass-inspired styling and interactive Plotly visualisations.

## Run Locally

Python 3.13 is recommended.

### 1. Create a Virtual Environment

From the project root, using Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install pandas==2.2.3 numpy==2.4.6 scikit-learn==1.6.1 xgboost==3.4.1 joblib==1.6.0
pip install requests requests-cache streamlit plotly groq langgraph python-dotenv
```

### 3. Configure the API Key

For optional AI-enhanced execution, create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key_here
```

Standard rule-based execution does not require a Groq API key.

### 4. Launch the Dashboard

```powershell
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

## Required Research Artifacts

Large historical datasets and trained model files are not currently included in this repository due to file-size constraints.

Full local execution requires the exported model artifacts in `models/` and the relevant historical datasets in `data/processed/`.

The repository contains the source code, model metadata and exported research evaluation results.

## Scientific Limitations

- Historical weather data is derived from meteorological reanalysis rather than independently collected weather station observations.
- Custom ML models currently support one-day-ahead prediction from completed daily weather records.
- Seven-day forecasts are supplied by external meteorological models.
- Historical model performance does not guarantee equivalent real-time forecasting accuracy.
- ECMWF and GFS forecasts are accessed through Open-Meteo and are not necessarily independent information sources.
- Forecast agreement and statistical spread are not calibrated confidence intervals or measures of forecast accuracy.
- Historical accuracy benchmarking against ECMWF and GFS has not yet been completed.
- Weather risk indicators and outdoor suitability windows are prototype heuristics.
- Travel recommendations do not replace official meteorological warnings.

## Future Development

- Direct multi-horizon machine learning forecasting
- Independent validation using weather station observations
- Historical benchmarking against external weather forecasts
- Controlled comparison of agentic and fixed execution workflows
- Improved forecast uncertainty estimation
- Expansion to additional geographical regions
- Cloud deployment and reproducible model artifact distribution

## Data Attribution

Historical weather data and external forecasts are accessed through [Open-Meteo](https://open-meteo.com/).

External meteorological forecast models include ECMWF and GFS.

## Contributors

| Developer | Contribution |
| :--- | :--- |
| [Saidhanya V](https://github.com/Dhanya006) | Data collection, preprocessing, feature engineering, multi-agent architecture, API integration and dashboard development |
| [Srisharada K](https://github.com/SHAR36-36) |   research evaluation |

## Project Status

Experimental research prototype developed using freely accessible tools and services.

Machine learning training, historical evaluation, backend workflow validation and dashboard implementation have been completed.

Full frontend validation, multi-day ML forecasting and independent meteorological benchmarking remain areas of ongoing development.

This project is intended for educational and research purposes and is not a substitute for official weather forecasting or emergency warning systems.
