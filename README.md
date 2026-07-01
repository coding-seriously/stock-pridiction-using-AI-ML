# ChronoQuant: ML-Driven Stock Trend Predictor & Live Bot

An end-to-end quantitative trading framework that trains a machine learning pipeline (`XGBoost` / `Random Forest`) optimized via Bayesian search (`Optuna`) to forecast multi-day stock price shifts. It includes custom class-imbalance penalty matrices, a probability-filtered execution layer, vectorized portfolio tracking simulation, and a live production engine ready for paper trading.

---

## 🚀 Key Framework Features

* **Advanced Feature Engineering:** Computes multi-period lookback rolling indicators including Trend Averages (SMA-10, SMA-50) and Momentum/Overbought channels (RSI-14).
* **Dynamic Sample Weight Balancing:** Calculates a customized inverse penalty matrix directly from asset historical trends to neutralize strong structural market biases.
* **Hyperparameter Optimization:** Utilizes automated Optuna tuning trials to minimize cross-entropy loss over time-series data splits.
* **Confidence Probability Filtering:** Rejects ambiguous predictions via a user-defined threshold ($> 45\%$ class confidence) to eliminate noise and structural false-positives.
* **Vectorized Account Simulator:** Mimics real-world institutional execution by smoothing overlapping holding windows using a continuous rebalancing layout instead of treating signals as isolated day trades.
* **Alpaca Live Gateway Client:** Pre-configured paper-trading execution pipeline to fetch fresh ticks, evaluate features on-the-fly, and submit orders directly to a simulated brokerage sandbox.

---

## 🛠️ Project Structure

* `train_pipeline.py` / `notebook.ipynb` — Handles ingestion, feature extraction, hyperparameter discovery, and final model serialization.
* `demo_bot.py` — The live execution node designed to run daily before the market close.
* `stock_model.pkl` — The saved serial artifact containing the fully trained model weights and parameter configurations.

---

## 📦 How to Save & Download the Model (.pkl)

The model needs to be exported (serialized) from your training pipeline so that independent automation files can access its predictive intelligence. 

Add this code snippet to the absolute bottom of your model training sequence to download your weights file:

```python
import joblib

# Target designation for your final trained model variable
model_filename = "stock_model.pkl"

# Write the model architecture and optimization parameters to disk
joblib.dump(optimized_model, model_filename)

print(f"📦 Model successfully saved and downloaded as '{model_filename}'!")
