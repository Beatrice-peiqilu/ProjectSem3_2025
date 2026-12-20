from pathlib import Path
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import regularizers
import tensorflow as tf

SEED = 42
LOOKBACK = 24
HORIZON = 12
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed_data.csv"
METRICS_PATH = ROOT / "data" / "model_metrics.csv"
EXAMPLE_PATH = ROOT / "data" / "example_forecast.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = ["soil_moisture_norm", "temperature_norm", "humidity_norm"]
TARGET_COL = "soil_moisture_norm"

df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
features = df[FEATURE_COLS].to_numpy(dtype=float)
target = df[TARGET_COL].to_numpy(dtype=float)

x_windows = []
y_windows = []
target_start_indices = []

for target_start in range(LOOKBACK, len(df) - HORIZON + 1):
    x_windows.append(features[target_start - LOOKBACK:target_start])
    y_windows.append(target[target_start:target_start + HORIZON])
    target_start_indices.append(target_start)

x_data = np.asarray(x_windows, dtype=float)
y_data = np.asarray(y_windows, dtype=float)
target_start_indices = np.asarray(target_start_indices, dtype=int)

train_end = int(len(x_data) * 0.70)
val_end = int(len(x_data) * 0.85)

x_train, y_train = x_data[:train_end], y_data[:train_end]
x_val, y_val = x_data[train_end:val_end], y_data[train_end:val_end]
x_test, y_test = x_data[val_end:], y_data[val_end:]

linear_model = LinearRegression()
linear_model.fit(x_train.reshape(len(x_train), -1), y_train)
linear_pred_norm = linear_model.predict(
    x_test.reshape(len(x_test), -1)
)

SEEDS = [42, 2024, 2026]
all_histories = []
lstm_predictions = []

def build_lstm_model(seed):
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        keras.Input(shape=(LOOKBACK, len(FEATURE_COLS))),
        keras.layers.LSTM(
            16,
            kernel_regularizer=regularizers.l2(0.001),
        ),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(
            HORIZON,
            kernel_regularizer=regularizers.l2(0.001),
        ),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
    )
    return model

for seed in SEEDS:
    tf.keras.backend.clear_session()
    model = build_lstm_model(seed)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=20,
            min_delta=1e-4,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=120,
        batch_size=16,
        verbose=0,
        callbacks=callbacks,
    )
    all_histories.append(history.history)
    lstm_predictions.append(model.predict(x_test, verbose=0))
    print(f"Finished LSTM seed {seed},epochs={len(history.history['loss'])}")

lstm_pred_norm = np.mean(lstm_predictions, axis=0)

soil_min = df["soil_moisture_denoised"].min()
soil_max = df["soil_moisture_denoised"].max()

def denormalize(values):
    return values * (soil_max - soil_min) + soil_min

y_test_real = denormalize(y_test)
linear_pred = denormalize(linear_pred_norm)
lstm_pred = denormalize(lstm_pred_norm)

def get_metrics(y_true, y_pred):
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    return {
        "MAE": mean_absolute_error(true_flat, pred_flat),
        "RMSE": float(np.sqrt(mean_squared_error(true_flat, pred_flat))),
        "R2": r2_score(true_flat, pred_flat),
    }

metrics = pd.DataFrame([
    {"model": "Linear Regression", **get_metrics(y_test_real, linear_pred)},
    {"model": "LSTM", **get_metrics(y_test_real, lstm_pred)},
])
metrics.to_csv(METRICS_PATH, index=False)

window_errors = (
    np.mean(np.abs(y_test_real - linear_pred), axis=1)
    + np.mean(np.abs(y_test_real - lstm_pred), axis=1)
)
example_index = int(np.argsort(window_errors)[len(window_errors) // 2])
target_start = target_start_indices[val_end + example_index]
forecast_times = df["timestamp"].iloc[target_start:target_start + HORIZON]

example_df = pd.DataFrame({
    "timestamp": forecast_times.to_numpy(),
    "actual_soil_moisture": y_test_real[example_index],
    "linear_prediction": linear_pred[example_index],
    "lstm_prediction": lstm_pred[example_index],
})
example_df.to_csv(EXAMPLE_PATH, index=False)

def plot_forecast(actual, predictions, labels, title, output_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(forecast_times, actual, marker="o", linewidth=2, label="Actual")
    for prediction, label in zip(predictions, labels):
        ax.plot(forecast_times, prediction, marker="o", linewidth=2, label=label)
    ax.set_title(title)
    ax.set_xlabel("Forecast Time")
    ax.set_ylabel("Soil Moisture (m³/m³)")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

plot_forecast(
    y_test_real[example_index],
    [linear_pred[example_index]],
    ["Linear Regression"],
    "12-Hour Soil Moisture Forecast: Linear Regression",
    FIG_DIR / "04_linear_regression_forecast.png",
)

plot_forecast(
    y_test_real[example_index],
    [lstm_pred[example_index]],
    ["LSTM"],
    "12-Hour Soil Moisture Forecast: LSTM",
    FIG_DIR / "05_lstm_forecast.png",
)

plot_forecast(
    y_test_real[example_index],
    [linear_pred[example_index], lstm_pred[example_index]],
    ["Linear Regression", "LSTM"],
    "12-Hour Forecast Comparison",
    FIG_DIR / "06_model_comparison.png",
)

min_epochs = min(len(item["loss"]) for item in all_histories)
train_loss = np.mean(
    [item["loss"][:min_epochs] for item in all_histories],
    axis=0,
)
val_loss = np.mean(
    [item["val_loss"][:min_epochs] for item in all_histories],
    axis=0,
)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_loss, label="Training Loss")
ax.plot(val_loss, label="Validation Loss")
ax.set_title("LSTM Ensemble Training and Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "07_lstm_training_loss.png", dpi=180)
plt.close(fig)
hours = np.arange(1, HORIZON + 1)
linear_mae = np.mean(np.abs(y_test_real - linear_pred), axis=0)
lstm_mae = np.mean(np.abs(y_test_real - lstm_pred), axis=0)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(hours, linear_mae, marker="o", label="Linear Regression")
ax.plot(hours, lstm_mae, marker="o", label="LSTM")
ax.set_title("Forecast Error by Horizon")
ax.set_xlabel("Forecast Horizon (hours)")
ax.set_ylabel("Mean Absolute Error")
ax.set_xticks(hours)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "08_error_by_horizon.png", dpi=180)
plt.close(fig)

hours = np.arange(1, HORIZON + 1)
mean_actual = y_test_real.mean(axis=0)
mean_linear = linear_pred.mean(axis=0)
mean_lstm = lstm_pred.mean(axis=0)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(hours, mean_actual, marker="o", label="Average Actual")
ax.plot(hours, mean_linear, marker="o", label="Average Linear Regression")
ax.plot(hours, mean_lstm, marker="o", label="Average LSTM")
ax.set_title("Average 12-Hour Forecast Across Test Windows")
ax.set_xlabel("Forecast Horizon (hours)")
ax.set_ylabel("Average Soil Moisture (m³/m³)")
ax.set_xticks(hours)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "09_average_forecast_by_horizon.png", dpi=180)
plt.close(fig)

print("Samples:", len(x_data))
print("Train/Validation/Test:", len(x_train), len(x_val), len(x_test))
print("\nModel Performance:")
print(metrics.to_string(index=False))
print("\nSaved:", METRICS_PATH)
print("Saved:", EXAMPLE_PATH)