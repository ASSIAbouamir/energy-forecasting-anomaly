"""Train the LSTM, then compare it with Prophet and a naive baseline.

python src/train_forecast.py                  # train and compare
python src/train_forecast.py --skip-training  # compare the saved model
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    CHECKPOINT_PATH,
    FEATURES,
    HORIZON,
    LOOKBACK,
    LOSS_CURVE_PATH,
    RAW_PATH,
    RESULTS_PATH,
    TEST_RATIO,
    VAL_RATIO,
)
from data_loader import load_raw, preprocess_hourly
from evaluation import (
    create_sequences,
    recursive_forecast,
    rolling_origin_evaluation,
    seasonal_naive,
    time_split,
)
from forecasting_model import build_lstm, get_lstm_callbacks, load_lstm, prophet_forecast

BATCH_SIZE = 64


def plot_history(history, save_path) -> None:
    """Save the training and validation loss curves."""
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.title("Training vs validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def train(df_train, df_val, epochs: int, seed: int):
    """Train the LSTM and return the best model on the validation set."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    model = build_lstm(input_shape=(LOOKBACK, len(FEATURES)))
    history = model.fit(
        *create_sequences(df_train, LOOKBACK),
        validation_data=create_sequences(df_val, LOOKBACK),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=get_lstm_callbacks(checkpoint_path=CHECKPOINT_PATH),
    )
    plot_history(history, LOSS_CURVE_PATH)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", default=RAW_PATH, help="path to household_power_consumption.txt")
    parser.add_argument("--skip-training", action="store_true", help="use checkpoints/lstm_best.h5")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--origins", type=int, default=20, help="number of forecast start dates")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = preprocess_hourly(load_raw(args.data))
    df_train, df_val, df_test = time_split(df, TEST_RATIO, VAL_RATIO)
    print(f"Hours: train={len(df_train)}, validation={len(df_val)}, test={len(df_test)}")

    if args.skip_training:
        model = load_lstm(CHECKPOINT_PATH, (LOOKBACK, len(FEATURES)))
    else:
        model = train(df_train, df_val, args.epochs, args.seed)

    scores = rolling_origin_evaluation(
        df,
        test_start=len(df_train) + len(df_val),
        forecasters={
            "seasonal_naive": seasonal_naive,
            "prophet": prophet_forecast,
            "lstm": lambda history, horizon: recursive_forecast(model, history, horizon, LOOKBACK),
        },
        horizon=HORIZON,
        n_origins=args.origins,
    )

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    report = {"horizon_hours": HORIZON, "origins": args.origins, "seed": args.seed, "scores": scores}
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    for name, score in scores.items():
        print(f"{name:15s} RMSE={score['rmse_kw']:.3f} kW  MAE={score['mae_kw']:.3f} kW")
    print(f"Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
