"""Train a mask-conditioned residual adapter that preserves clean CLA outputs.

The frozen CLA receives the same concentration tensor as before.  A separate
binary availability mask drives a small residual head.  Its correction is
multiplied by the missing fraction, so the adapter is mathematically identical
to the frozen model when every observation is available.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf


REV = Path(__file__).resolve().parent
ROOT = REV.parent
OUT = REV / 'results'
FIG = REV / 'figures'
MODEL_OUT = REV / 'models'
for path in (OUT, FIG, MODEL_OUT):
    path.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'code'))
from data_pipeline import load_dataset, InputTransformer, TargetTransformer
import zipfile, json

SEEDS = (42, 43, 44)
LABELS = ["Rate_1", "Rate_2", "Rate_3", "Rate_4", "X", "Y", "Z"]


def persistent_masks(n_samples: int, rng: np.random.Generator, probabilities=(0.0, 0.0, 0.10, 0.20, 0.40)) -> np.ndarray:
    masks = np.ones((n_samples, 12, 136), dtype=np.float32)
    for row, fraction in enumerate(rng.choice(np.asarray(probabilities), size=n_samples)):
        count = int(round(float(fraction) * 136))
        if count:
            removed = rng.choice(136, size=count, replace=False)
            masks[row, :, removed] = 0.0
    return masks


def build_adapter(frozen: tf.keras.Model) -> tf.keras.Model:
    frozen.trainable = False
    concentration = tf.keras.layers.Input((12, 136), name="concentration")
    availability = tf.keras.layers.Input((12, 136), name="availability")
    baseline = frozen(concentration, training=False)
    if isinstance(baseline, (list, tuple)):
        baseline = baseline[0]
    mask_vector = tf.keras.layers.Flatten(name="mask_flatten")(availability)
    mask_vector = tf.keras.layers.Dense(64, activation="relu", name="mask_dense_1")(mask_vector)
    mask_vector = tf.keras.layers.Dense(32, activation="relu", name="mask_dense_2")(mask_vector)
    missing = tf.keras.layers.Lambda(
        lambda value: 1.0 - tf.reduce_mean(value, axis=(1, 2), keepdims=False),
        output_shape=(),
        name="missing_fraction",
    )(availability)
    missing = tf.keras.layers.Reshape((1,), name="missing_fraction_column")(missing)
    features = tf.keras.layers.Concatenate(name="adapter_features")([baseline, mask_vector, missing])
    correction = tf.keras.layers.Dense(64, activation="relu", name="adapter_dense")(features)
    correction = tf.keras.layers.Dense(7, name="adapter_correction")(correction)
    correction = tf.keras.layers.Multiply(name="zero_on_complete_data")([correction, missing])
    output = tf.keras.layers.Add(name="mask_adjusted_targets")([baseline, correction])
    return tf.keras.Model([concentration, availability], output, name="CLA_mask_residual_adapter")


def task_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "release_rate": float(np.mean(np.abs(np.log10(y_pred[:, :4]) - np.log10(y_true[:, :4])))),
        "horizontal_location": float(np.mean(np.sqrt(np.sum((y_pred[:, 4:6] - y_true[:, 4:6]) ** 2, axis=1)))),
        "release_height": float(np.mean(np.abs(np.log10(y_pred[:, 6]) - np.log10(y_true[:, 6])))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument('--train',action='store_true',help='Train new adapters in a clean copy')
    args = parser.parse_args()
    if args.plot_only:
        plot(pd.read_csv(REV / "reference" / "mask_residual_summary.csv"))
        return
    tf.get_logger().setLevel("ERROR")
    data = load_dataset(ROOT / 'data/simulated/data_s3.csv.gz', 12, 136, LABELS)
    split = np.load(REV / 'runs/design.npz')
    assert np.array_equal(data.y,split['truth'])
    train_idx, val_idx, test_idx = split["train"], split["validation"], split["test"]
    transformers = dict(input=InputTransformer().fit(data.X[train_idx]), target=TargetTransformer(LABELS).fit(data.y[train_idx]))
    masks = pd.read_csv(REV / 'structured_outage_masks.csv')
    fixed = {
        "clean": np.ones(136, np.float32),
        "outer_arc_outage": 1.0 - masks.radial_outer_removed.to_numpy(np.float32),
        "azimuth_Q3_outage": 1.0 - masks.azimuth_q3_removed.to_numpy(np.float32),
    }
    rows, history_rows = [], []
    for seed in SEEDS:
        tf.keras.utils.set_random_seed(seed + 50000)
        checkpoint = MODEL_OUT / f'CLA_mask_residual_seed_{seed}.keras'
        # Rebuild the explicit mask branch in code. Load only tensor values into it.
        with zipfile.ZipFile(checkpoint) as z:
            layers = json.loads(z.read("config.json"))["config"]["layers"]
        frozen = tf.keras.Model.from_config(next(l["config"] for l in layers if l["name"]=="CLA" and l["class_name"]=="Functional"))
        adapter = build_adapter(frozen)
        adapter.load_weights(checkpoint)
        if args.train:
            adapter = build_adapter(frozen)
            adapter.compile(optimizer=tf.keras.optimizers.Adam(3.0e-4), loss="mae")
            train_mask = persistent_masks(len(train_idx), np.random.default_rng(seed + 51000))
            val_mask = persistent_masks(len(val_idx), np.random.default_rng(seed + 52000))
            x_train = transformers["input"].transform(data.X[train_idx] * train_mask)
            x_val = transformers["input"].transform(data.X[val_idx] * val_mask)
            y_train = transformers["target"].transform(data.y[train_idx])
            y_val = transformers["target"].transform(data.y[val_idx])
            history = adapter.fit(
                [x_train, train_mask],
                y_train,
                validation_data=([x_val, val_mask], y_val),
                epochs=20,
                batch_size=128,
                callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, min_delta=1e-4)],
                verbose=2,
            )
            for epoch, (loss, val_loss) in enumerate(zip(history.history["loss"], history.history["val_loss"]), start=1):
                history_rows.append({"seed": seed, "epoch": epoch, "loss": loss, "val_loss": val_loss})
            adapter.save(OUT / f"CLA_mask_residual_seed_{seed}.keras")

        random40 = persistent_masks(len(test_idx), np.random.default_rng(seed + 53000), probabilities=(0.40,))
        conditions = {
            **{name: np.broadcast_to(value[None, None, :], (len(test_idx), 12, 136)).copy() for name, value in fixed.items()},
            "random_40pct_outage": random40,
        }
        for condition, availability in conditions.items():
            scaled = transformers["input"].transform(data.X[test_idx] * availability)
            old_scaled = frozen.predict(scaled, batch_size=128, verbose=0)
            new_scaled = adapter.predict([scaled, availability], batch_size=128, verbose=0)
            old = transformers["target"].inverse_transform(old_scaled)
            new = transformers["target"].inverse_transform(new_scaled)
            for task, value in task_metrics(data.y[test_idx], old).items():
                rows.append({"seed": seed, "representation": "zero_fill_without_mask", "condition": condition, "task": task, "mean_error": value})
            for task, value in task_metrics(data.y[test_idx], new).items():
                rows.append({"seed": seed, "representation": "mask_residual_adapter", "condition": condition, "task": task, "mean_error": value})
        del frozen, adapter
        tf.keras.backend.clear_session()
    if args.train: pd.DataFrame(history_rows).to_csv(OUT / "mask_residual_training_history.csv", index=False, encoding="utf-8-sig")
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "mask_residual_metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    summary = raw.groupby(["representation", "condition", "task"]).mean_error.agg(["mean", "std"]).reset_index().rename(columns={"mean": "mean_error", "std": "sd_across_seeds"})
    clean = summary[summary.condition == "clean"][["representation", "task", "mean_error"]].rename(columns={"mean_error": "clean_error"})
    summary = summary.merge(clean, on=["representation", "task"])
    summary["error_ratio_vs_own_clean"] = summary.mean_error / summary.clean_error
    summary.to_csv(OUT / "mask_residual_summary.csv", index=False, encoding="utf-8-sig")
    plot(summary)
    print(summary.to_string(index=False))


def plot(summary: pd.DataFrame) -> None:
    mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "pdf.fonttype": 42, "axes.grid": False, "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white"})
    conditions = ["random_40pct_outage", "outer_arc_outage", "azimuth_Q3_outage"]
    tasks = ["release_rate", "horizontal_location", "release_height"]
    task_labels = ["Rate", "Location", "Height"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for axis, condition in zip(axes, conditions):
        for offset, representation, color, label in [
            (-0.5, "zero_fill_without_mask", "#C0702C", "Zero fill only"),
            (0.5, "mask_residual_adapter", "#2E5B88", "Mask adapter"),
        ]:
            block = summary[(summary.condition == condition) & (summary.representation == representation)].set_index("task").loc[tasks]
            x = np.arange(3) + offset * 0.36
            axis.bar(x, block.error_ratio_vs_own_clean, width=0.36, color=color, label=label)
        axis.axhline(1.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(3), task_labels, rotation=25)
        axis.set_title(condition.replace("_", " "))
        axis.grid(False)
        axis.minorticks_off()
        axis.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        axis.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        axis.tick_params(axis="both", which="major", direction="in", top=False, right=False, length=4, width=0.8)
        axis.tick_params(axis="both", which="minor", bottom=False, left=False, top=False, right=False)
    axes[0].set_ylabel("Error ratio relative to clean input")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(FIG / f"Fig_R1_mask_residual_adapter.{suffix}", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
