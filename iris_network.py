"""Train an Iris classifier with explicit NumPy backpropagation.

Run: python iris_network.py
Outputs: artifacts/metrics.json, training.png, confusion_matrix.png, model.npz
"""

import argparse
import json
import os
from pathlib import Path

# Keep the plotting cache beside the project for restricted Windows environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class NeuralNetwork:
    """4 inputs -> 12 tanh hidden neurons -> 3 softmax outputs by default."""

    def __init__(self, inputs=4, hidden=12, outputs=3, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2 / (inputs + hidden)), (inputs, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, np.sqrt(2 / (hidden + outputs)), (hidden, outputs)),
            "b2": np.zeros(outputs),
        }

    def forward(self, x):
        p = self.params
        hidden = np.tanh(x @ p["W1"] + p["b1"])
        logits = hidden @ p["W2"] + p["b2"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return hidden, log_probs

    def loss(self, x, y):
        _, log_probs = self.forward(x)
        return float(-log_probs[np.arange(len(y)), y].mean())

    def gradients(self, x, y):
        hidden, log_probs = self.forward(x)
        # Cross-entropy + softmax derivative: (probability - one_hot) / N.
        delta_output = np.exp(log_probs)
        delta_output[np.arange(len(y)), y] -= 1
        delta_output /= len(y)
        # Chain rule through the output weights and tanh derivative.
        delta_hidden = (delta_output @ self.params["W2"].T) * (1 - hidden**2)
        return {
            "W1": x.T @ delta_hidden,
            "b1": delta_hidden.sum(axis=0),
            "W2": hidden.T @ delta_output,
            "b2": delta_output.sum(axis=0),
        }

    def predict(self, x):
        return self.forward(x)[1].argmax(axis=1)


def check_gradients(model, x, y, epsilon=1e-5):
    """Check every analytic derivative against central finite differences."""
    analytical = model.gradients(x, y)
    worst = 0.0
    for name, values in model.params.items():
        numerical = np.zeros_like(values)
        for index in np.ndindex(values.shape):
            original = values[index]
            try:
                values[index] = original + epsilon
                above = model.loss(x, y)
                values[index] = original - epsilon
                below = model.loss(x, y)
            finally:
                values[index] = original
            numerical[index] = (above - below) / (2 * epsilon)
        np.testing.assert_allclose(analytical[name], numerical, rtol=1e-5, atol=1e-7)
        worst = max(worst, float(np.max(np.abs(analytical[name] - numerical))))
    return worst


def train(model, x_train, y_train, x_val, y_val, epochs, learning_rate, patience):
    history = {"train_loss": [], "validation_loss": [], "train_accuracy": [], "validation_accuracy": []}
    best_loss = float("inf")
    best_params = None
    best_epoch = 0
    stale = 0
    for epoch in range(1, epochs + 1):
        gradients = model.gradients(x_train, y_train)
        for name in model.params:
            model.params[name] -= learning_rate * gradients[name]
        train_loss = model.loss(x_train, y_train)
        validation_loss = model.loss(x_val, y_val)
        if not np.isfinite(train_loss + validation_loss):
            raise ValueError("Training diverged. Try a smaller learning rate.")
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)
        history["train_accuracy"].append(float(np.mean(model.predict(x_train) == y_train)))
        history["validation_accuracy"].append(float(np.mean(model.predict(x_val) == y_val)))
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_params = {name: value.copy() for name, value in model.params.items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.params = best_params
    return history, best_epoch


def save_plots(history, matrix, labels, best_epoch, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    for ax, metric, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy")):
        ax.plot(epochs, history[f"train_{metric}"], label="Training")
        ax.plot(epochs, history[f"validation_{metric}"], label="Validation")
        ax.axvline(best_epoch, color="gray", linestyle="--", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=title, title=title)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot = ax.imshow(matrix, cmap="Blues", vmin=0)
    fig.colorbar(plot, ax=ax, label="Samples")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted class", ylabel="True class", title="Held-out test confusion matrix")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, patience and learning-rate must be positive and finite")

    iris = load_iris()
    # 60% training, 20% validation, 20% testing, preserving species proportions.
    train_val_idx, test_idx = train_test_split(
        np.arange(len(iris.target)), test_size=0.2, stratify=iris.target, random_state=args.seed
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.25, stratify=iris.target[train_val_idx], random_state=args.seed
    )
    scaler = StandardScaler().fit(iris.data[train_idx])
    x_train, x_val, x_test = [scaler.transform(iris.data[idx]) for idx in (train_idx, val_idx, test_idx)]
    y_train, y_val, y_test = [iris.target[idx] for idx in (train_idx, val_idx, test_idx)]
    model = NeuralNetwork(seed=args.seed)
    gradient_error = check_gradients(model, x_train[:8], y_train[:8])
    initial_loss = model.loss(x_train, y_train)
    history, best_epoch = train(model, x_train, y_train, x_val, y_val,
                                args.epochs, args.learning_rate, args.patience)
    # Test labels are first used for evaluation after model selection is complete.
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=np.arange(3))
    report = classification_report(y_test, predictions, labels=np.arange(3),
                                   target_names=iris.target_names, output_dict=True, zero_division=0)
    metrics = {
        "seed": args.seed,
        "architecture": [4, 12, 3],
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "max_epochs": args.epochs,
        "split_sizes": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "split_indices": {"train": train_idx.tolist(), "validation": val_idx.tolist(), "test": test_idx.tolist()},
        "epochs_run": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "gradient_check_max_absolute_error": gradient_error,
        "initial_training_loss": initial_loss,
        "selected_training_loss": model.loss(x_train, y_train),
        "selected_validation_loss": model.loss(x_val, y_val),
        "test_loss": model.loss(x_test, y_test),
        "test_accuracy": accuracy_score(y_test, predictions),
        "majority_class_baseline_accuracy": float(np.mean(y_test == np.bincount(y_train).argmax())),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "class_names": iris.target_names.tolist(),
        "test_predictions": predictions.tolist(),
        "test_targets": y_test.tolist(),
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    np.savez(output / "model.npz", **model.params, scaler_mean=scaler.mean_,
             scaler_scale=scaler.scale_, class_names=iris.target_names, feature_names=iris.feature_names)
    save_plots(history, matrix, iris.target_names, best_epoch, output)
    print(f"Gradient check passed (max absolute error: {gradient_error:.2e})")
    print(f"Split: {len(train_idx)} training / {len(val_idx)} validation / {len(test_idx)} test")
    print(f"Selected epoch: {best_epoch} of {len(history['train_loss'])}")
    print(f"Training loss: {initial_loss:.4f} -> {metrics['selected_training_loss']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.2%}; test loss: {metrics['test_loss']:.4f}")
    print(classification_report(y_test, predictions, target_names=iris.target_names, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):\n", matrix)
    print(f"Saved outputs to {output.resolve()}")


if __name__ == "__main__":
    main()
