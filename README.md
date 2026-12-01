# Iris neural network

Classifies **setosa**, **versicolor**, and **virginica** from sepal length, sepal width,
petal length, and petal width (all in centimeters). The dataset is the 150-sample
Iris dataset bundled with scikit-learn; no separate data download is needed.

## Run

From this directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe 

```

The existing `.venv` can be reused. The implementation uses NumPy for all network
operations; scikit-learn supplies data, splitting, scaling, and evaluation only.

## Model and training

- Architecture: **4 inputs → 12 tanh neurons → 3 softmax outputs** (99 parameters).
- Objective: mean multiclass cross-entropy, calculated using stable log-softmax.
- Optimizer: full-batch gradient descent, learning rate 0.05.
- Backpropagation explicitly computes each weight and bias gradient with the chain
  rule. For softmax plus cross-entropy, the output derivative is
  `(probabilities - one_hot_labels) / batch_size`. The hidden derivative multiplies
  by the output weight transpose and `1 - tanh_activation**2`.
- Split: 90 training, 30 validation, and 30 test samples, stratified by species.
- Standardization learns its mean and scale from training data only.
- Seed: 42 for splits and initialization. Training runs for up to 5,000 epochs,
  stopping after 300 epochs without validation-loss improvement. The parameters
  with the lowest validation loss are restored before evaluating the test set.
- Every parameter's analytic gradient is checked against central finite
  differences before training; a mismatch fails the run.

Options are available with `python iris_network.py --help`.

## Outputs

The completed default run selected epoch **1,162** and stopped at epoch **1,462**.
Training cross-entropy fell from **1.0067** to **0.0506**. Held-out test accuracy was
**93.33% (28/30)**, test cross-entropy was **0.1204**, and macro F1 was **0.9333**.
Setosa precision/recall/F1 were all 1.00; versicolor and virginica each scored 0.90
for all three metrics. One versicolor was classified as virginica and one virginica
as versicolor. The gradient check's maximum absolute error was **1.54e-11**.

Verification also confirmed that the splits are disjoint and cover all 150
samples, and reloading the saved model reproduces every test prediction.

The `artifacts` directory contains:

- `metrics.json`: test accuracy, cross-entropy, per-species precision/recall/F1,
  macro and weighted averages, confusion matrix, baseline accuracy, configuration,
  split indices, and test predictions.
- `history.json`: training and validation losses and accuracies by epoch.
- `training.png`: learning curves with the selected epoch marked.
- `confusion_matrix.png`: test counts, with true classes on rows and predicted
  classes on columns.
- `model.npz`: selected parameters, training-data scaling statistics, feature
  names, and class names.

The test set is used only after model selection. A single 30-sample test set gives
a limited estimate of performance: one error changes accuracy by 3.33 percentage
points. The balanced majority-class baseline is 33.33%.

## Predict from the saved model

```python
import numpy as np
from iris_network import NeuralNetwork

saved = np.load("artifacts/model.npz", allow_pickle=False)
model = NeuralNetwork()
model.params = {name: saved[name] for name in model.params}
# Columns: sepal length, sepal width, petal length, petal width, in cm.
measurements = np.array([[5.1, 3.5, 1.4, 0.2]])
scaled = (measurements - saved["scaler_mean"]) / saved["scaler_scale"]
print(saved["class_names"][model.predict(scaled)])
```
