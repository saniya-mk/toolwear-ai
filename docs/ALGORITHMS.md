# ToolWearAI — Course-List Algorithms Guide (Rule R1 & R7)

Every algorithm implemented in [`src/toolwear/models.py`](../src/toolwear/models.py) strictly follows the project's course-list constraint (**Rule R1**): classical scikit-learn algorithms and `MLPRegressor` / `MLPClassifier` only. All models run inside `StandardScaler -> model` pipelines tuned with nested `GroupKFold` strictly inside training cutters.

Numerical metrics below are cited from [`reports/RESULTS.md`](../reports/RESULTS.md), [`reports/results/loco_regression_summary.csv`](../reports/results/loco_regression_summary.csv), and [`reports/results/loco_classification_summary.csv`](../reports/results/loco_classification_summary.csv).

---

## 1. Linear Regression (`LinearRegression`)

- **What it does:** Fits one weighted linear sum `y = w^T x + b` minimizing squared error across all 133 standardized features.
- **Why tested here:** Serves as a transparent linear baseline for whether wear grows linearly with feature magnitudes.
- **Main hyperparameters:** None tuned (`StandardScaler` + ordinary least squares).
- **LOCO result (`raw`):** Cut MAE `23.94 ± 9.01 um`, R² `-1.832` (worse than `Baseline_CutNumberLinear` `19.52 um`).
- **When it fails:** Fails badly when features are strongly correlated (e.g., `Fx_rms`, `Fx_std`, `Fx_peak`, and FFT bands rise together) and when only 2 training cutters exist — tiny scale differences on the held-out cutter explode predictions (e.g., `c1` fold R² `-6.937`; `baseline_calibrated` MAE `180.16 um`).

---

## 2. Logistic Regression (`LogisticRegression`)

- **What it does:** Fits linear decision boundaries in 133D space and converts scores into class probabilities via softmax/multinomial loss.
- **Why tested here:** Fast, interpretable linear baseline for 3-class wear classification (`fresh`, `moderate`, `worn`).
- **Main hyperparameters:** L2 regularization strength `C` tuned over `[0.1, 1.0, 10.0]` (`max_iter=1000`).
- **LOCO result (`raw`):** Cut Macro F1 **`0.827 ± 0.053`**, Accuracy `84.9%`, `143` adjacent errors, `0` two-class jumps.
- **When it fails:** Struggles when class separation is curved or when L2 penalty is too weak (`baseline_calibrated` dropped to F1 `0.587` with `43` two-class jumps).

---

## 3. Decision Tree (`DecisionTreeRegressor` & `DecisionTreeClassifier`)

- **What it does:** Splits the feature space recursively using axis-aligned rules (like `Fx_rms <= threshold`) to predict leaf means or class proportions.
- **Why tested here:** Easy to explain visually in a viva as human-readable if-then thresholds.
- **Main hyperparameters:** `max_depth` (`[4, 8, 12]`) and `min_samples_leaf` (`[5, 15]`).
- **LOCO result (`raw`):** Regressor MAE `16.02 ± 5.67 um` (`R² +0.714`); Classifier Macro F1 `0.713 ± 0.121` (`268` adjacent errors, `0` two-class jumps).
- **When it fails:** Single trees commit brittle axis splits on whichever specific cutter they trained on; when `c6` has a slightly shifted vibration baseline, a fixed threshold shifts whole runs into the wrong branch (`c6` classifier F1 dropped to `0.550`).

---

## 4. K-Nearest Neighbours (`KNeighborsRegressor` & `KNeighborsClassifier`) — **Best Regressor**

- **What it does:** Stores all scaled training windows and predicts a new window by averaging (or distance-weighting) its `k` closest neighbors in feature space.
- **Why used as our Regression Decision Engine:** Captures smooth nonlinear wear progression locally across similar cutting states without assuming a brittle global plane.
- **Main hyperparameters:** `n_neighbors` (`[5, 15, 31]`), `weights` (`["uniform", "distance"]`).
- **LOCO result (`raw`):** **Best Regressor overall** — Cut MAE **`13.72 ± 1.31 um`**, RMSE `16.02 ± 1.91 um`, R² `+0.788` (lowest fold-to-fold variance of any regressor, beating `Baseline_CutNumberLinear` by `5.80 um`). Classifier Macro F1 **`0.835 ± 0.046`**.
- **When it fails (Critical Limit):** **KNN cannot extrapolate.** Predictions are strictly bounded between the minimum and maximum wear seen in training. On `demo_c6` (trained only on `c1` and `c4`), final cut `c_6_315.csv` (true mean `215.94 um`) plateaus at **`176.39 um`** (`PROGRESS.md`). That is why our CLI and dashboard automatically display a ceiling note whenever predicted wear reaches `>= 85%` of `train_max_wear_um`.

---

## 5. Support Vector Machines (`SVR` & `SVC`) — **Best Classifier (Second Opinion)**

- **What it does:** Finds maximum-margin separating boundaries (`SVC`) or an epsilon-insensitive regression tube (`SVR`) mapped nonlinearly via an RBF kernel.
- **Why used as our Classifier Second Opinion:** Smooth RBF margins generalize exceptionally well across unseen cutters (`c1`, `c4`, `c6`) on standardized sensor magnitudes.
- **Main hyperparameters:** `SVC`: `C` (`[1.0, 10.0]`), `kernel="rbf"`, `gamma="scale"`, `probability=True` (Platt scaling); `SVR`: `C` (`[1.0, 10.0, 50.0]`), `epsilon` (`[2.0, 5.0]`).
- **LOCO result (`raw`):** **Best Classifier overall** — Cut Macro F1 **`0.865 ± 0.029`**, Accuracy **`88.0% ± 1.9%`**, `113` adjacent errors (`12.0%`), **`0` two-class jumps**. `SVR` MAE = `17.74 ± 9.48 um`.
- **When it fails:** `SVR` struggles on out-of-distribution amplitudes (`c6` fold MAE `30.92 um`, R² `-0.150`), and `SVC` `probability=True` relies on Platt sigmoid calibration over small training sizes, which is why our UI flags probabilities `< 0.60` as `"low confidence"`. Under extreme calibrated outliers (`baseline_calibrated`), RBF kernel distances saturate (`SVC` fell to F1 `0.610`).

---

## 6. Ensemble Learning (`RandomForestRegressor` & `RandomForestClassifier`)

- **What it does:** Trains `100` bootstrapped decision trees (`n_estimators=100`) on random feature subsets and averages/votes their predictions.
- **Why used here:** Reduces the variance of single decision trees, supplies **impurity feature importance** (`Fx_rms`, `Fx_fft_band_2_log`, `Vx_fft_band_8_log`), and yields an uncertainty estimate from across-tree spread.
- **Main hyperparameters:** `max_depth` (`[8, 14, None]`), `min_samples_leaf` (`[3, 10]`).
- **LOCO result (`raw`):** Regression MAE **`14.88 ± 6.43 um`** (wins `c1` fold at `6.60 um`, trails KNN on `c6` at `22.28 um`); Classification Macro F1 `0.752 ± 0.117`.
- **When it fails:** Like KNN, tree ensembles average training leaf targets so they cannot extrapolate above `max(train wear)`. In addition, greedy orthogonal splits can latch onto cutter-specific magnitude shifts (`c6` classifier F1 dropped to `0.588` vs. `c1` `0.851`).

---

## 7. Artificial Neural Network (`MLPRegressor` & `MLPClassifier`)

- **What it does:** A fully connected feed-forward Multi-Layer Perceptron (the syllabus-compliant ANN implementation in scikit-learn, trained with Adam and early stopping).
- **Why tested here:** Tests whether shallow hidden layers (`(64, 32)` or `(128, 64)`) improve representation over linear models while staying 100% within Rule R1.
- **Main hyperparameters:** `hidden_layer_sizes` (`[(64, 32), (128, 64)]`), L2 penalty `alpha` (`[0.01, 0.1]`), `max_iter=400`, `early_stopping=True`.
- **LOCO result (`raw`):** Classification Macro F1 **`0.834 ± 0.040`** (`85.3%` acc, `0` two-class jumps); Regression MAE `24.40 ± 16.72 um` (`R² +0.275`).
- **When it fails:** With `133` correlated inputs and only **2 training cutters** per fold, `MLPRegressor` easily overfits cutter quirks (`c6` fold MAE `47.77 um`, R² `-0.607`) and explodes completely on skewed calibrated features (`1649.79 um` MAE on `baseline_calibrated`).

---

## 8. Plain-NumPy Reference Baselines (Sanity Checks)

- **`Baseline_TrainMean`:** Predicts the training cutters' mean wear (`MAE = 31.83 ± 5.45 um`, R² `-0.223`; majority class F1 `0.129`, `415` two-class jumps). Proves sensor models learn real signal rather than class priors.
- **`Baseline_CutNumberLinear`:** Uses **no sensors at all** — fits a straight line from `cut_id` (`1..315`) to wear (`MAE = 19.52 ± 4.87 um`, Macro F1 `0.645 ± 0.094`). Proves whether multi-sensor features genuinely beat simply counting cuts! Any sensor model scoring worse than `19.52 um` MAE (`LinearRegression`, `MLPRegressor`) is honestly reported as failing to beat the cut-number timer baseline.
