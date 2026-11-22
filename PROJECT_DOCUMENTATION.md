# Project documentation and viva guide

**Project:** Capacity-Constrained Maintenance Prioritization Using Machine-Failure Risk Scores  
**Team:** Ganga Warriors  
**Members:** Piush (`23f1001171`), Asit (`23f1000318`), Ripusudan (`23f2004705`), Abhimanyu (`23f2000887`), Kaustubh (`23f2004499`)  
**Course:** Industry 4.0  
**Course faculty:** Dr. Rahul R. Marathe, Professor, Department of Management Studies, IIT Madras  
**Course support:** Dr. Jaimini Bhattacharyya

---

## 1. What the project is about and the problem we address

Unexpected machine breakdowns stop production, increase repair costs, and reduce machine availability. At the same time, maintenance crews have limited time and staff on any given shift. They cannot inspect every machine equally often.

Instead of treating predictive maintenance as a simple yes-or-no classification task, this project asks a practical scheduling question: when inspection time is limited, can routine machine sensor readings rank machines by failure risk so technicians check the riskiest ones first?

The model is a decision-support tool for human maintenance teams. It generates a priority queue for inspection rather than triggering automatic machine shutdowns.

---

## 2. Why we selected this problem and how it fits Industry 4.0

Industry 4.0 connects shop-floor sensor data to analytics and daily operations. Our project follows three connected layers:

1. Data layer: six routine machine measurements (`Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`).
2. Analytics layer: two class-weighted classifiers, logistic regression and a decision tree, that turn those readings into a risk score between `0` and `1`.
3. Decision layer: a ranked inspection list tested at fixed review budgets (`5%`, `10%`, `20%`, and `30%` of observations).

Previous batches have worked on general predictive maintenance. We narrowed the problem to inspection queue ranking under fixed capacity limits. We also show why raw accuracy fails on rare events: because only `3.39%` of rows are failures, a dummy model that predicts "no failure" every time gets `96.60%` accuracy while catching zero breakdowns.

---

## 3. Motivation, objectives, research questions, hypotheses, and constraints

### Motivation
Inspecting every machine on every shift is too expensive, while waiting for breakdowns causes unplanned downtime. Ranking machines by estimated risk lets a maintenance team spend its limited inspection hours where breakdowns are most likely. We use the public UCI AI4I 2020 dataset because it provides realistic milling machine variables and a rare failure outcome (`3.39%`) in a reproducible format.

### Research questions
- **RQ1:** What is the failure rate in the dataset, and how do basic operating measurements differ between failed and non-failed machines?
- **RQ2:** How do class-weighted logistic regression and a class-weighted decision tree compare on held-out precision, recall, F1, ROC-AUC, and average precision?
- **RQ3:** Under fixed inspection capacities (`5%`, `10%`, `20%`, and `30%`), how many held-out failures does each model capture, how many does it miss, and what inspection burden does that require?

### Hypotheses
- **H1 (logistic regression):** On the `2,000`-row held-out test set, logistic regression achieves `ROC-AUC >= 0.80` and average precision `>= 0.17`, five times the `3.39%` base rate.
- **H2 (decision tree):** The decision tree achieves `ROC-AUC >= 0.80` and average precision `>= 0.17` on the same test set.
- **H3 (capacity):** At `10%` capacity (`200` observations), the model with the higher average precision captures at least `34` of the `68` test failures and at least as many failures as the other model.

### Objectives
Our goals are to summarize the dataset, train two interpretable classifiers without data leakage, compare them on identical splits and thresholds against a majority-class dummy baseline, and quantify failures captured, failures missed, and false alarms at `5%`, `10%`, `20%`, and `30%` inspection capacities.

### Constraints
The AI4I 2020 dataset is synthetic, failures are rare (`339` out of `10,000` rows), evaluation uses a single cross-sectional holdout split (`2,000` test rows containing `68` failures), and 5-fold cross-validation is run on the `8,000` training rows only. The dataset does not include monetary cost data or real inspection-capacity records.

---

## 4. Dataset, variables, leakage prevention, and preprocessing

### Source
We use the **AI4I 2020 Predictive Maintenance Dataset** by Stephan Matzka (2020) from the UCI Machine Learning Repository (`https://doi.org/10.24432/C5HS5C`). The file `data/ai4i2020.csv` has `10,000` rows, `14` columns, and no missing values.

### Variables in `data/ai4i2020.csv`

| Column | Type | Role in model | Summary (`N = 10,000`) |
| :--- | :--- | :--- | :--- |
| `UDI` | Integer (`1` to `10000`) | Excluded (ID) | Row number (`1` to `10,000`). |
| `Product ID` | String | Excluded (ID) | Quality letter (`L`, `M`, `H`) plus serial number. |
| `Type` | Categorical (`L`, `M`, `H`) | Predictor | Product quality tier: `L` (`6,000` rows, `60.00%`), `M` (`2,997` rows, `29.97%`), `H` (`1,003` rows, `10.03%`). |
| `Air temperature [K]` | Float | Predictor | Mean `300.00 K`, SD `2.00 K`, range `295.30` to `304.50 K`. |
| `Process temperature [K]` | Float | Predictor | Mean `310.01 K`, SD `1.48 K`, range `305.70` to `313.80 K`. |
| `Rotational speed [rpm]` | Integer | Predictor | Mean `1538.78 rpm`, SD `179.28 rpm`, range `1168` to `2886 rpm`. |
| `Torque [Nm]` | Float | Predictor | Mean `39.99 Nm`, SD `9.97 Nm`, range `3.80` to `76.60 Nm`. |
| `Tool wear [min]` | Integer | Predictor | Mean `107.95 min`, SD `63.65 min`, range `0` to `253 min`. |
| `Machine failure` | Binary (`0`, `1`) | Target ($y$) | `0` = No failure (`9,661` rows, `96.61%`), `1` = Failure (`339` rows, `3.39%`). |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Binary (`0`, `1`) | Excluded (Leakage) | Five specific failure-mode flags (`46`, `115`, `95`, `98`, and `19` cases). |

### Why we exclude `UDI`, `Product ID`, and the five failure-mode flags
`UDI` and `Product ID` are identifiers that do not generalize to new machines. The five columns `TWF` (Tool Wear Failure), `HDF` (Heat Dissipation Failure), `PWF` (Power Failure), `OSF` (Overstrain Failure), and `RNF` (Random Failure) record which failure mode happened. In `330` of the `339` failure rows, at least one of these five flags is `1`. In a real plant, you do not know the failure diagnosis before inspecting the machine. Keeping these columns as inputs would leak the target directly into the predictors and produce fake near-100% accuracy.

### Preprocessing steps (`code/run_analysis.py`)
All preprocessing runs inside a `scikit-learn` `ColumnTransformer` and `Pipeline` so parameters are learned only from the training split:
1. Numeric predictors (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`): median imputation (`SimpleImputer(strategy="median")`). Logistic regression then applies zero-mean, unit-variance standardization (`StandardScaler()`) so sensor weights can be compared directly. The decision tree uses the imputed values without scaling because its splits depend on feature order, not feature scale.
2. Categorical predictor (`Type`): mode imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`), creating `Type_H`, `Type_L`, and `Type_M`.

---

## 5. Methodology: logistic regression and decision tree

Both models use the same six predictors, the same binary target, the same stratified `80/20` split (`random_state=42`), and the same held-out `2,000` observations (`1,932` non-failures and `68` failures). Numeric predictors are median-imputed; `Type` is one-hot encoded. Logistic regression adds standardization, while the tree does not need it because splits depend on feature order rather than feature scale. All preprocessing is fitted inside a pipeline on training data only.

### Why class-weighted logistic regression?
Course guidelines require a clear justification for the chosen algorithm beyond claiming high accuracy. We selected class-weighted logistic regression (`LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`) for four reasons:
1. It is a core classification method in the Business Analytics and Industry 4.0 syllabus.
2. The target (`Machine failure`) is binary, and logistic regression outputs a continuous score (`predict_proba`) needed to sort a maintenance queue from highest risk to lowest risk.
3. It is easy to interpret. Each standardized variable gets a single weight and odds ratio (`outputs/model_coefficients.csv`), so engineers can check which physical readings drive the risk score.
4. Setting `class_weight="balanced"` addresses the `3.39%` rare-event imbalance. In the `8,000`-row training split (`7,729` non-failures and `271` failures), `scikit-learn` weights non-failures by $8000 / (2 \times 7729) = 0.5175$ and failures by $8000 / (2 \times 271) = 14.7601$. Missing a failure during training is penalized about `28.5` times more than a false alarm.

### Why add a class-weighted decision tree?
The decision tree is the comparison model requested in the project review. It uses the same predictors and class weighting but can represent non-linear splits and interactions without manually adding product or threshold features. It is still inspectable through its split structure and impurity-based feature importances (`outputs/decision_tree_feature_importance.csv`). `DecisionTreeClassifier` is fitted with `class_weight="balanced"` and `random_state=42`; `max_depth` and `min_samples_leaf` are tuned by `GridSearchCV` with 5-fold stratified cross-validation on the `6,000`-row fit subset, scoring average precision. The selected values are `max_depth=None` (unlimited depth) and `min_samples_leaf=10`, with cross-validated average precision `0.588`. Hyperparameter tuning never touches the test set.

### Selecting decision thresholds without test leakage
Because `class_weight="balanced"` shifts raw scores upward, using a default `0.50` threshold flags too many false alarms. Tuning a threshold on the test set would cause data leakage. Instead, `split_training_validation()` divides the `8,000` training rows into `6,000` fit rows and `2,000` validation rows (`random_state=43`, stratified), and `choose_f2_threshold()` picks the threshold that maximizes the $F_2$ score separately for each model:
$$F_2 = \frac{5 \times \text{Precision} \times \text{Recall}}{4 \times \text{Precision} + \text{Recall}}$$
We use $F_2$ because it weights recall twice as much as precision, treating a missed machine breakdown as more important than an extra inspection. The validation-selected thresholds are **`0.8251`** for logistic regression and **`0.9501`** for the decision tree. Both models are then refitted on all `8,000` training rows and scored once on the test set.

---

## 6. Complete workflow followed in the project

Running `python code/run_analysis.py` executes the project in eight steps:
1. Load `data/ai4i2020.csv`, check the schema, and select the 6 predictors and binary target.
2. Split the `10,000` rows into an `80%` training set (`8,000` rows: `7,729` non-failures, `271` failures) and a `20%` held-out test set (`2,000` rows: `1,932` non-failures, `68` failures) using `stratify=y` and `random_state=42`.
3. Split the `8,000` training rows (`75%` fit / `25%` validation, `random_state=43`) into `6,000` fit rows and `2,000` validation rows.
4. Tune the decision tree's depth and leaf size by 5-fold stratified `GridSearchCV` on the `6,000` fit rows, scoring average precision. Choose the $F_2$-maximizing threshold separately for each model on the validation rows (`0.8251` for logistic regression, `0.9501` for the tree).
5. Fit the full preprocessing and class-weighted pipelines on all `8,000` training rows, and fit a majority-class `DummyClassifier(strategy="most_frequent")` as a baseline.
6. Run 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) on the `8,000` training rows only to check stability (`ROC-AUC = 0.897 ± 0.016` for logistic regression and `0.895 ± 0.018` for the tree).
7. Score the untouched `2,000`-row test set once, compute classification and ranking metrics for both models, and evaluate how many of the `68` test failures each model captures when reviewing the top `5%`, `10%`, `20%`, and `30%` highest-scored rows.
8. Save all tables to `outputs/`, save both trained pipelines (`logistic_regression_model.joblib` and `decision_tree_model.joblib`) for `code/demo_prediction.py`, and generate the five plots in `figures/`.

---

## 7. Exploratory data analysis, experiments, metrics, and results

### Exploratory data analysis (answers RQ1)
- Class balance (`figures/01_class_distribution.png`): `9,661` non-failures (`96.61%`) and `339` failures (`3.39%`).
- Failure rate by machine type (`figures/04_failure_rate_by_type.png`):
  - `Type H` (High quality, `1,003` rows): `21` failures (**`2.09%`**)
  - `Type M` (Medium quality, `2,997` rows): `83` failures (**`2.77%`**)
  - `Type L` (Low quality, `6,000` rows): `235` failures (**`3.92%`**)
- Sensor distributions by outcome (`figures/02_tool_wear_by_failure.png` and `figures/03_torque_by_failure.png`):
  - `Tool wear [min]`: median is `165.0 min` (mean `143.78`) in failed machines vs. `107.0 min` (mean `106.69`) in non-failed machines.
  - `Torque [Nm]`: median is `53.70 Nm` (mean `50.17`) in failed machines vs. `39.90 Nm` (mean `39.63`) in non-failed machines.
  - `Rotational speed [rpm]`: median is `1365.0 rpm` (mean `1496.49`, SD `384.94`) in failures vs. `1507.0 rpm` (mean `1540.26`, SD `167.39`) in non-failures.
  - `Air temperature [K]` and `Process temperature [K]`: medians are `301.60 K` and `310.40 K` in failures vs. `300.00 K` and `310.00 K` in non-failures.

These comparisons describe patterns in the data and do not prove causation.

### Test set classification and ranking results (answers RQ2)
Evaluated once on the `2,000` held-out test rows (`1,932` non-failures, `68` failures) at each model's validation-selected $F_2$ threshold (logistic regression `0.8251`, decision tree `0.9501`):

| Metric | Majority baseline (`DummyClassifier`) | Class-weighted logistic regression | Class-weighted decision tree | What it means |
| :--- | :---: | :---: | :---: | :--- |
| **Accuracy** | `96.60%` | `95.30%` | `98.00%` | Predicting `0` every time gets `96.60%` but catches zero failures. The tree is more accurate and catches failures. |
| **Precision** | `0.00%` | `37.25%` | `70.00%` | At its threshold, logistic regression flags `102` rows and `38` are failures (`11x` the base rate); the tree flags `70` rows and `49` are failures (`20.6x` the base rate). |
| **Recall** | `0.00%` | `55.88%` | `72.06%` | Logistic regression catches `38` of `68` failures; the tree catches `49`. |
| **F1 score** | `0.000` | `0.447` | `0.710` | Harmonic mean of precision and recall at the validation-selected threshold. |
| **ROC-AUC (test)** | `0.500` | `0.907` | `0.905` | Ranks a random failed machine above a random non-failed machine about `90.6%` of the time. The two models are effectively tied. |
| **5-fold CV ROC-AUC (training rows)** | `0.500` | `0.897` (SD `0.016`) | `0.895` (SD `0.018`) | Stability check on the `8,000` training rows only; the test set is not used in cross-validation. |
| **Average precision** | `0.034` | `0.382` | `0.720` | Area under the precision-recall curve (`>11x` the base rate for logistic regression, `>21x` for the tree). |
| **Brier score** | `N/A` | `0.122` | `0.037` | Balanced weights push scores upward; scores are for ranking, not calibrated probabilities. |
| **TN / FP / FN / TP** | `1,932 / 0 / 68 / 0` | `1,868 / 64 / 30 / 38` | `1,911 / 21 / 19 / 49` | Confusion matrices at the validation-selected thresholds. |

**Confusion matrices on the 2,000 test rows:**
- Logistic regression (`outputs/confusion_matrix.csv`): TN `1,868`, FP `64`, FN `30`, TP `38`.
- Decision tree (`outputs/decision_tree_confusion_matrix.csv`): TN `1,911`, FP `21`, FN `19`, TP `49`.

The tree leads on accuracy, precision, recall, F1, and average precision, while ROC-AUC is essentially tied. H1 and H2 are both supported by the test results.

### Decision-tree feature importance (`outputs/decision_tree_feature_importance.csv`)

| Transformed feature | Impurity-based importance | Share of total |
| :--- | :---: | :---: |
| `numeric__Rotational speed [rpm]` | `0.350` | `35.0%` |
| `numeric__Torque [Nm]` | `0.322` | `32.2%` |
| `numeric__Tool wear [min]` | `0.265` | `26.5%` |
| `numeric__Air temperature [K]` | `0.036` | `3.6%` |
| `numeric__Process temperature [K]` | `0.016` | `1.6%` |
| `categorical__Type_L` | `0.007` | `0.7%` |
| `categorical__Type_M` | `0.004` | `0.4%` |
| `categorical__Type_H` | `0.000` | `0.0%` |

Rotational speed, torque, and tool wear account for `93.7%` of the tree's impurity reduction. These importances describe how the fitted tree splits the synthetic data; they are not causal effects.

### Capacity-constrained maintenance priority scenarios (answers RQ3)
Sorting each model's `2,000` held-out risk scores from highest to lowest (`outputs/heldout_maintenance_priority_scenarios.csv` and `figures/05_heldout_coverage_curve.png`):

| Review share | Reviewed | LR caught | LR missed | LR false alarms | LR checks/failure | Tree caught (expected) | Tree missed | Tree false alarms | Tree checks/failure | Tree possible range |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5%** | `100` | `36 / 68` (`52.9%`) | `32` | `64` | `2.8` | `55.0 / 68` (`80.9%`) | `13.0` | `45.0` | `1.8` | `55-55` |
| **10%** | `200` | `50 / 68` (`73.5%`) | `18` | `150` | `4.0` | `56.4 / 68` (`83.0%`) | `11.6` | `143.6` | `3.5` | `56-68` |
| **20%** | `400` | `56 / 68` (`82.4%`) | `12` | `344` | `7.1` | `57.7 / 68` (`84.9%`) | `10.3` | `342.3` | `6.9` | `56-68` |
| **30%** | `600` | `61 / 68` (`89.7%`) | `7` | `539` | `9.8` | `59.0 / 68` (`86.8%`) | `9.0` | `541.0` | `10.2` | `56-68` |

The decision tree captures `55` failures by `5%` capacity, then its expected capture rises slowly: `56.4` at `10%`, `57.7` at `20%`, and `59.0` at `30%`. It assigns a zero risk score to `1,866` of the `2,000` observations, so any cut-off between `10%` and `30%` falls inside that zero-score group; the possible capture range is `56-68`, and the model cannot rank within the group. Logistic regression keeps improving and overtakes the tree at `30%` (`61` vs `59`). At `10%`, the higher-average-precision model (the tree) captures `56.4` failures against `50` for logistic regression, so H3 is supported. The tie-aware counting rule is recorded in `outputs/metrics.json` and the scenario CSV.

### Cost-benefit analysis (count-based, no currency)
**Quantitative findings.** At `5%` capacity (`100` inspections), the tree captures `55 / 68` failures (`80.9%`) with `45` false alarms and `1.8` checks per failure caught; logistic regression captures `36 / 68` (`52.9%`) with `64` false alarms and `2.8` checks per failure. At `10%` (`200` inspections), the tree captures `56.4 / 68` (`83.0%`) with `143.6` false alarms (`3.5` checks per failure); logistic regression captures `50 / 68` (`73.5%`) with `150` false alarms (`4.0` checks per failure). At `20%` (`400` inspections), the tree captures `57.7 / 68` (`84.9%`) with `342.3` false alarms (`6.9` checks per failure); logistic regression captures `56 / 68` (`82.4%`) with `344` false alarms (`7.1` checks per failure). At `30%` (`600` inspections), logistic regression captures `61 / 68` (`89.7%`) with `539` false alarms (`9.8` checks per failure), while the tree captures `59.0 / 68` (`86.8%`) with `541` false alarms (`10.2` checks per failure). Tree counts are expected values under random tie-breaking because the tree assigns a zero risk score to `1,866` observations; the possible range is `56-68`.

**Operational interpretation.** Tight capacity favours the tree queue because it captures failures near the top with fewer checks per failure caught. Its advantage is concentrated in the top of the queue; beyond `5%`, the zero-score group makes capture uncertain, and the tree cannot rank the `1,866` zero-score observations. At `30%`, logistic regression is the better queue and also provides a complete ranking. A manager should choose by planned capacity and by how many false alarms the crew can absorb, not by a single global metric.

**Assumptions.** One observation consumes one inspection; all failures are treated as equally important; the held-out sample is representative of the queue being ranked; risk scores are used only to order inspections, not as calibrated failure probabilities; tied tree scores are resolved in expectation.

**Benefits requiring real factory data.** Actual inspection time per observation, failure severity and downtime, scrap or rework consequences, technician availability, whether an inspection can prevent the failure, and the operational burden of false alarms. These are not measured in the synthetic dataset, so the analysis does not claim monetary savings.

### Learned model coefficients (`outputs/model_coefficients.csv`)

| Transformed feature | Standardized coefficient | Odds ratio $\exp(\beta)$ | Why the sign makes physical sense |
| :--- | :---: | :---: | :--- |
| `numeric__Torque [Nm]` | `+2.405` | `11.08` | Higher torque increases mechanical load and overstrain risk. |
| `numeric__Air temperature [K]` | `+1.781` | `5.93` | Higher ambient air temperature makes heat dissipation harder. |
| `numeric__Rotational speed [rpm]` | `+1.731` | `5.64` | Torque and speed are negatively correlated ($r = -0.875$). Holding torque fixed, higher speed means higher mechanical power ($\text{Torque} \times \text{RPM}$). |
| `numeric__Tool wear [min]` | `+0.861` | `2.36` | Worn tools fail more often and trigger overstrain when paired with high torque. |
| `categorical__Type_L` | `-0.082` | `0.92` | Least negative among the three machine types, matching `Type L` having the highest failure rate (`3.92%`). |
| `categorical__Type_M` | `-0.546` | `0.58` | Medium risk tier (`2.77%` failure rate). |
| `categorical__Type_H` | `-0.549` | `0.58` | Lowest risk tier (`2.09%` failure rate). |
| `numeric__Process temperature [K]` | `-1.231` | `0.29` | Air and process temperatures are strongly correlated ($r = +0.876$). Heat Dissipation Failure (`HDF`, `115` cases) happens when $(\text{Process Temp} - \text{Air Temp}) < 8.6\text{ K}$. Combining $+1.781 z_{\text{air}} - 1.231 z_{\text{proc}}$ lets the linear model flag a shrinking temperature gap. |

---

## 8. Completed work vs. proposed use and future work

To keep claims accurate during the viva, we separate what is built in the repository from what is proposed or left for future work:
- **Completed in code and outputs:** data validation, leakage exclusion (`UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`), EDA charts, stratified 80/20 split, training-only preprocessing, decision-tree tuning by 5-fold CV on the `6,000`-row fit subset (`max_depth=None`, `min_samples_leaf=10`), inner validation $F_2$ threshold selection for both models (`0.8251` for logistic regression, `0.9501` for the tree), class-weighted logistic regression and decision tree, training-only 5-fold CV (`0.897 ± 0.016` and `0.895 ± 0.018`), dummy baseline comparison, held-out metrics and confusion matrices for both models, tie-aware capacity scenarios (`5%` to `30%`), logistic-regression coefficient export, tree feature-importance export, both saved pipelines, and the single-row CLI demo (`code/demo_prediction.py`).
- **Proposed operational use:** rank the shift's inspection list by risk score and cut the list at the crew's available capacity. Use the decision tree at `5-20%` capacity, where it captures `55-58` of `68` failures; use logistic regression at `30%` capacity, where it catches `61` against the tree's `59.0` and is easier to explain.
- **Future work (not implemented in current code):** adding physical interaction features, calibrating probabilities, validating capacity cut-offs with real inspection-time and failure-severity data, and testing on time-ordered data from an operating factory.

---

## 9. Practical significance and managerial implications

Maintenance managers rarely have enough staff to check every machine, and they do not make decisions from a single F1 score. A risk-ranked inspection queue lets a manager match the daily cut-off to the crew's available capacity:
- **`5%` capacity** (`100` checks): the decision tree catches **`80.9%`** of failures (`55 / 68`) with `45` false alarms and `1.8` checks per failure caught; logistic regression catches `52.9%` (`36 / 68`) with `64` false alarms and `2.8` checks per failure.
- **`10%` capacity** (`200` checks): the tree catches `83.0%` (`56.4 / 68`) with `143.6` false alarms (`3.5` checks per failure); logistic regression catches `73.5%` (`50 / 68`) with `150` false alarms (`4.0` checks per failure).
- **`20%` capacity** (`400` checks): the tree catches `84.9%` (`57.7 / 68`) with `342.3` false alarms (`6.9` checks per failure); logistic regression catches `82.4%` (`56 / 68`) with `344` false alarms (`7.1` checks per failure). The edge is small and may not justify the tree's weaker transparency.
- **`30%` capacity** (`600` checks): logistic regression catches **`89.7%`** (`61 / 68`) with `539` false alarms, while the tree catches `86.8%` (`59.0 / 68`) with `541` false alarms; the tree's advantage is gone and its lack of a complete ranking matters more.

The tree's advantage comes from the top of the queue: it captures `55 / 68` by `5%` capacity and assigns zero risk to `1,866` of the `2,000` observations. Beyond `5%`, it cannot rank the zero-score group, so expected counts are `56.4`, `57.7`, and `59.0` at `10%`, `20%`, and `30%` with a possible range of `56-68`. Logistic regression provides a complete ranking and overtakes the tree at `30%`.

The capacity-dependent strategy is therefore:
1. Sort observations by model risk score.
2. Cut the queue at the number of inspections the crew can actually complete.
3. Use the decision tree for tight capacity (`5-20%`); use logistic regression when capacity is larger (`30%`) or when a complete ranking for engineering review is needed.
4. Do not select a model by accuracy: the majority baseline is `96.60%` accurate and catches zero failures. Select by failures captured at the planned capacity and by the false alarms the crew can absorb.

Logistic regression remains the more transparent model: its largest coefficients are torque, air temperature, and rotational speed. The tree is less transparent but captures non-linear combinations and performs better when capacity is tight. In either case, the score is a triage aid. Technicians should be able to override the queue using machine history, safety concerns, and shop-floor context; the model should not trigger automatic shutdowns.

Before deployment, the team would need to validate on real plant data with a time-ordered split, measure actual inspection times and failure severity, check calibration and drift, agree the cut-off with maintenance staff, and run the queue in shadow mode alongside existing practice. The present analysis does not establish monetary savings.

---

## 10. Limitations and future improvements

### Limitations of current work
1. **Synthetic data:** AI4I 2020 is a synthetic benchmark, so test performance (`ROC-AUC = 0.907` for logistic regression and `0.905` for the tree) does not prove how either model will perform on noisy real factory machines.
2. **Un-calibrated scores:** Because `class_weight="balanced"` upweights failures by `~28.5x` during training, raw `predict_proba` outputs are shifted high (Brier score `0.122` for logistic regression and `0.037` for the tree). The lower tree Brier score does not make its scores calibrated failure probabilities; both models are used for ranking.
3. **Model specification and interpretability:** Logistic regression enters features additively and does not explicitly include multiplicative terms such as $\text{Torque} \times \text{RPM}$ or $\text{Tool wear} \times \text{Torque}$. The tree can capture non-linear splits but is less transparent and can be unstable across samples. Neither model includes physics-based interaction features. The tree also assigns a zero risk score to `1,866` of `2,000` held-out observations, so it cannot rank the full queue at larger capacities; expected counts are used where tied scores make counts uncertain.
4. **Cross-sectional split and no operational data:** Evaluation uses a single 80/20 split with `68` test failures, without timestamps, real inspection times, failure severity, downtime, or monetary cost data. The training-only cross-validation reduces, but does not eliminate, sensitivity to the particular split.

### Possible future improvements
1. **Physics-based interaction features:** Add temperature difference ($\text{Process Temp} - \text{Air Temp}$), mechanical power ($\text{Torque} \times \text{RPM}$), and overstrain ($\text{Tool wear} \times \text{Torque}$) as explicit inputs.
2. **Probability calibration:** Apply `CalibratedClassifierCV` (Platt scaling or isotonic regression) on a validation fold so scores match observed failure rates.
3. **Capacity-based cut-off validation:** Combine model scores with real inspection times, failure severity, and crew availability to choose the queue size operationally, without inventing monetary figures.
4. **Smoothing tree scores:** Use leaf probabilities, calibration, or ensemble-based rankings so tied zero-risk observations receive differentiated scores and can be ranked across the full queue.
5. **Time-series validation:** Test the pipeline on longitudinal plant data using chronological train/test splits and monitor drift before any pilot deployment.

---

## 11. Quick viva defense reference for the team

### Presentation timing (15 minutes max + 5 minutes Q&A)
Keep the 10 slides in `PRESENTATION.pptx` to about `1.3 minutes` per slide (`~13 minutes` total) to avoid the overtime penalty. Every member must attend on time and be ready to answer questions directed to them.

### Key questions the panel may ask
- **Why did you use logistic regression and a decision tree?**  
  Logistic regression is the interpretable baseline: it outputs continuous scores for ranking and gives transparent coefficients (`outputs/model_coefficients.csv`). The decision tree is the comparison model: it uses the same predictors and class weighting but can capture non-linear splits and interactions. Both are evaluated on the same held-out observations and capacity scenarios.
- **Which model is better?**  
  It depends on inspection capacity. At `5-20%` capacity, the tree captures `55-58` of `68` failures against `36-56` for logistic regression. At `30%`, logistic regression catches `61` against `59` for the tree, and it is easier to explain. The tree assigns zero risk to `1,866` observations, so it cannot rank the full queue. ROC-AUC is effectively tied (`0.907` vs `0.905`); average precision strongly favours the tree (`0.720` vs `0.382`).
- **Why does the dummy baseline have higher accuracy (`96.60%`) than logistic regression (`95.30%`)?**  
  Because `96.61%` of the dataset is non-failures. A dummy model that predicts "no failure" for every machine is right `96.60%` of the time on the test set (`1,932 / 2,000`), but its recall is `0%` (`0 / 68` failures caught). That is why accuracy alone is misleading for rare events.
- **Why did you drop `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`?**  
  Those columns are the post-failure mode indicators that define `Machine failure` itself (`330` of `339` failures have at least one flag equal to `1`). Using them as predictors would leak the outcome into the inputs.
- **How were the thresholds chosen?**  
  We split the `8,000` training rows into `6,000` fit rows and `2,000` validation rows (`random_state=43`) and chose the threshold that maximized the $F_2$ score on the validation split separately for each model: `0.8251` for logistic regression and `0.9501` for the tree. The test set was never used to tune thresholds.
- **How was the decision tree tuned, and was the test set used?**  
  `GridSearchCV` with 5-fold stratified cross-validation on the `6,000` fit rows selected `max_depth=None` and `min_samples_leaf=10`, scoring average precision. The test set was scored once after all tuning and threshold selection were complete.
- **How did you handle class imbalance?**  
  Both models use `class_weight="balanced"`. In the training split, the failure class receives weight `14.76` and the majority class `0.52`, so a missed failure is penalized about `28.5` times as much as a false alarm. This prevents the `96.61%` majority from dominating the fit.
- **Why is the `Process temperature [K]` coefficient negative (`-1.231`) while `Air temperature [K]` is positive (`+1.781`)?**  
  Air and process temperatures move together ($r = +0.876$). In this dataset, Heat Dissipation Failure (`HDF`) happens when the gap between process temperature and air temperature drops below `8.6 K`. A positive weight on air temperature (`+1.781`) paired with a negative weight on process temperature (`-1.231`) increases the risk score whenever that temperature gap narrows.
- **Why is there no monetary cost-benefit analysis?**  
  The dataset has no inspection, downtime, repair, or currency data, and the project brief prohibits inventing financial figures. We therefore compare operational counts: failures caught, failures missed, false alarms, and checks per failure caught at each capacity level.
- **What would you validate before deployment?**  
  Real plant data with a time-ordered split, actual inspection times and failure severity, probability calibration and drift, the crew's false-alarm tolerance, and a shadow-mode pilot before the queue influences maintenance decisions.
