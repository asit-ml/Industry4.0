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
2. Analytics layer: a class-weighted logistic regression model that turns those readings into a risk score between `0` and `1`.
3. Decision layer: a ranked inspection list tested at fixed review budgets (`5%`, `10%`, `20%`, and `30%` of observations).

Previous batches have worked on general predictive maintenance. We narrowed the problem to inspection queue ranking under fixed capacity limits. We also show why raw accuracy fails on rare events: because only `3.39%` of rows are failures, a dummy model that predicts "no failure" every time gets `96.60%` accuracy while catching zero breakdowns.

---

## 3. Motivation, objectives, research questions, hypotheses, and constraints

### Motivation
Inspecting every machine on every shift is too expensive, while waiting for breakdowns causes unplanned downtime. Ranking machines by estimated risk lets a maintenance team spend its limited inspection hours where breakdowns are most likely. We use the public UCI AI4I 2020 dataset because it provides realistic milling machine variables and a rare failure outcome (`3.39%`) in a reproducible format.

### Research questions
- **RQ1:** What is the failure rate in the dataset, and how do basic operating measurements differ between failed and non-failed machines?
- **RQ2:** Can logistic regression separate failure from non-failure observations on an untouched test set?
- **RQ3:** Under fixed inspection capacities (`5%`, `10%`, `20%`, and `30%`), what share of test failures falls near the top of the model-ranked queue?

### Hypotheses
- **H1:** The six selected operating measurements carry useful signal about machine failure (test `ROC-AUC > 0.50`).
- **H2:** Ranking observations by model score captures more test failures at limited inspection capacities than reviewing machines without ranking.

### Objectives
Our goals are to summarize the dataset, train an interpretable baseline classifier without data leakage, test it on held-out data against a majority-class dummy baseline, and measure how many failures are caught at `5%`, `10%`, `20%`, and `30%` inspection capacities.

### Constraints
The AI4I 2020 dataset is synthetic, failures are rare (`339` out of `10,000` rows), evaluation uses a single cross-sectional holdout split (`2,000` test rows containing `68` failures) plus 5-fold cross-validation, and the dataset does not include real rupee or dollar figures for inspection or downtime costs.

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
1. Numeric predictors (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`): median imputation (`SimpleImputer(strategy="median")`) followed by zero-mean, unit-variance standardization (`StandardScaler()`). Standardization puts sensors with different units on the same scale so their logistic regression weights can be compared directly.
2. Categorical predictor (`Type`): mode imputation (`SimpleImputer(strategy="most_frequent")`) followed by one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`), creating `Type_H`, `Type_L`, and `Type_M`.

---

## 5. Methodology and why we chose logistic regression

### Why class-weighted logistic regression?
Course guidelines require a clear justification for the chosen algorithm beyond claiming high accuracy. We selected class-weighted logistic regression (`LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`) for four reasons:
1. It is a core classification method in the Business Analytics and Industry 4.0 syllabus.
2. The target (`Machine failure`) is binary, and logistic regression outputs a continuous probability score (`predict_proba`) needed to sort a maintenance queue from highest risk to lowest risk.
3. It is easy to interpret. Each standardized variable gets a single weight and odds ratio (`outputs/model_coefficients.csv`), so engineers can check which physical readings drive the risk score.
4. Setting `class_weight="balanced"` addresses the `3.39%` rare-event imbalance. In the `8,000`-row training split (`7,729` non-failures and `271` failures), `scikit-learn` weights non-failures by $8000 / (2 \times 7729) = 0.5175$ and failures by $8000 / (2 \times 271) = 14.7601$. Missing a failure during training is penalized about `28.5` times more than a false alarm.

### Selecting the decision threshold without test leakage
Because `class_weight="balanced"` shifts raw scores upward, using a default `0.50` threshold flags too many false alarms. Tuning the threshold on the test set would cause data leakage. Instead, `choose_threshold_from_validation()` splits the `8,000` training rows into `6,000` fit rows and `2,000` validation rows (`random_state=43`, stratified) and picks the threshold that maximizes the $F_2$ score on the validation split:
$$F_2 = \frac{5 \times \text{Precision} \times \text{Recall}}{4 \times \text{Precision} + \text{Recall}}$$
We use $F_2$ because it weights recall twice as much as precision, reflecting that a missed machine breakdown costs more than an extra inspection. The validation-selected threshold is **`0.8251`** (`0.8250624`).

---

## 6. Complete workflow followed in the project

Running `python code/run_analysis.py` executes the project in seven steps:
1. Load `data/ai4i2020.csv`, check the schema, and select the 6 predictors and binary target.
2. Split the `10,000` rows into an `80%` training set (`8,000` rows: `7,729` non-failures, `271` failures) and a `20%` held-out test set (`2,000` rows: `1,932` non-failures, `68` failures) using `stratify=y` and `random_state=42`.
3. Split the `8,000` training rows (`75%` fit / `25%` validation, `random_state=43`) to find the $F_2$-maximizing threshold (`0.8251`).
4. Fit the full preprocessing and class-weighted logistic regression pipeline on all `8,000` training rows, and fit a majority-class `DummyClassifier(strategy="most_frequent")` as a baseline.
5. Run 5-fold stratified cross-validation (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) across the dataset to verify stability (`ROC-AUC = 0.9003 ± 0.0089`).
6. Score the untouched `2,000`-row test set, compute classification and ranking metrics, and evaluate how many of the `68` test failures are captured when reviewing the top `5%`, `10%`, `20%`, and `30%` highest-scored rows.
7. Save all tables to `outputs/`, save the trained pipeline to `outputs/logistic_regression_model.joblib` for `code/demo_prediction.py`, and generate the five plots in `figures/`.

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
Evaluated on the `2,000` held-out test rows (`1,932` non-failures, `68` failures) at validation threshold $\tau^* = 0.8251$:

| Metric | Majority baseline (`DummyClassifier`) | Class-weighted logistic regression | What it means |
| :--- | :---: | :---: | :--- |
| **Accuracy** | `96.60%` | `95.30%` | Predicting `0` every time gives higher accuracy (`96.60%`) but catches zero failures. |
| **Precision** | `0.00%` | `37.25%` | Out of `102` test rows flagged at threshold `0.8251`, `38` are actual failures (`11x` the base rate). |
| **Recall** | `0.00%` | `55.88%` | Catches `38` of the `68` test failures at the binary threshold. |
| **F1 score** | `0.000` | `0.447` | Harmonic mean of precision and recall at threshold `0.8251`. |
| **ROC-AUC (test)** | `0.500` | `0.907` | Ranks a random failed machine above a random non-failed machine `90.7%` of the time (supports H1). |
| **5-fold CV ROC-AUC** | `0.500` | `0.900` (SD `0.009`) | Shows consistent ranking performance across all five folds. |
| **Average precision** | `0.034` | `0.382` | Area under the precision-recall curve (`>11x` above the `3.39%` base rate). |
| **Brier score** | `N/A` | `0.122` | Reflects that balanced class weights push scores upward; scores are for ranking, not calibrated probabilities. |

**Confusion matrix on the 2,000 test rows (`outputs/confusion_matrix.csv`):**
- True Negatives (`TN`): `1,868`
- False Positives (`FP`): `64`
- False Negatives (`FN`): `30`
- True Positives (`TP`): `38`

### Learned model coefficients (`outputs/model_coefficients.csv`)

| Transformed feature | Standardized coefficient | Odds ratio ($\exp(\beta)$) | Why the sign makes physical sense |
| :--- | :---: | :---: | :--- |
| `numeric__Torque [Nm]` | `+2.405` | `11.08` | Higher torque increases mechanical load and overstrain risk. |
| `numeric__Air temperature [K]` | `+1.781` | `5.93` | Higher ambient air temperature makes heat dissipation harder. |
| `numeric__Rotational speed [rpm]` | `+1.731` | `5.64` | Torque and speed are negatively correlated ($r = -0.875$). Holding torque fixed, higher speed means higher mechanical power ($\text{Torque} \times \text{RPM}$). |
| `numeric__Tool wear [min]` | `+0.861` | `2.36` | Worn tools fail more often and trigger overstrain when paired with high torque. |
| `categorical__Type_L` | `-0.082` | `0.92` | Least negative among the three machine types, matching `Type L` having the highest failure rate (`3.92%`). |
| `categorical__Type_M` | `-0.546` | `0.58` | Medium risk tier (`2.77%` failure rate). |
| `categorical__Type_H` | `-0.549` | `0.58` | Lowest risk tier (`2.09%` failure rate). |
| `numeric__Process temperature [K]` | `-1.231` | `0.29` | Air and process temperatures are strongly correlated ($r = +0.876$). Heat Dissipation Failure (`HDF`, `115` cases) happens when $(\text{Process Temp} - \text{Air Temp}) < 8.6\text{ K}$. Combining $+1.781 z_{\text{air}} - 1.231 z_{\text{proc}}$ lets the linear model flag a shrinking temperature gap. |

### Capacity-constrained maintenance priority scenarios (answers RQ3)
Sorting the `2,000` held-out test rows from highest risk score to lowest risk score (`outputs/heldout_maintenance_priority_scenarios.csv` and `figures/05_heldout_coverage_curve.png`):

| Review share (% of test set) | Test rows reviewed | Failures captured (out of `68`) | Failure capture rate | Random baseline capture | Lift over random | Precision in review queue | Minimum score in queue |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5%** | `100` | `36 / 68` | **`52.9%`** | `5.0%` | `10.6x` | `36.0%` | `0.8305` |
| **10%** | `200` | `50 / 68` | **`73.5%`** | `10.0%` | `7.4x` | `25.0%` | `0.7000` |
| **20%** | `400` | `56 / 68` | **`82.4%`** | `20.0%` | `4.1x` | `14.0%` | `0.4937` |
| **30%** | `600` | `61 / 68` | **`89.7%`** | `30.0%` | `3.0x` | `10.2%` | `0.3508` |

---

## 8. Completed work vs. proposed use and future work

To keep claims accurate during the viva, we separate what is built in the repository from what is proposed or left for future work:
- **Completed in code and outputs:** data validation, leakage exclusion (`UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`), EDA charts, stratified 80/20 split, training-only preprocessing, inner validation $F_2$ threshold selection (`0.8251`), class-weighted logistic regression, 5-fold CV (`0.900`), dummy baseline comparison, held-out capacity scenarios (`5%` to `30%`), coefficient export, and the single-row CLI demo (`code/demo_prediction.py`).
- **Proposed operational use:** using the model's ranked list at the start of a shift so maintenance staff inspect the top $K\%$ of machines that fit their available hours.
- **Future work (not implemented in current code):** adding non-linear physical interaction features, calibrating probabilities, optimizing thresholds with real rupee/dollar maintenance costs, and testing on time-ordered data from an operating factory.

---

## 9. Practical significance and managerial implications

Maintenance managers rarely have enough staff to check every machine, and they do not make decisions from a single F1 score. A ranked inspection queue lets a manager match the daily cut-off to the crew's available capacity:
- With a tight budget (**`5%` capacity**, `100` checks), the team catches **`52.9%`** of failures (`36 / 68`), and more than one in three checks (`36.0%`) finds a real failure.
- With a moderate budget (**`10%` capacity**, `200` checks), the team catches **`73.5%`** of failures (`50 / 68`), and one in four checks (`25.0%`) finds a real failure.
- Expanding from `10%` to `20%` capacity (`200` extra checks) catches `6` more failures (`56 / 68`, `82.4%`) while increasing false-alarm checks.

Managers should set the daily inspection cut-off by comparing the cost of an unplanned breakdown against the labor cost of an extra preventive check. The model ranks candidates for inspection, while maintenance engineers make the final repair decision.

---

## 10. Limitations and future improvements

### Limitations of current work
1. **Synthetic data:** AI4I 2020 is a synthetic benchmark, so test performance (`ROC-AUC = 0.907`) does not prove how the model will perform on noisy real factory machines.
2. **Un-calibrated scores:** Because `class_weight="balanced"` upweights failures by `~28.5x` during training, raw `predict_proba` outputs are shifted high (`Brier score = 0.122`). They work well for ranking, but they are not calibrated failure probabilities.
3. **Linear feature specification:** Standard logistic regression enters features additively and does not explicitly include multiplicative terms like $\text{Torque} \times \text{RPM}$ or $\text{Tool wear} \times \text{Torque}$.
4. **Cross-sectional split and no cost data:** Evaluation uses a single 80/20 split (`68` test failures) without timestamps or real plant breakdown and inspection costs.

### Possible future improvements
1. **Physics-based interaction features:** Add temperature difference ($\text{Process Temp} - \text{Air Temp}$), mechanical power ($\text{Torque} \times \text{RPM}$), and overstrain ($\text{Tool wear} \times \text{Torque}$) as explicit inputs.
2. **Probability calibration:** Apply `CalibratedClassifierCV` (Platt scaling or isotonic regression) on a validation fold so scores match actual failure rates.
3. **Cost-based cut-off rules:** Combine calibrated probabilities with plant downtime and inspection costs to choose the economically optimal queue size.
4. **Time-series validation:** Test the pipeline on longitudinal plant data using chronological train/test splits.

---

## 11. Quick viva defense reference for the team

### Presentation timing (15 minutes max + 5 minutes Q&A)
Keep the 10 slides in `PRESENTATION.pptx` to about `1.3 minutes` per slide (`~13 minutes` total) to avoid the overtime penalty. Every member must attend on time and be ready to answer questions directed to them.

### Key questions the panel may ask
- **Why logistic regression instead of a complex tree or neural network?**  
  It fits the course syllabus, outputs continuous scores to rank an inspection queue, handles the `3.39%` failure rate via `class_weight="balanced"`, and gives transparent weights (`outputs/model_coefficients.csv`) that engineers can check. Even as a simple linear baseline, it reaches `0.907` test `ROC-AUC` (`0.900` in 5-fold CV).
- **Why does the dummy baseline have higher accuracy (`96.60%`) than your model (`95.30%`)?**  
  Because `96.61%` of the dataset is non-failures. A dummy model that predicts "no failure" for every machine is right `96.60%` of the time on the test set (`1,932 / 2,000`), but its recall is `0%` (`0 / 68` failures caught). That is why accuracy alone is misleading for rare events.
- **Why did you drop `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`?**  
  Those columns are the post-failure mode indicators that define `Machine failure` itself (`330` of `339` failures have at least one flag equal to `1`). Using them as predictors would leak the outcome into the inputs.
- **How was the `0.8251` threshold chosen?**  
  We split the `8,000` training rows into `6,000` fit rows and `2,000` validation rows (`random_state=43`) and chose the threshold that maximized the $F_2$ score on the validation split. The test set was never used to tune the threshold.
- **Why is the `Process temperature [K]` coefficient negative (`-1.231`) while `Air temperature [K]` is positive (`+1.781`)?**  
  Air and process temperatures move together ($r = +0.876$). In this dataset, Heat Dissipation Failure (`HDF`) happens when the gap between process temperature and air temperature drops below `8.6 K`. A positive weight on air temperature (`+1.781`) paired with a negative weight on process temperature (`-1.231`) increases the risk score whenever that temperature gap narrows.
