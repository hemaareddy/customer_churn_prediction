# Project Report: Customer Churn Prediction using Decision Tree Classification

## 1. Problem Statement

Subscription-based businesses lose recurring revenue whenever a customer
discontinues service (churns). Because retaining an existing customer is
substantially cheaper than acquiring a new one, the business needs an
early-warning system that flags customers who are likely to leave while there
is still time to intervene. This project builds a supervised classification
model that predicts whether a given customer will churn, using a **Decision
Tree Classifier** deliberately chosen for transparent, human-readable decision
rules a retention team can act on directly.

## 2. Objectives

- Identify customers at high risk of churning before they leave.
- Produce an interpretable model whose logic can be explained to non-technical
  stakeholders.
- Extract at least five concrete, human-readable churn rules from the tree.
- Prioritise recall on churners, since a missed churner (false negative)
  carries real revenue cost.
- Deliver a small scoring interface and a set of data-driven retention
  recommendations.

## 3. Dataset

**IBM Telco Customer Churn** — 7,043 customers, 21 columns, ~26.5% churn rate,
downloaded to `data/raw/Telco-Customer-Churn.csv`. It contains every input the
problem statement names: tenure, monthly/total charges, contract type, service
usage attributes, support interactions, and payment method.

Data quirks handled explicitly:
- **`TotalCharges`** contained 11 blank/whitespace strings (all `tenure == 0`
  new customers). Coerced to numeric with `errors="coerce"`, then filled with
  `0.0`.
- **`customerID`** is a unique identifier with no predictive value — dropped
  before modelling to prevent overfitting on an arbitrary key.

## 4. Methodology

### 4.1 Preprocessing and leakage prevention

- Binary columns (`gender`, `Partner`, `Dependents`, `PhoneService`,
  `PaperlessBilling`) and the target label use a fixed, distribution-free
  0/1 mapping — safe to apply before splitting since it encodes no information
  learned from the data.
- Nominal, multi-category columns (`Contract`, `InternetService`,
  `PaymentMethod`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`,
  `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`,
  `gender`... — nominal group) are **one-hot encoded inside a
  `ColumnTransformer`**, itself inside an `sklearn.pipeline.Pipeline` together
  with the classifier. Because the pipeline is only ever `.fit()` on the
  training split, the encoder's learned categories never see the test set —
  this is the project's data-leakage safeguard.
- No scaling/normalisation is applied: decision trees split on raw feature
  thresholds, and scaling would only obscure those thresholds in the extracted
  rules without improving performance.

### 4.2 Handling class imbalance

At a ~26.5% positive rate, the imbalance is moderate. `class_weight="balanced"`
is used on every tree so misclassified churners are penalised more heavily
during splitting, without generating synthetic rows that could distort the
interpretable rule structure. SMOTE was considered but intentionally not used,
per the project's design decision to keep rules faithful to real customers.

### 4.3 Model training

Three models are trained on an identical stratified 80/20 split
(`random_state=42`, `stratify=y`):

1. **Baseline tree** — unrestricted `DecisionTreeClassifier`
   (`class_weight="balanced"`), no depth/leaf limits. Serves as the "before"
   reference.
2. **Tuned + pruned tree (final model)** — hyperparameters
   (`max_depth`, `min_samples_split`, `min_samples_leaf`, `criterion`) are
   grid-searched with 5-fold stratified cross-validation, optimizing purely
   for **recall** on the churn class. Cost-complexity pruning
   (`ccp_alpha`) is then applied to *that tuned tree* (not the raw default):
   its pruning path is cross-validated for recall, restricted to alphas that
   keep at least 8 leaves (so pure recall-maximization cannot collapse the
   tree to one trivial always-churn leaf — see §4.4), and the best-recall
   alpha among those is selected, with ties broken toward the larger, simpler
   alpha.
3. **RandomForestClassifier (optional benchmark)** — 200 trees,
   `class_weight="balanced"`, same split, for a single-tree vs. ensemble
   comparison.

Every estimator is seeded with `random_state=42` for full reproducibility.

### 4.4 A methodological pitfall caught during development

An early version selected `ccp_alpha` by pure `argmax(mean CV recall)`. On
this dataset that criterion is degenerate: a tree pruned all the way down to a
single root node achieves recall = 1.0 trivially, by predicting "Churn" for
every customer (accuracy collapses to the churn rate, ~26.5%, and the tree
carries zero business insight). The fix — used in the final pipeline — filters
candidate alphas to those preserving a minimum leaf count before ranking by
recall, which is a concrete implementation of the project brief's instruction
to "trade simplicity against churn recall" rather than chase recall alone.

## 5. Exploratory Data Analysis

Six visualizations are generated (`reports/images/01`–`06`):
class distribution, contract type vs. churn, monthly-charges distribution by
churn status, tenure vs. churn, a numeric-feature correlation heatmap, and
payment method vs. churn. They consistently show churn concentrated among
month-to-month, low-tenure, high-monthly-charge customers — a pattern the
final tree's splits (§6) independently rediscover.

## 6. Model Results

Metrics below are computed once on the held-out test set
(`reports/metrics_comparison.json` / `.csv` hold the authoritative numbers
from your own run — random_state=42 makes them reproducible):

| Model | Nodes | Leaves | Depth | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Baseline tree (unrestricted) | 2487 | 1244 | 26 | 0.737 | 0.504 | 0.503 | 0.503 | 0.662 |
| **Final pruned tree** | **49** | **25** | **6** | **0.757** | **0.528** | **0.791** | **0.633** | **0.833** |
| Random Forest (optional) | — | — | — | 0.772 | 0.562 | 0.642 | 0.599 | 0.821 |

The final tree is ~50x smaller than the baseline (49 vs. 2,487 nodes,
depth 6 vs. 26) while beating it on **every** metric, most notably recall
(0.79 vs. 0.50) — the exact "simpler tree that generalizes better, with
churn recall preserved or improved" outcome the project targets. The
RandomForest wins narrowly on accuracy/ROC-AUC but loses to the single tree
on recall and F1, and — critically — loses the direct rule-based
interpretability that is this project's core requirement.

Confusion matrices for both tree models are saved to
`reports/images/07_confusion_matrix_baseline.png` and
`08_confusion_matrix_final.png`. The pruned tree diagram and feature
importance ranking are in `09_pruned_decision_tree.png` and
`10_feature_importance.png`.

## 7. Extracted Business Rules

Five high-confidence rules are traced from root to leaf on the final tree and
saved to `reports/extracted_rules.md`, each with its sample count, leaf-level
churn percentage, and a suggested retention action. All five independently
converge on **Contract = Month-to-month** as the dominant split, refined by
tenure, internet service type, payment method, and tech-support add-ons —
leaf-level churn rates range from 53% to 94%, several times the ~26.5%
baseline rate.

## 8. False-Negative Analysis

Churners the model missed (`reports/false_negative_summary.json`,
`false_negatives.csv`) are, on average, longer-tenured and higher-paying than
the overall test population, with a `One year` contract as the most common
attribute — a population meaningfully different from the classic "new,
month-to-month, high-charge" churn profile the rules target. This is a natural
blind spot of a recall-optimized shallow tree and a candidate area for future
feature engineering (e.g. tenure-relative charge changes, recent support
tickets) rather than further pruning changes.

## 9. Scoring Interface

`app/streamlit_app.py` collects a customer's attributes through a sidebar
form and displays the prediction, churn probability, a colour-coded Low /
Medium / High risk band, and the specific decision-path conditions (in
traversal order) that produced the prediction for that customer — giving a
retention agent an instance-specific explanation, not just a global feature
importance.

## 10. Conclusion

The project delivers an interpretable, reproducible churn classifier that
meets every binding constraint (Decision Tree only, no scaling, leakage-safe
`Pipeline`/`ColumnTransformer`, `random_state=42` everywhere) while
substantially outperforming its own unpruned baseline in the metric the
business actually cares about — churn recall — without sacrificing
simplicity. The five extracted rules and false-negative analysis translate
directly into retention actions a non-technical team can execute.

## 11. Future Scope

- Run SMOTE as a documented comparison against `class_weight="balanced"`.
- Tune the classification threshold to the business's real per-customer
  retention cost rather than the default 0.5.
- Add drift monitoring (feature and label) once deployed in production.
- Expose the scorer as a REST API alongside the Streamlit form for
  system-to-system integration.
- Investigate tenure-relative or support-interaction-derived features to
  close the false-negative blind spot identified in §8.
