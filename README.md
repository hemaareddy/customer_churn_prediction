# Customer Churn Prediction using Decision Tree Classification

An interpretable machine learning system that predicts whether a telecom subscriber
will churn, built around a single, human-readable **Decision Tree Classifier** rather
than a black-box ensemble. The project ships a full reproducible pipeline, an
Explainable AI dashboard, an Analytics dashboard, and a PDF/CSV reporting layer —
all reused from the same trained model, with nothing retrained between sessions.

## Project Overview

This project builds an early-warning classifier for a telecom provider that flags
customers likely to cancel their subscription (churn), explains *why* the model
thinks so in plain business language, and turns that explanation directly into a
retention recommendation. It is designed to be both a working scoring tool and a
presentation-ready academic deliverable.

## Business Problem

Subscription businesses lose recurring revenue every time a customer churns, and
retaining an existing customer is far cheaper than acquiring a new one. The problem
is not just "will this customer leave," but "why, and what should we do about it" —
which is why the project deliberately trades a small amount of raw accuracy for a
model whose reasoning a non-technical retention team can read, trust, and act on.

## Objectives

- Identify customers at high risk of churning before they leave.
- Produce an interpretable model whose logic can be explained to non-technical
  stakeholders.
- Extract at least five concrete, human-readable churn rules from the tree.
- Prioritize recall on churners, since a missed churner (false negative) carries
  real revenue cost.
- Deliver a scoring interface, business-rule extraction, retention
  recommendations, and exportable reports — not just a metric.

Design decisions (imbalance handling, evaluation metric, pruning strategy, data
splitting protocol) follow the project planning document and are summarized below:

| Decision | Choice |
|---|---|
| Primary model | `sklearn.tree.DecisionTreeClassifier` only |
| Class imbalance | `class_weight="balanced"` |
| Primary metric | Recall on the churn class (F1 as a balance check, ROC-AUC as tiebreaker) |
| Pruning | `GridSearchCV` (scoring=`recall`) then cost-complexity pruning (`ccp_alpha`) |
| Data split | Stratified 80/20 train/test, `random_state=42` everywhere |
| Feature scaling | None — trees are scale-invariant; raw thresholds stay interpretable |
| Leakage prevention | `ColumnTransformer` + `Pipeline`, fit on training folds only |

## Dataset

**IBM Telco Customer Churn** dataset — 7,043 customers, 21 columns, ~26.5% churn
rate. It is downloaded once into `data/raw/Telco-Customer-Churn.csv` and includes
tenure, monthly/total charges, contract type, service usage attributes, support
interactions, and payment method — every input the problem statement requires.

Known data quirks handled explicitly in `src/data_preprocessing.py`:
- `TotalCharges` has 11 blank/whitespace strings (new customers with `tenure == 0`);
  coerced to numeric and filled with `0.0`.
- `customerID` is dropped — a unique identifier has no predictive value.

## Project Structure

```
project/
├── data/
│   ├── raw/                  # Telco-Customer-Churn.csv (source dataset)
│   └── processed/            # cleaned_telco_churn.csv (post-cleaning output)
├── notebooks/
│   └── churn_analysis.ipynb  # reproducible, step-by-step analysis notebook
├── src/
│   ├── utils.py               # paths, constants, save/load helpers
│   ├── data_preprocessing.py  # cleaning, encoding, train/test split
│   ├── eda.py                 # exploratory visualizations
│   ├── train.py               # baseline tree, GridSearchCV tuning, ccp pruning
│   ├── evaluate.py            # metrics, plots, rule extraction, false-negative analysis
│   └── predict.py             # single-customer scoring used by the Streamlit app
├── models/                    # saved joblib pipelines (baseline, final, random forest)
├── reports/
│   ├── images/                 # EDA, confusion matrix, tree, feature-importance, ROC plots
│   ├── metrics_comparison.json / .csv
│   ├── extracted_rules.md
│   ├── false_negative_summary.json / false_negatives.csv
│   ├── sample_predictions.json
│   └── PROJECT_REPORT.md
├── app/
│   ├── streamlit_app.py       # main entry point: sidebar form + page assembly
│   ├── dashboard.py           # Analytics Dashboard (EDA, metrics, confusion matrix, ROC)
│   ├── explainability.py      # Explainable AI: tree viz, feature importance, decision
│   │                           # path, business rules, what-if analysis, viva talking points
│   ├── project_info.py        # evaluation checklist, model summary, workflow, tech
│   │                           # stack, project structure, limitations, viva Q&A
│   └── reporting.py           # PDF report + CSV export for a single prediction
├── main.py                    # runs the entire pipeline end-to-end
├── requirements.txt
└── README.md
```

Brief role of each top-level folder:
- **`data/`** — the dataset in its raw and cleaned form.
- **`models/`** — already-trained pipelines, loaded by the app without retraining.
- **`src/`** — the reproducible ML pipeline (preprocessing → training → evaluation).
- **`app/`** — the Streamlit application and every dashboard layer on top of it.
- **`reports/`** — every generated metric, chart, rule, and analysis artifact.
- **`requirements.txt`** — pinned dependencies for a reproducible environment.
- **`README.md`** — this document.

## Installation

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Running the Application

**1. Run the full pipeline** (cleans data, trains baseline + tuned + pruned trees,
generates every plot/report/rule, saves models):

```bash
python main.py
```

This is fully reproducible — every estimator is seeded with `random_state=42`, and
the raw dataset already lives in `data/raw/`.

**2. Launch the scoring interface** (after `main.py` has produced `models/final_pruned_tree.joblib`):

```bash
streamlit run app/streamlit_app.py
```

The app opens with a customer-profile form in the sidebar. After clicking
**Predict Churn Risk**, the page reveals the risk explanation, business-friendly
top factors, decision path, retention recommendations, a what-if simulator, a
customer risk summary, and PDF/CSV export buttons — followed by the permanent
Explainable AI, Project Documentation, and Analytics Dashboard sections.

Use the **📸 Presentation Mode** button (top of the page) to enlarge spacing and
typography and hide developer-only controls for cleaner screenshots, and the
**🎓 Evaluation Mode** / **🎤 Viva Preparation** sections for demo talking points.

**3. Explore the analysis notebook**:

```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

## Screenshots

*(Populate after running `main.py` and the Streamlit app.)*

- `reports/images/01_class_distribution.png` — churn class balance
- `reports/images/09_pruned_decision_tree.png` — final tree visualization
- `reports/images/10_feature_importance.png` — feature importance ranking
- `reports/images/11_roc_curve.png` — ROC curve for the final model
- `[Add a screenshot of the Streamlit scoring form + risk explanation here]`
- `[Add a screenshot of the Explainable AI decision-path view here]`
- `[Add a screenshot of the exported PDF report here]`

## Results

Baseline (unrestricted) tree vs. the final tuned + cost-complexity-pruned tree,
evaluated once on the held-out test set (`random_state=42`, fully
reproducible — re-running `main.py` reproduces these exact numbers, also
written to `reports/metrics_comparison.json` / `.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Nodes | Leaves | Depth |
|---|---|---|---|---|---|---|---|---|
| Baseline tree (unrestricted) | 0.737 | 0.504 | 0.503 | 0.503 | 0.662 | 2487 | 1244 | 26 |
| **Final pruned tree** | **0.757** | **0.528** | **0.791** | **0.633** | **0.833** | **49** | **25** | **6** |
| Random Forest (optional benchmark) | 0.772 | 0.562 | 0.642 | 0.599 | 0.821 | — | — | — |

The final tree is ~50x smaller than the baseline (49 vs. 2,487 nodes) while
beating it on every metric, especially recall (0.79 vs. 0.50) — the "simpler
tree that generalizes better, with recall preserved or improved" outcome the
project targets.

## Evaluation Metrics

- **Accuracy** — overall share of customers correctly classified. Reported but
  never used as the tuning target, since ~73% accuracy is achievable by predicting
  "No Churn" for everyone.
- **Precision** — of customers predicted to churn, how many actually did.
- **Recall** *(primary tuning metric)* — of customers who actually churned, how
  many the model caught. The costliest error here is a missed churner.
- **F1 Score** — harmonic mean of precision and recall, used as a balance check.
- **ROC-AUC** — how well the model separates churners from non-churners across
  every threshold; used as a tiebreaker.

A false-negative analysis — the churners the model missed — is in
`reports/false_negative_summary.json`.

## Business Rules

At least five extracted, human-readable business rules — each with its sample
count, leaf-level churn percentage, a business interpretation, and a suggested
retention action — live in `reports/extracted_rules.md` and are rendered live in
the app's **📖 Business Rules Learned by the Model** section. All top rules
converge on `Contract = Month-to-month` as the dominant signal, refined by
tenure, internet service type, payment method, and tech-support add-ons, with
leaf-level churn rates ranging from ~53% to ~94% (vs. a ~26.5% baseline rate).

## Future Scope

- Random Forest / Gradient Boosting / XGBoost as further ensemble comparisons
  (a Random Forest benchmark is already included).
- A real-time prediction API (e.g. FastAPI) alongside this Streamlit interface.
- Cloud deployment (Streamlit Community Cloud, Azure, or AWS).
- Customer segmentation to tailor retention offers beyond a single risk score.
- Automated retraining as new customer data becomes available.
- SMOTE / other resampling as a documented comparison against class weighting.
- Cost-sensitive thresholds tuned to the business's real per-customer retention cost.

## Author

Prepared as an academic machine learning project demonstrating an end-to-end,
interpretable churn-prediction pipeline — from raw data through a production-style
Explainable AI and reporting interface.
