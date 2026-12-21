# Student Performance Analysis 

**Live demo:** [Open the Student Performance Analysis app](https://laya-student-performance.streamlit.app/)

Machine learning on the UCI Student Performance dataset (two Portuguese 
schools). The project predicts a student's final grade (G3, 0-20) and 
flags students at risk of failing (G3 below 10), for both Mathematics 
and Portuguese. 

Each task runs in two modes: 

- **early** - uses only background and behavior data (no exam grades yet) 
- **later** - uses period grades G1 and G2 as well 

Four algorithms are compared for every task: Linear/Logistic Regression, 
Decision Tree, Random Forest and XGBoost. The best models are saved and 
explored in a Streamlit dashboard with SHAP explanations. 

The dashboard makes predictions through the shared prediction module 
(`src/models/prediction.py`): 

- `predict_final_grade` - regression estimate of the final grade 
- `predict_at_risk` - classification at-risk flag and probability 
- `grade_band` - turns a 0 to 20 grade into Fail, Pass, Good or Excellent 
- `risk_band` - turns an at-risk probability into Low (under 33%), Medium or High (66% or more) 
- `points_from_pass` - how many points a 0 to 20 grade is above (+) or below (-) the pass mark of 10 
- `percentile_rank` (in `src/analysis/class_stats.py`) - the share of the class at or below one grade, as a percentage
- `class_summary` (same file) - count, mean, median, highest, lowest and pass rate for a list of grades 
- `grade_distribution` (same file) - how many students sit in each band (Fail, Pass, Good, Excellent), as counts and as percentages 
- `at_risk_grades` (same file) - the grades below the pass mark, lowest first, so the dashboard can list who needs help 
- `grade_spread` (same file) - how wide the class is: the range and the sample standard deviation 
- `students_needed_for_target` (same file) - what a target pass rate takes: how many students in total must pass, and how many more than now 

The Performance Prediction page derives its pass/fail message from the 
regression estimate, while the Risk Analysis page uses the dedicated 
classification model's at-risk probability directly. 

## Results 

Best model per task, on held-out test data (see `reports/` for all four 
models per task): 

| Task | Best model | R2 | RMSE (out of 20) | 
|---|---|---|---| 
| Math grade, later | Random Forest | 0.83 | 1.89 | 
| Portuguese grade, later | Linear Regression | 0.85 | 1.21 | 
| Math grade, early | Random Forest | 0.31 | 3.78 | 
| Portuguese grade, early | XGBoost | 0.17 | 2.84 | 

At-risk flag (G3 below 10), best model per task by F1 on held-out test data: 

| Task | Best model | Accuracy | Precision | Recall | F1 | ROC-AUC | 
|---|---|---|---|---|---|---| 
| Math at-risk, later | Logistic Regression | 0.924 | 0.862 | 0.926 | 0.893 | 0.976 | 
| Portuguese at-risk, later | Logistic Regression | 0.923 | 0.647 | 0.733 | 0.688 | 0.959 | 
| Math at-risk, early | XGBoost | 0.722 | 0.619 | 0.481 | 0.542 | 0.714 | 
| Portuguese at-risk, early | Decision Tree | 0.838 | 0.385 | 0.667 | 0.488 | 0.749 | 

Early tasks catch barely half of at-risk students (recall around 0.5-0.67), 
which is expected before any exam grades exist; the later tasks are the 
reliable ones. Full per-model numbers are in `reports/classification_results.csv`. 

| Risk flag (G3 < 10) | Best model | F1 | ROC-AUC | 
|---|---|---|---| 
| Mathematics, later | Logistic Regression | 0.89 | 0.98 | 
| Portuguese, later | Logistic Regression | 0.69 | 0.96 | 

The pattern in these numbers is itself a finding: past grades predict 
final grades strongly, while background information alone is a much 
weaker predictor in both subjects. 

## Data 

Download the Student Performance dataset from the UCI Machine Learning 
Repository: 

https://archive.ics.uci.edu/dataset/320/student+performance 

Place the two CSV files here (this folder is git-ignored): 

```
data/raw/school/student-mat.csv
data/raw/school/student-por.csv
```
 
## Setup 

Python 3.11 or newer recommended. 

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```
 
## Run order 

```bash
# 1. Download the data (above)

# 2. Train and evaluate all models (writes reports/*.csv and saves models)
python -m src.models.train_regression
python -m src.models.train_classification

# 3. Generate the evaluation charts (writes reports/figures/)
python -m src.models.generate_evaluation

# 4. Open the dashboard (page guide: DASHBOARD.md)
streamlit run dashboard/app.py

# 5. Run the tests (181 tests)
pytest
```
 
## Project structure 

```
src/
  data/           dataset loading and preprocessing
  features/       feature engineering (early / later modes)
  models/         training, evaluation and the shared prediction module
  analysis/       class statistics such as percentile rank and class summary
  explainability/ SHAP analysis
  utils/          shared helpers
dashboard/        Streamlit app (6 pages) and its theme
notebooks/        exploration notebooks
tests/            pytest suite (30 files, 181 tests)
reports/          metrics CSVs and generated figures
DASHBOARD.md      what each dashboard page shows and how to read it
```
 
## A note on responsible use 

The early mode leans on sensitive background attributes (family 
situation, parents' education, alcohol use) to label students "at risk". 
This is a learning project on a public research dataset. Its predictions 
must never be used to judge or make decisions about real students. 

## Pinned versions

`requirements.txt` pins pandas, numpy, scikit-learn, xgboost, shap,
matplotlib, plotly, joblib and pytest to the versions the suite last ran with
(181 tests, 2026-12-19). Streamlit keeps a range because the dashboard is
exercised on the live Streamlit app rather than in the offline suite.

The grade scale (0 to 20) and the band lines (10, 14, 17) live once, in
`src/analysis/class_stats.py`. `src/models/prediction.py` imports them, so the
at-risk flag, `grade_band` and the class statistics cannot drift apart.
