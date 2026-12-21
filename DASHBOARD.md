# Dashboard guide

The Streamlit dashboard (`dashboard/`) explores the dataset and serves the
saved models. Run it from the repo root:

```bash
streamlit run dashboard/app.py
```

## Pages

- **Home** (`home.py`) - the workspace landing view: subject performance at a
  glance and pointers into the analysis pages.
- **Overview** (`pages/1_Overview.py`) - dataset at a glance: academic
  performance, the final-grade (G3) distribution, and a preview of the raw
  rows.
- **Student Analysis** (`pages/2_Student_Analysis.py`) - per-student view:
  academic snapshot and performance, student characteristics, and attendance
  analysis.
- **Performance Prediction** (`pages/3_Performance_Prediction.py`) - enter
  student information and get the regression model's estimate of the final
  grade (G3, 0-20), with the pass/fail message derived from that estimate.
- **Risk Analysis** (`pages/4_Risk_Analysis.py`) - enter student information
  and get the classification model's at-risk probability (G3 below 10), plus
  a dataset-wide risk overview.
- **Model Performance** (`pages/5_Model_Performance.py`) - regression and
  classification evaluation numbers, evaluation visualizations, and SHAP
  explanations of what drives the models.

## How predictions are wired

Both prediction pages call the shared module `src/models/prediction.py`:

- `predict_final_grade` - regression estimate of the final grade
- `predict_at_risk` - classification at-risk flag and probability

so the app and the training pipeline can never drift apart.

## Modes

Every task runs in two modes:

- **early** - background and behavior data only, before any exam grades exist
- **later** - adds the period grades G1 and G2

The mode matters: later-mode models are far more reliable (see the results
tables in the README).


## What a target pass rate takes

`students_needed_for_target(grades, target_percent)` turns "can this class
reach 80%?" into a count: the pass rate now, the number of students in total
who must be at or above the pass mark, and how many more than today. It uses
the same pass line as `pass_rate`, so the two numbers can be shown side by
side without disagreeing. A target already met answers zero, and a target
outside 0 to 100 is refused rather than silently clamped.

## The class headline

`pass_rate(grades)` in `src/analysis/class_stats.py` is the one number a
teacher reads first: the share of the class at or above the pass mark, as a
percentage with one decimal. It uses the same pass line as `class_summary` and
`at_risk_grades` (10 out of 20 unless another mark is passed in), so the
headline, the band counts and the help list can never disagree about who
passed.
