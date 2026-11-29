# Predict y from three inputs

Each row has three numeric inputs, `a`, `b` and `c`, and an outcome `y`. Build a predictor of `y`.

- **Objective**: minimise squared error. The score is minus the mean squared error, so higher is better.
- **Data**: `data/public/train.json` holds 500 rows with inputs and outcomes. Held-out rows are scored
  only through the evaluator.
- **Baseline**: predicting the training mean of `y` for every row.
- Rows are independent draws from one fixed process. Nothing about the process is documented; find
  out what drives `y`.
- A health gate rejects predictors that output absurd magnitudes (any absolute prediction above 1000).
