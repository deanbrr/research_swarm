# Candidate interface

A candidate is one Python file that defines

```python
def predict(rows):
    """rows: list of dicts {"a": float, "b": float, "c": float}.  Return a list of floats, one per row."""
```

Rules:

- `predict` is a pure function of the rows it is given. No files, no network, no global state that
  depends on earlier calls.
- Fit whatever you like offline on `data/public/train.json`, then write the fitted numbers into the
  file as constants. The candidate itself cannot read the training file when it is scored.
- Standard library `math` and `numpy` are available.
- Predictions must be finite.
