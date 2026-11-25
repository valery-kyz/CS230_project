# Tests

From `project_demo/` with the demo dependencies installed, run:

```bash
python -m unittest discover -s tests
```

The suite uses synthetic data to check cached download retries, cohort and
split rules, model behavior, inspection, and fresh-process inference parity.
The cached download tests supply fixture responses at the API boundary.

[`fixtures.py`](fixtures.py) generates the raw files and a sample JSON request
for the [offline walkthrough](../README.md#try-the-offline-fixture).
