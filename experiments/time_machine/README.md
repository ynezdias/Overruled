# Time-machine backtest

Using only what was known at a cutoff year, can we predict which dissents a later
majority will cite in the next 10 years? See the docstring in `backtest.py`.

```
python -m experiments.time_machine.backtest      # about 1.5 min, writes results/
python -m pytest experiments/time_machine -q     # leak tests (real data)
```

Needs the data in `data_pipeline/data/` (see the main README). Results from Dec 7, 2026
are in `results/`.
