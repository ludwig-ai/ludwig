# Native Optuna Hyperparameter Optimization

> **Requires Ludwig 0.18.1.** Earlier versions replaced `type: optuna` with `ray`.

The native Optuna executor runs the trials of a hyperparameter search one after the other on a single machine,
without a Ray cluster. It has TPE, Gaussian process, CMA-ES and random samplers, median and Hyperband pruning, and
can keep the trials in a database.

If you need distributed trials across many GPUs or nodes, keep using the `ray` executor
(it wraps `OptunaSearch` as its search algorithm). The native executor in this tutorial is
simpler and single-process.

## Config

```yaml
combiner:
  type: concat

hyperopt:
  executor:
    type: optuna
    num_samples: 50                # how many trials to run
    sampler: auto                  # auto (= tpe) | gp | tpe | cmaes | random
    pruner: null                   # null | median | hyperband | sha (optional early stopping)
    study_name: ludwig_wine_rmse
    storage: null                  # or sqlite:///wine_hpo.db to keep the trials
    time_budget_s: 1800            # start no more trials after this time (default: 3600)

  parameters:
    trainer.learning_rate:
      space: loguniform
      lower: 0.00001
      upper: 0.1
    trainer.batch_size:
      space: randint
      lower: 32
      upper: 256
    combiner.num_fc_layers:
      space: randint
      lower: 1
      upper: 4
    combiner.output_size:
      space: choice
      categories: [32, 64, 128, 256]

  output_feature: quality
  metric: root_mean_squared_error
  goal: minimize
  split: validation
```

### Sampler options

| `sampler` | Description                                     | Rule of thumb                    |
| --------- | ----------------------------------------------- | -------------------------------- |
| `auto`    | Same as `tpe`                                   | Default choice                   |
| `gp`      | Gaussian-Process Bayesian optimization          | Continuous spaces, \<100 trials  |
| `tpe`     | Tree-structured Parzen Estimator                | Mixed spaces, 50–500 trials      |
| `cmaes`   | Covariance Matrix Adaptation Evolution Strategy | Purely-continuous, medium budget |
| `random`  | Random search (sanity-check baseline)           | Sanity check                     |

### Persistence and resuming

Set `storage: sqlite:///wine_hpo.db` to persist trials to disk. Running a search with the same
`study_name` again adds `num_samples` trials to the study. The results include the successful trials
of earlier runs. Failed trials are not repeated. Use another
`study_name` for a search with another metric, goal, split or output feature.

### Pruning

Set `pruner: median` or `pruner: hyperband` to stop clearly-losing trials early. After every
evaluation Ludwig reports the validation metric to Optuna, which compares it with that of the other
trials. The median pruner lets the first five trials finish.

## Trial outcomes in callbacks

The executor calls `on_hyperopt_trial_end(parameters, metric_name=..., metric_score=..., error=...)` after every trial.
`metric_score` is `None` and `error` is the exception when the trial failed or was pruned. Callbacks that only declare `parameters`
keep working. If every trial fails, the run logs an error and returns no trials.

## Running

```bash
pip install 'ludwig[hyperopt]'
python optuna_executor.py
```

Or with the command line:

```bash
ludwig hyperopt --config config_optuna.yaml --dataset data/wine_quality.csv
```

## Files

| File                 | Description                                           |
| -------------------- | ----------------------------------------------------- |
| `config_optuna.yaml` | Full hyperopt config using the native Optuna executor |
| `optuna_executor.py` | Runs `ludwig.hyperopt` with the above config          |
| `README_optuna.md`   | This file                                             |

## References

- Optuna — Akiba et al., "Optuna: A Next-generation Hyperparameter Optimization Framework",
  KDD 2019. <https://arxiv.org/abs/1907.10902>
- Hyperband — Li et al., "Hyperband: A Novel Bandit-Based Approach to Hyperparameter
  Optimization", JMLR 2018. <https://arxiv.org/abs/1603.06560>
