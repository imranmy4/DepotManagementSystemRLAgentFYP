# Training and evaluation

Everything here uses only the `depot` core package. Settings come from `configs/config.ini`;
any setting can be overridden on the command line as `--<setting> value`
(precedence: code defaults < `config.ini` < command line).

## Train (`train.py`)

```bash
python training/train.py --smoke                 # ~30k steps: checks the wiring, then deleted
python training/train.py                         # full run: config.ini as is
python training/train.py --seed 1 --total_timesteps 5000000   # overrides
python training/train.py --w_reshuffle 4         # any [depot] / [reward] / [train] setting
python training/train.py --resume                # continue the latest run from its last checkpoint
                                                 # (with its own config_used.ini, not config.ini)
python training/train.py --resume <run_id>
python training/train.py --device cpu            # without a GPU (much slower)
```

- Algorithm: MaskablePPO (sb3-contrib) with VecNormalize on the reward, 14 environments,
  the per-slot scoring network from `depot/policy.py` (`--policy mlp` for a plain MLP).
- Each episode starts from a randomly filled yard (0–95 %) with random container ages, and
  random demand levels, so one model covers empty to nearly full yards. Episodes last 30 days
  (a window into a yard that never ends: the end is a time limit, not a final state). Longer
  episodes with demand that pulls the yard towards a typical occupancy are available
  (`n_ticks_max`, `demand_target_fill`) but did not help; `evaluate.py --n_ticks 365
  --demand_target_fill 0.4 --demand_target_fill_max 0.85` runs a continuous-year evaluation.
- Every 200k steps the current model plays the same 50 fixed episodes; the best one is kept as
  `best_model`. The learning curve flattens after about 5–6M steps; a full 10M-step run takes
  about 2–3 hours on a GPU.
- Final results use 3 seeds (`--seed 0`, `1`, `2`).

### Run folders
Each run gets `models/<run_id>/` (`run_YYYYmmdd-HHMMSS`) and `logs/<run_id>/`:

| File | What |
|---|---|
| `config_used.ini` | the exact settings of this run; evaluation and deployment always use these |
| `best_model.zip` + `best_vec_normalize.pkl` | the best checkpoint and its normalizer |
| `depot_ppo_<N>_steps.zip` + normalizer | periodic checkpoints (used by `--resume`) |
| `depot_ppo_final.zip` + `vec_normalize.pkl` | the model at the end of training |
| `evaluations.npz` | the periodic evaluation results |

A finished run is written to `models/CURRENT`, the default run for evaluation and promotion.
A model is only usable together with its normalizer and its `config_used.ini`.

```bash
training/tensorboard.sh [run_id]                 # learning curves (default: the latest run)
```

## Evaluate (`evaluate.py`)

```bash
python training/evaluate.py                      # CURRENT run vs baselines, 50 episodes
python training/evaluate.py --run <run_id> --episodes 100
python training/evaluate.py --stress             # the benchmark: 22 scenarios
python training/evaluate.py --max_in 15          # change the conditions ([depot] settings)
```

All policies play the same seeded episodes, so the comparison is paired. Policies:
**Random**, **FIFO** (release the oldest, place on the shortest stack), **Nearest** (release
the one closest to the crane), **Planner** (a strong heuristic priced with the reward's own
weights: overdue containers first, then the best trade-off of age, travel and reshuffles;
placement that avoids cliffs, then prefers the stack with the youngest containers and the best pyramid fit), **NoDig** (the Planner
restricted to top containers, so it never reshuffles), and the **Agent** (deterministic).

Output: a summary table (reward, reshuffles per 100 releases, dig rate, crane travel per
release, idle time, age at release, cliffs, full stacks, overdue; `*` marks the best), the agent against the best
baseline per metric, the agent's decision time, and details per episode and of the yard's shape.

`--stress` runs every combination of yard fill (0, 10, …, 90, 95 %) and mean container age
(`stress_age_means`, a younger and an older yard): 22 scenarios × 30 episodes, a table per metric, agent vs Planner per scenario,
and averages over all scenarios and over the young / old groups. The benchmark settings are in
`[eval]` of `config.ini`.

Rewards are only comparable within one table: the stress grid is weighted towards full, old
yards, so its numbers differ from a plain evaluation.

## Significance test (`significance.py`)

```bash
python training/significance.py                              # the CURRENT run
python training/significance.py --runs <run_a> <run_b> <run_c>   # one run per training seed
```
Compares the agent with the Planner, NoDig, FIFO and Nearest on the same episodes, one paired difference per
episode. For reshuffles, travel and idle time (and separately overdue and cliffs) it prints the difference
with a 95 % bootstrap interval, the p-value of a paired sign-flip permutation test, and that p-value after
Holm's correction for the number of comparisons. With several runs, the agent's value is their mean, and a
table shows the spread between training seeds. Settings: `[significance]` in `config.ini`.

## Promote a model to deployment (`promote.py`)

```bash
python training/promote.py                       # the CURRENT run
python training/promote.py <run_id>              # a specific run
```
Copies the run's model, normalizer and `config_used.ini` into `deploy/model/`, plus a `SOURCE`
label (`<run_id>/best_model`) that the system records on every order it plans.
Deployment only ever loads `deploy/model/`, so training a new run never changes the deployed
model until it is promoted. Restart the API and the worker afterwards (see
[deploy/README.md](../deploy/README.md)).

The deployed yard layout must match the model's: changing the yard size means training a new
model and reseeding the database.
