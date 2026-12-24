"""Test whether the agent's costs differ significantly from the baselines' (NFR1a).

    python training/significance.py                              # the CURRENT run
    python training/significance.py --runs run_<a> run_<b> run_<c>   # one run per training seed

Every policy plays the same seeded episodes, so each episode gives one paired difference (agent
minus baseline; negative = the agent's cost is lower). With several runs the agent's value in an
episode is the mean over the runs. Per metric and baseline:
  difference  pooled over all episodes, as in evaluate.py, with a bootstrap confidence interval
  p           paired sign-flip permutation test (two-sided): if the policies were equal, each
              episode's difference would be as likely to be positive as negative. No assumption
              of normally distributed data.
  p (Holm)    p corrected for the number of comparisons made; the verdict uses this one
The test covers chance in the episodes, not in training: the per-run table shows how much the
training seed matters.
"""
import argparse
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from depot import config as configloader, runs
from depot.config import load_run_config
from evaluate import _baseline_policies, evaluate, make_agent_policies


@dataclasses.dataclass
class SignificanceConfig:
    """Settings of the significance test ([significance] in config.ini)."""
    test_episodes: int = 50        # paired episodes per policy
    n_resamples: int = 20000       # sign flips / bootstrap samples per comparison
    alpha: float = 0.05            # significance level (intervals cover 1 - alpha)
    test_baselines: str = "Planner,NoDig,FIFO,Nearest"
    workers: int = 4               # policies evaluated at the same time


# (label, per-episode key from evaluate.run_episode, scale, per release?). Lower is better.
NFR1A_METRICS = [("Reshuffles /100", "reshuffles", 100.0, True),
                 ("Travel /release", "crane_travel", 1.0, True),
                 ("Idle (days)", "yard_dwell", 1.0, False)]
OTHER_METRICS = [("Overdue %", "overdue", 1.0, False),
                 ("Cliffs %", "cliffs", 1.0, False)]


def episode_values(res, metric):
    """Per-episode contributions whose mean is the metric as evaluate.py pools it.

    Per-release metrics are divided by the mean number of releases, not each episode's own, so
    episodes with few releases don't count more than their share."""
    _, key, scale, per_release = metric
    return scale * res[key] / (res["outbound"].mean() if per_release else 1.0)


def sign_flip_p(diff, n_resamples, rng):
    """Two-sided p-value of the mean paired difference under random sign flips."""
    diff = np.asarray(diff, dtype=float)
    observed = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, diff.size))
    # Tolerance: a flip that gives the same mean up to rounding counts as equally extreme.
    extreme = (np.abs((signs * diff).mean(axis=1)) >= observed - 1e-12).sum()
    return (extreme + 1) / (n_resamples + 1)


def bootstrap_ci(diff, n_resamples, alpha, rng):
    """Percentile interval of the mean difference, resampling episodes."""
    diff = np.asarray(diff, dtype=float)
    means = diff[rng.integers(0, diff.size, size=(n_resamples, diff.size))].mean(axis=1)
    return tuple(np.quantile(means, [alpha / 2, 1 - alpha / 2]))


def holm(p_values):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (p.size - np.arange(p.size)))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def compare(agent, baselines, metrics, cfg):
    """One row per metric x baseline, Holm-corrected together."""
    rng = np.random.default_rng(0)
    rows = []
    for metric in metrics:
        a = episode_values(agent, metric)
        for name, res in baselines.items():
            b = episode_values(res, metric)
            low, high = bootstrap_ci(a - b, cfg.n_resamples, cfg.alpha, rng)
            rows.append(dict(metric=metric[0], baseline=name, agent=a.mean(), base=b.mean(),
                             diff=(a - b).mean(), low=low, high=high,
                             p=sign_flip_p(a - b, cfg.n_resamples, rng)))
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
        row["verdict"] = ("no difference shown" if p >= cfg.alpha
                          else "agent lower" if row["diff"] < 0 else "AGENT HIGHER")
    return rows


def _play(job):
    """Worker: one policy (a baseline name, or an agent run folder) on the test episodes."""
    name, run_dir, depot_config, reward_config, n = job
    if name != "Agent":
        return evaluate(_baseline_policies()[name], depot_config, reward_config, n)
    policies, _ = make_agent_policies(depot_config, run_dir)
    if not policies:
        raise FileNotFoundError(f"no loadable model in {run_dir}")
    return evaluate(policies["Agent"], depot_config, reward_config, n)


def _fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def _print_rows(title, rows, alpha):
    print(f"\n{title}")
    head = (f"{'metric':<17}{'baseline':<10}{'agent':>8}{'base':>8}{'diff':>9}"
            f"{f'{1 - alpha:.0%} interval':>20}{'p':>9}{'p (Holm)':>10}  verdict")
    print(head + "\n" + "-" * (len(head) + 12))
    for r in rows:
        interval = f"{r['low']:+.2f} .. {r['high']:+.2f}"
        print(f"{r['metric']:<17}{r['baseline']:<10}{r['agent']:>8.2f}{r['base']:>8.2f}"
              f"{r['diff']:>+9.2f}{interval:>20}{_fmt_p(r['p']):>9}{_fmt_p(r['p_holm']):>10}  {r['verdict']}")


def main():
    ap = argparse.ArgumentParser(description="Paired significance test: agent vs baselines.")
    ap.add_argument("--runs", nargs="+", default=[None],
                    help="run ids / paths, one per training seed (default: CURRENT)")
    configloader.add_cli_args(ap, SignificanceConfig)
    args = ap.parse_args()
    cfg = configloader.apply_cli(configloader.load_dataclass(
        SignificanceConfig, configloader.read_ini(), "significance"), args)

    run_dirs = [runs.resolve_run_dir(r) for r in args.runs]
    if len({os.path.realpath(d) for d in run_dirs}) < len(run_dirs):
        ap.error("the same run is listed twice")
    configs = [load_run_config(d) for d in run_dirs]
    if any(c != configs[0] for c in configs):
        ap.error("the runs have different [depot] or [reward] settings; only the seed may differ")
    depot_config, reward_config = configs[0]
    names = [b.strip() for b in cfg.test_baselines.split(",") if b.strip()]
    unknown = set(names) - set(_baseline_policies())
    if unknown or not names:
        ap.error(f"unknown or missing baselines: {sorted(unknown)}")

    jobs = [(n, None, depot_config, reward_config, cfg.test_episodes) for n in names]
    jobs += [("Agent", d, depot_config, reward_config, cfg.test_episodes) for d in run_dirs]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        results = list(pool.map(_play, jobs))
    baselines, agents = dict(zip(names, results)), results[len(names):]
    for res in results:     # the pairing relies on identical demand
        assert np.array_equal(res["outbound"], results[0]["outbound"]), "policies saw other demand"
    agent = {k: np.mean([a[k] for a in agents], axis=0) for k in agents[0]}

    print(f"SIGNIFICANCE: {cfg.test_episodes} paired episodes, {len(run_dirs)} agent run(s), "
          f"{cfg.n_resamples} resamples, level {cfg.alpha:g}")
    print("Lower is better for every metric. diff = agent - baseline.")
    _print_rows("NFR1a metrics", compare(agent, baselines, NFR1A_METRICS, cfg), cfg.alpha)
    _print_rows("Other costs (corrected separately)",
                compare(agent, baselines, OTHER_METRICS, cfg), cfg.alpha)

    print("\nPer run (training seed)")
    metrics = NFR1A_METRICS + OTHER_METRICS
    print(f"{'run':<24}" + "".join(f"{m[0]:>17}" for m in metrics))
    table = np.array([[episode_values(a, m).mean() for m in metrics] for a in agents])
    for d, row in zip(run_dirs, table):
        print(f"{os.path.basename(os.path.normpath(d)):<24}" + "".join(f"{v:>17.2f}" for v in row))
    if len(run_dirs) > 1:
        print(f"{'mean':<24}" + "".join(f"{v:>17.2f}" for v in table.mean(axis=0)))
        print(f"{'std (n-1)':<24}" + "".join(f"{v:>17.2f}" for v in table.std(axis=0, ddof=1)))
    else:
        print("Only one training seed: this says nothing about how much the seed matters.")


if __name__ == "__main__":
    main()
