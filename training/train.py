"""Config-driven training harness for the depot agent.

Config comes from configs/config.ini; any field can be overridden on the CLI.

    python training/train.py                          # config.ini as-is
    python training/train.py --w_reshuffle 4          # CLI override
    python training/train.py --smoke                  # tiny budget, just verify wiring
    python training/train.py --resume [run_id]        # continue a run from its checkpoint

Precedence: dataclass defaults < config.ini < CLI override.
The resolved config is snapshotted to models/<run_id>/config_used.ini so evaluation and
deployment always use the exact yard and reward a model was trained with ([eval] settings
come from the current config.ini).
"""
import os
import argparse
from dataclasses import fields

import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from depot import config as configloader, paths, runs
from depot.config import TrainConfig, resolve_config
from depot.env import DepotEnv, DepotConfig
from depot.policy import SlotPolicy
from depot.reward import RewardConfig


class _FixedEpisodesEval(MaskableEvalCallback):
    """Evaluates every checkpoint on the same episodes: reseeds the eval env before each run.

    The env draws the same randomness per episode whatever the policy does, so each evaluation
    replays identical yards and demand, making scores (and the best_model choice) comparable.
    """
    def __init__(self, *args, eval_seed, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_seed = eval_seed

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_env.seed(self.eval_seed)
        return super()._on_step()


class _SaveVecNormalize(BaseCallback):
    """Persist the training VecNormalize stats to `save_path` whenever invoked.

    Used as MaskableEvalCallback's callback_on_new_best so best_model.zip always has a
    matching normalizer — otherwise the stats are only written at the very end of training,
    leaving an aborted run (or best_model) impossible to evaluate.
    """
    def __init__(self, vec_env, save_path):
        super().__init__()
        self.vec_env = vec_env
        self.save_path = save_path

    def _on_step(self) -> bool:
        self.vec_env.save(self.save_path)
        return True


# Direct MaskablePPO constructor kwargs (network settings go via policy_kwargs, see policy_setup).
PPO_KEYS = ["learning_rate", "n_steps", "batch_size", "n_epochs",
            "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef"]


def mask_fn(env):
    """Required by ActionMasker — returns the boolean mask."""
    return env.action_masks()


def make_env(depot_config, reward_config):
    """Factory that wraps the env with masking + monitor."""
    def _init():
        env = DepotEnv(depot_config, reward_config=reward_config)
        env = ActionMasker(env, mask_fn)
        env = Monitor(env)
        return env
    return _init


def make_vec_env(depot_config, reward_config, n_envs, norm_obs=True):
    """Vectorised, reward-normalised (and optionally observation-normalised) env stack."""
    venv = DummyVecEnv([make_env(depot_config, reward_config) for _ in range(n_envs)])
    return VecNormalize(venv, norm_obs=norm_obs, norm_reward=True, clip_obs=10.0)


def policy_setup(depot, reward, train_cfg):
    """(policy class, policy_kwargs, normalise observations?) for the configured network."""
    if train_cfg.policy == "slot":
        env = DepotEnv(depot)
        max_dist = env.crane_dist((0, 0, 0), (depot.n_blocks - 1, depot.n_bays - 1, depot.n_rows - 1))
        kwargs = dict(yard=(depot.n_blocks, depot.n_bays, depot.n_rows, depot.n_tiers),
                      max_dist=max(1, max_dist), slot_hidden=train_cfg.slot_hidden,
                      slot_context=train_cfg.slot_context,
                      slot_value_hidden=train_cfg.slot_value_hidden,
                      slot_age_scale=train_cfg.slot_age_scale,
                      slot_position=train_cfg.slot_position,
                      mixed=env.mixed,
                      max_age=reward.max_age if reward.w_overdue > 0 else None)
        return SlotPolicy, kwargs, False
    if train_cfg.policy == "mlp":
        layers = [int(x) for x in str(train_cfg.net_arch).split(",") if x.strip()]
        return MaskableActorCriticPolicy, dict(net_arch=dict(pi=layers, vf=layers)), True
    raise ValueError(f"unknown policy '{train_cfg.policy}' (slot | mlp)")


def _resume_run_dir(resume):
    """Locate the run dir to resume: latest run by default, or an explicit id / path."""
    run_dir = runs.latest_run_dir() if resume == "__latest__" else (
        resume if os.path.isdir(resume) else runs.run_dir(resume))
    if not run_dir or not os.path.isdir(run_dir):
        raise FileNotFoundError(f"--resume: no run directory found for '{resume}' in models/")
    return run_dir


def train(depot, reward, train_cfg, total_timesteps=None, resume=None, set_current=True,
          run_id=None):
    """Train (or resume) a run; returns its run_id. `run_id` names a new run (default: a fresh
    timestamped id)."""
    target_total = total_timesteps if total_timesteps is not None else train_cfg.total_timesteps

    # Each run gets its own folder; CURRENT points at the default run for evaluate/promote.
    if resume:
        run_dir = _resume_run_dir(resume)
        run_id = os.path.basename(run_dir.rstrip("/"))
    else:
        run_id = run_id or runs.new_run_id()
        run_dir = runs.run_dir(run_id)
    os.makedirs(run_dir, exist_ok=True)
    tb_log = os.path.join(paths.LOGS_DIR, run_id)   # logs share the run_id, so logs <-> models match

    train_cfg = configloader.resolve_age_scale(depot, train_cfg)   # 0 -> derived, pre-snapshot
    if not resume:
        # Snapshot the exact config used, so evaluation can reproduce it.
        configloader.dump_configs(os.path.join(run_dir, "config_used.ini"),
                                  {"depot": depot, "reward": reward, "train": train_cfg})

    if train_cfg.torch_threads > 0:
        torch.set_num_threads(train_cfg.torch_threads)

    policy_class, policy_kwargs, norm_obs = policy_setup(depot, reward, train_cfg)
    vec_env = make_vec_env(depot, reward, train_cfg.n_envs, norm_obs=norm_obs)
    vec_env.seed(train_cfg.seed)
    ppo_kwargs = {k: getattr(train_cfg, k) for k in PPO_KEYS}

    if resume:
        ckpt, ckpt_vn, done = runs.latest_checkpoint(run_dir)
        if ckpt is None:
            raise FileNotFoundError(f"--resume: no checkpoint in {run_dir}")
        if ckpt_vn:                                   # restore obs/reward normalisation
            vec_env = VecNormalize.load(ckpt_vn, vec_env.venv)
        model = MaskablePPO.load(ckpt, env=vec_env, device=train_cfg.device,
                                 tensorboard_log=tb_log)
        steps = max(0, target_total - done)
        print(f"[resume] run '{run_id}' from {os.path.basename(ckpt)} "
              f"({done} done) -> {steps} more to reach {target_total}")
        if steps == 0:
            print("[resume] already at target; nothing to do.")
            return run_id
    else:
        steps = target_total
        model = MaskablePPO(
            policy_class, vec_env, policy_kwargs=policy_kwargs,
            target_kl=(train_cfg.target_kl or None),   # 0 -> None (disabled)
            verbose=1, device=train_cfg.device, tensorboard_log=tb_log, seed=train_cfg.seed,
            **ppo_kwargs,
        )

    # Checkpoints + their VecNormalize stats, so any checkpoint (and an aborted run) is
    # evaluable/resumable on its own.
    checkpoint_cb = CheckpointCallback(
        save_freq=max(train_cfg.checkpoint_freq // train_cfg.n_envs, 1),
        save_path=run_dir,
        name_prefix="depot_ppo",
        save_vecnormalize=True,
    )

    # Periodically evaluate on a held-out env and keep the best checkpoint (best_model.zip).
    # The final model is not necessarily the best, since reward is non-monotonic. The eval
    # env is VecNormalize-wrapped so MaskableEvalCallback syncs the obs-normalisation stats
    # from the training env before each eval (policy = mlp only; the slot policy uses raw
    # observations); norm_reward is off there so the reported eval reward is raw.
    # callback_on_new_best snapshots the matching normalizer alongside best_model so it is
    # always evaluable. eval_envs parallel envs only speed the evaluation up.
    eval_env = make_vec_env(depot, reward, train_cfg.eval_envs, norm_obs=norm_obs)
    eval_env.training = False
    eval_env.norm_reward = False
    save_best_vn = _SaveVecNormalize(vec_env, os.path.join(run_dir, "best_vec_normalize.pkl"))
    eval_cb = _FixedEpisodesEval(
        eval_env,
        eval_seed=train_cfg.seed + 10_000,       # different episodes from training and benchmark
        best_model_save_path=run_dir,
        log_path=run_dir,
        eval_freq=max(train_cfg.eval_freq // train_cfg.n_envs, 1),
        n_eval_episodes=train_cfg.eval_episodes,
        deterministic=True,
        callback_on_new_best=save_best_vn,
    )

    model.learn(total_timesteps=steps, callback=[checkpoint_cb, eval_cb],
                reset_num_timesteps=not resume, progress_bar=True)

    model.save(os.path.join(run_dir, "depot_ppo_final"))
    vec_env.save(os.path.join(run_dir, "vec_normalize.pkl"))
    if set_current:
        runs.write_current(run_id)        # this run becomes the default for evaluate/promote
    print(f"Training complete for run '{run_id}' ({steps} steps) ✓")
    return run_id


# Settings a resumed run may change: they do not change what is learned.
RESUME_OVERRIDES = ("total_timesteps", "device", "torch_threads")


def resume_config(run_dir, args):
    """(depot, reward, train_cfg) for resuming run_dir: the run's own config_used.ini, never the
    current config.ini, plus only the RESUME_OVERRIDES given on the CLI. Raises ValueError for
    any other override, which would change the run half-way."""
    depot, reward = configloader.load_run_config(run_dir)
    train_cfg = configloader.load_run_train_config(run_dir)
    given = {f.name for dc in (DepotConfig, RewardConfig, TrainConfig) for f in fields(dc)
             if getattr(args, f.name, None) is not None}
    refused = sorted(given - set(RESUME_OVERRIDES))
    if refused:
        raise ValueError(f"--resume continues with the run's own config_used.ini; only "
                         f"{', '.join('--' + k for k in RESUME_OVERRIDES)} may change "
                         f"(refused: {', '.join('--' + k for k in refused)})")
    return depot, reward, configloader.apply_cli(train_cfg, args)


def main():
    ap = argparse.ArgumentParser(description="Train the depot agent.")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny step budget just to verify the harness runs end-to-end; "
                         "the run is deleted afterwards (also on failure)")
    ap.add_argument("--resume", nargs="?", const="__latest__", default=None,
                    help="resume training from a run's latest checkpoint: latest run by "
                         "default, or pass a run id / path (e.g. --resume run_20261118-190755). "
                         "Uses the run's own config_used.ini; only --total_timesteps, --device "
                         "and --torch_threads may be changed"),
    # Auto-generated --field overrides for every config field.
    configloader.add_cli_args(ap, DepotConfig)
    configloader.add_cli_args(ap, RewardConfig)
    configloader.add_cli_args(ap, TrainConfig)
    args = ap.parse_args()

    if args.resume and args.smoke:
        ap.error("--smoke cannot be combined with --resume (the smoke run is deleted afterwards)")
    if args.resume:
        run_dir = _resume_run_dir(args.resume)
        try:
            depot, reward, train_cfg = resume_config(run_dir, args)
        except ValueError as e:
            ap.error(str(e))
        train(depot, reward, train_cfg, resume=run_dir)
        return

    depot, reward, train_cfg = resolve_config(args)
    if not args.smoke:
        train(depot, reward, train_cfg)
        return

    steps = train_cfg.n_steps * train_cfg.n_envs * 2
    run_id = runs.new_run_id()
    print(f"[smoke] running for {steps} steps to verify wiring")
    try:
        train(depot, reward, train_cfg, total_timesteps=steps, set_current=False, run_id=run_id)
    finally:
        runs.discard_run(run_id)
        print(f"[smoke] run '{run_id}' discarded")


if __name__ == "__main__":
    main()
