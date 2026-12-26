"""Load a trained model bundle (model, VecNormalize stats, config) and pick actions with it.

    policy = Policy.load(runs.resolve_run_dir())   # a training run (CURRENT by default)
    policy = Policy.load(paths.DEPLOY_MODEL_DIR)   # the promoted deployment model
    env = DepotEnv(policy.depot_config, reward_config=policy.reward_config)
    action = policy.act(env)                       # masked, deterministic by default
    top = policy.ranked(env, k=3)                  # [(action, probability)], most likely first
"""
import os
from dataclasses import dataclass

import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from depot import runs
from depot.config import load_run_config
from depot.env import DepotEnv, DepotConfig
from depot.reward import RewardConfig


class IncompatibleModel(ValueError):
    """The model was trained for a different observation or action layout than this code makes."""


@dataclass
class Policy:
    model: MaskablePPO
    vecnorm: VecNormalize
    depot_config: DepotConfig
    reward_config: RewardConfig
    model_dir: str
    model_name: str          # e.g. "best_model" / "depot_ppo_final"

    @classmethod
    def load(cls, model_dir, depot_config=None):
        """Load the default model of a folder (best_model, else final; see runs.resolve_model).

        `depot_config` overrides the saved depot config (e.g. stress scenarios). Only
        change demand / initial-state fields: changing yard dimensions breaks the model.
        Raises FileNotFoundError if the folder has no loadable model or config snapshot, and
        IncompatibleModel if the model expects a different observation / action size than the
        current env produces (the env changed since training: retrain and promote).
        """
        model_dir = str(model_dir)
        saved_depot, reward_config = load_run_config(model_dir)
        depot_config = depot_config or saved_depot
        model_path, vecnorm_path = runs.resolve_model(model_dir)
        if model_path is None:
            raise FileNotFoundError(f"no loadable model (+ normalizer) in {model_dir}")

        # The env only supplies observation/action spaces (to this check and to
        # VecNormalize.load); it is never stepped.
        env = DepotEnv(depot_config)
        # Compare the saved spaces before loading weights: MaskablePPO.load rebuilds the network
        # with the current code and would fail with a raw tensor-shape error.
        saved, _, _ = load_from_zip_file(model_path, load_data=True, device="cpu")
        expected = (saved["observation_space"].shape, saved["action_space"].n)
        actual = (env.observation_space.shape, env.action_space.n)
        if expected != actual:
            raise IncompatibleModel(
                f"{model_path}: trained for observation {expected[0]} / {expected[1]} actions, "
                f"the current env has {actual[0]} / {actual[1]}; retrain and promote a new model")
        try:
            model = MaskablePPO.load(model_path)
        except RuntimeError as e:          # same spaces, but the network code changed
            raise IncompatibleModel(f"{model_path}: network layout changed since training ({e}); "
                                    "retrain and promote a new model") from e
        vecnorm = VecNormalize.load(vecnorm_path, DummyVecEnv([lambda: env]))
        vecnorm.training = False
        return cls(model, vecnorm, depot_config, reward_config, model_dir,
                   os.path.basename(model_path))

    def act(self, env, obs=None, deterministic=True) -> int:
        """Action for the env's current state. `obs` defaults to the env's raw observation."""
        if obs is None:
            obs = env._get_obs()
        # A no-op for the slot policy (trained with norm_obs=False); normalises for policy = mlp.
        nobs = self.vecnorm.normalize_obs(np.asarray(obs, dtype=np.float32))
        action, _ = self.model.predict(nobs, action_masks=env.action_masks(),
                                       deterministic=deterministic)
        return int(np.asarray(action).reshape(-1)[0])

    def ranked(self, env, k=3) -> list[tuple[int, float]]:
        """The k valid actions the policy rates highest, as (action, probability), most likely
        first. The first one is what act(env) picks."""
        nobs = self.vecnorm.normalize_obs(np.asarray(env._get_obs(), dtype=np.float32))
        mask = env.action_masks()
        obs_t, _ = self.model.policy.obs_to_tensor(nobs)
        with th.no_grad():
            dist = self.model.policy.get_distribution(obs_t, action_masks=mask)
            probs = dist.distribution.probs[0].cpu().numpy()
        valid = np.flatnonzero(mask)
        top = valid[np.argsort(-probs[valid], kind="stable")][:k]
        return [(int(a), float(probs[a])) for a in top]
