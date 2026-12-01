"""Logs every training episode's initial observation, critic prediction, and true return."""

import csv
import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from utils import STATE_FIELDS


def critic_metrics(returns: np.ndarray, values: np.ndarray, successes: np.ndarray) -> dict[str, float]:
    """Critic metrics over one rollout's completed episodes, split by success/failure.
    Errors are normalized by the std of returns across the whole rollout, so they are
    comparable between groups and don't grow just because returns grow."""
    returns_std = float(np.std(returns))
    metrics = {"critic/returns_std": returns_std, "critic/episodes_logged": len(returns)}

    for label, mask in (("success", successes), ("failure", ~successes)):
        if not mask.any():
            continue

        # Signed error V - G: positive = critic is over-optimistic
        metrics[f"critic/bias_{label}"] = float(np.mean(values[mask] - returns[mask]))
        if returns_std > 1e-8:
            abs_error = float(np.mean(np.abs(values[mask] - returns[mask])))
            metrics[f"critic/norm_abs_error_{label}"] = abs_error / returns_std

    return metrics


class LogEpisodes(BaseCallback):
    """For each completed training episode, saves:
    - the exact initial observation fed to the policy (normalized state + uint8 vision stack)
    - initial and final raw state (physical units + privileged cube pose)
    - critic V(s_0), predicted during rollout collection with the parameters of that rollout
    - true discounted return sum(gamma^t * r_t), t=0..T-1, with no bootstrap
    - is_success / truncated labels

    Per rollout, episodes that finished during it are written to
    `{log_dir}/episodes/rollout_XXXXX.npz` and appended to `{log_dir}/episodes.csv`.
    Episodes still running at the end of training are discarded.
    """

    def __init__(self, log_dir: str, verbose: int = 0):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.npz_dir = os.path.join(log_dir, "episodes")
        self.csv_path = os.path.join(log_dir, "episodes.csv")

        self.rollout = 0
        self.episode_id = 0
        self.completed: list[dict] = []
        self.raw_keys: list[str] | None = None

    def _on_training_start(self) -> None:
        os.makedirs(self.npz_dir, exist_ok=True)
        self.gamma = float(self.model.gamma)
        n = self.training_env.num_envs

        # Per-env running episode buffers
        self.starting = np.ones(n, dtype=bool)
        self.current: list[dict | None] = [None] * n

    def _on_step(self) -> bool:
        obs = self.locals["obs_tensor"]   # Observation the action/value were computed from
        values = self.locals["values"]    # Critic V(obs), current rollout's parameters
        rewards = self.locals["rewards"]  # Raw env rewards (before timeout bootstrapping)
        dones = self.locals["dones"]
        infos = self.locals["infos"]

        for i in range(len(dones)):
            if self.starting[i]:
                self.current[i] = {
                    "initial_state": obs["state"][i].cpu().numpy().copy(),
                    "initial_vision": obs["vision"][i].cpu().numpy().astype(np.uint8),
                    "predicted_value": float(values[i].item()),
                    "start_timestep": self.num_timesteps - len(dones),
                    "start_rollout": self.rollout,
                    "length": 0,
                    "return": 0.0,
                    "discounted_return": 0.0,
                }
                self.starting[i] = False

            ep = self.current[i]
            ep["discounted_return"] += self.gamma ** ep["length"] * float(rewards[i])
            ep["return"] += float(rewards[i])
            ep["length"] += 1

            if dones[i]:
                self._finish(ep, infos[i], i)
                self.current[i] = None
                self.starting[i] = True

        return True

    def _finish(self, ep: dict, info: dict, env_idx: int) -> None:
        if self.raw_keys is None:
            self.raw_keys = list(info["initial_raw_state"].keys())

        ep.update(
            episode_id=self.episode_id,
            env_idx=env_idx,
            end_timestep=self.num_timesteps,
            end_rollout=self.rollout,
            is_success=bool(info["is_success"]),
            truncated=bool(info.get("TimeLimit.truncated", False)),
            abs_error=abs(ep["discounted_return"] - ep["predicted_value"]),
            initial_raw_state=np.array([info["initial_raw_state"][k] for k in self.raw_keys]),
            final_raw_state=np.array([info["raw_state"][k] for k in self.raw_keys]),
        )
        self.completed.append(ep)
        self.episode_id += 1

    def _on_rollout_end(self) -> None:
        if self.completed:
            self._flush()

            metrics = critic_metrics(
                np.array([ep["discounted_return"] for ep in self.completed]),
                np.array([ep["predicted_value"] for ep in self.completed]),
                np.array([ep["is_success"] for ep in self.completed]),
            )
            for key, value in metrics.items():
                self.logger.record(key, value)
            self.completed = []

        self.rollout += 1

    def _flush(self) -> None:
        eps = self.completed
        scalars = ["episode_id", "env_idx", "start_rollout", "end_rollout", "start_timestep",
                   "end_timestep", "length", "is_success", "truncated", "return",
                   "discounted_return", "predicted_value", "abs_error"]

        np.savez_compressed(
            os.path.join(self.npz_dir, f"rollout_{self.rollout:05d}.npz"),
            **{k: np.array([ep[k] for ep in eps]) for k in scalars},
            initial_state=np.stack([ep["initial_state"] for ep in eps]),
            initial_vision=np.stack([ep["initial_vision"] for ep in eps]),
            initial_raw_state=np.stack([ep["initial_raw_state"] for ep in eps]),
            final_raw_state=np.stack([ep["final_raw_state"] for ep in eps]),
            state_fields=np.array(STATE_FIELDS),
            raw_state_keys=np.array(self.raw_keys),
            gamma=self.gamma,
        )

        header = (scalars + [f"init_{f}" for f in STATE_FIELDS]
                  + [f"init_raw_{k}" for k in self.raw_keys]
                  + [f"final_raw_{k}" for k in self.raw_keys])
        new_file = not os.path.exists(self.csv_path)
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(header)
            for ep in eps:
                writer.writerow([ep[k] for k in scalars] + ep["initial_state"].tolist()
                                + ep["initial_raw_state"].tolist() + ep["final_raw_state"].tolist())
