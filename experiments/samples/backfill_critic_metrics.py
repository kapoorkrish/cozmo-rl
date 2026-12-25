"""Recompute critic metrics for a finished training run from its episodes.csv, and add them
to that run's TensorBoard logs and progress.csv. Safe to rerun.

python -m experiments.samples.backfill_critic_metrics models/logs/<task>/<timestamp>
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

from train.utils.log_episodes import critic_metrics

SUFFIX = ".backfill"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    run_dir = parser.parse_args().run_dir

    episodes = pd.read_csv(run_dir / "episodes.csv")
    progress_path, original_path = run_dir / "progress.csv", run_dir / "progress.orig.csv"
    if not original_path.exists():
        shutil.copy(progress_path, original_path)
    progress = pd.read_csv(original_path)

    # Metrics for rollout r are logged at SB3 iteration r + 1, at that iteration's timestep
    steps = dict(zip(progress["time/iterations"], progress["time/total_timesteps"]))
    rows = {}
    for rollout, group in episodes.groupby("end_rollout"):
        if rollout + 1 not in steps:
            continue  # Training stopped before this rollout's logs were written
        rows[rollout + 1] = critic_metrics(group["discounted_return"].to_numpy(),
                                           group["predicted_value"].to_numpy(),
                                           group["is_success"].to_numpy(dtype=bool))

    # Replace any earlier backfill so reruns don't duplicate points
    for old in run_dir.glob(f"events.out.tfevents.*{SUFFIX}"):
        old.unlink()
    writer = SummaryWriter(str(run_dir), filename_suffix=SUFFIX)
    for iteration, metrics in rows.items():
        for key, value in metrics.items():
            if key != "critic/episodes_logged":  # Already in the original logs
                writer.add_scalar(key, value, steps[iteration])
    writer.close()

    metrics_table = pd.DataFrame.from_dict(rows, orient="index")
    metrics_table = metrics_table.drop(columns=[c for c in metrics_table if c in progress])
    progress = progress.join(metrics_table, on="time/iterations")
    progress.to_csv(progress_path, index=False)

    print(f"Backfilled {len(rows)} rollouts ({len(episodes)} episodes) in {run_dir}")
    print(f"Original progress.csv kept as {original_path.name}")
    print(metrics_table.describe().loc[["count", "mean", "min", "max"]].T.to_string())


if __name__ == "__main__":
    main()
