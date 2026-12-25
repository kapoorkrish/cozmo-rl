"""Build an HTML viewer of every logged training episode's initial state and critic value.

python -m experiments.samples.view_initial_states [--log-dir models/logs/<task>]

Reads every run's episodes/*.npz under the task's log folder and writes
<log-dir>/viewer/index.html (open it in a browser). Rerun to pick up new episodes.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from config import TASK
from utils import LOG_DIR, STATE_FIELDS

# Horizontal half field of view of cozmo_cam: fovy = 45 deg, aspect 320 / 240
HALF_FOV_DEG = math.degrees(math.atan(math.tan(math.radians(45 / 2)) * 320 / 240))

TEMPLATE = Path(__file__).with_name("view_initial_states.html")


def load_run(run_dir: Path, frames_dir: Path) -> tuple[list[dict], list[str]]:
    episodes, raw_keys = [], []
    for path in sorted((run_dir / "episodes").glob("rollout_*.npz")):
        with np.load(path) as d:
            raw_keys = d["raw_state_keys"].tolist()
            index = {k: i for i, k in enumerate(raw_keys)}
            for i in range(len(d["episode_id"])):
                ep_id = int(d["episode_id"][i])
                key = f"{run_dir.name}_{ep_id:05d}"

                image = frames_dir / f"{key}.png"
                if not image.exists():  # Frames never change once logged
                    Image.fromarray(np.concatenate(list(d["initial_vision"][i]), axis=1)).save(image)

                raw0, raw1 = d["initial_raw_state"][i], d["final_raw_state"][i]

                # Cube position relative to the robot's starting heading (privileged sim info)
                dx = raw0[index["cube_x"]] - raw0[index["pose_x"]]
                dy = raw0[index["cube_y"]] - raw0[index["pose_y"]]
                h = raw0[index["pose_angle"]]
                forward = dx * math.cos(h) + dy * math.sin(h)
                lateral = -dx * math.sin(h) + dy * math.cos(h)
                bearing = math.degrees(math.atan2(lateral, forward))
                final_dist = math.hypot(raw1[index["cube_x"]] - raw1[index["pose_x"]],
                                        raw1[index["cube_y"]] - raw1[index["pose_y"]])

                episodes.append({
                    "key": key, "run": run_dir.name, "ep": ep_id, "env": int(d["env_idx"][i]),
                    "t0": int(d["start_timestep"][i]), "t1": int(d["end_timestep"][i]),
                    "len": int(d["length"][i]), "ok": bool(d["is_success"][i]),
                    "trunc": bool(d["truncated"][i]),
                    "V": round(float(d["predicted_value"][i]), 4),
                    "G": round(float(d["discounted_return"][i]), 4),
                    "R": round(float(d["return"][i]), 4),
                    "dist": round(math.hypot(dx, dy), 1), "bearing": round(bearing, 1),
                    "fwd": round(forward, 1), "lat": round(lateral, 1),
                    "inView": abs(bearing) < HALF_FOV_DEG, "finalDist": round(final_dist, 1),
                    "state": [round(float(x), 4) for x in d["initial_state"][i]],
                    "raw0": [round(float(x), 4) for x in raw0],
                    "raw1": [round(float(x), 4) for x in raw1],
                    "img": f"frames/{image.name}",
                })
    return episodes, raw_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-dir", type=Path, default=Path(LOG_DIR) / str(TASK))
    log_dir = parser.parse_args().log_dir

    out = log_dir / "viewer"
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    episodes, raw_keys = [], []
    runs = sorted(p for p in log_dir.iterdir() if (p / "episodes").is_dir())
    for run in runs:
        run_episodes, keys = load_run(run, frames_dir)
        episodes += run_episodes
        raw_keys = keys or raw_keys
    if not episodes:
        raise SystemExit(f"No logged episodes found under {log_dir}")

    data = {
        "task": log_dir.name, "runs": [r.name for r in runs], "halfFov": round(HALF_FOV_DEG, 1),
        "stateFields": STATE_FIELDS, "rawKeys": raw_keys, "episodes": episodes,
    }
    page = TEMPLATE.read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    (out / "index.html").write_text(page, encoding="utf-8")

    successes = sum(ep["ok"] for ep in episodes)
    print(f"{len(episodes)} episodes from {len(runs)} runs "
          f"({successes} successes, {len(episodes) - successes} failures)")
    print(f"Open {(out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
