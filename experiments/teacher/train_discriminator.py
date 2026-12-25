"""Train the teacher on simulated episodes with a fixed PPO model.

python -m experiments.teacher.train_discriminator
"""

import hashlib
import math
from datetime import datetime
from pathlib import Path

import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter

from config import TASK
from experiments.teacher.config import TEACHER_EPISODES, TEACHER_VAL_EPISODES, TEACHER_EPOCHS, TEACHER_LR
from experiments.teacher.discriminator import Discriminator, discriminator_loss
from sim.simulation import CozmoSim
from train.utils.environment import CozmoEnv
from utils import LOG_DIR, PPO_DIR


def initial_inputs(env, obs):
    sim = env.sim
    raw = env.initial_raw_state
    cube = [raw[key] / 1000 for key in ("cube_x", "cube_y", "cube_z")]  # meters
    robot = torch.cat([
        torch.tensor(obs["state"], dtype=torch.float32),
        torch.from_numpy(obs["vision"]).flatten() / 255,
        torch.tensor([*cube, sim.step_count], dtype=torch.float32),
    ])

    x, y, angle = sim.origin
    model = sim.model
    wheels = sim.randomizer.wheel_geoms
    world = torch.tensor([
        x, y, math.sin(angle), math.cos(angle),
        math.hypot(cube[0], cube[1]),
        model.geom("floor").friction[0],
        model.light_active.mean(),
        *model.geom_size[wheels, 0],
    ], dtype=torch.float32)
    return robot.unsqueeze(0), world.unsqueeze(0)  # batch of one


def rollout(env, model, obs):
    """Follow the frozen actor from the current state until the episode ends."""
    discounted_return = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action)
        discounted_return += model.gamma ** (env.sim.step_count - 1) * reward
        if terminated or truncated:
            return discounted_return


@torch.no_grad()
def collect_dataset(model_path):
    """One example per episode, in seed order. Only the label uses future rewards."""
    model = PPO.load(model_path, device="cpu")
    model.policy.eval()
    env = CozmoEnv(CozmoSim(), TASK)
    samples = []
    try:
        for seed in range(TEACHER_EPISODES):
            obs, _ = env.reset(seed=seed)
            robot, world = initial_inputs(env, obs)
            tensor_obs, _ = model.policy.obs_to_tensor(obs)
            value = model.policy.predict_values(tensor_obs).flatten()

            discounted_return = rollout(env, model, obs)
            target = (value - discounted_return).abs()
            samples.append((robot, world, value, target))
            print(f"Collected episode {seed + 1}/{TEACHER_EPISODES}")
    finally:
        env.sim.renderer.close()

    robots, worlds, values, targets = zip(*samples)
    return (
        torch.cat(robots),
        torch.cat(worlds),
        torch.cat(values),
        torch.cat(targets),
    )


def load_dataset(root):
    model_path = Path(PPO_DIR) / f"{TASK}.zip"
    # Changed PPO weights require new rollouts and labels.
    key = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
    path = root / f"dataset_{key}_{TEACHER_EPISODES}.pt"
    if path.exists():
        print(f"Reusing {path}")
        return torch.load(path, weights_only=True)

    dataset = collect_dataset(model_path)
    torch.save(dataset, path)
    print(f"Saved {path}")
    return dataset


def train():
    if not 0 < TEACHER_VAL_EPISODES < TEACHER_EPISODES or TEACHER_EPOCHS < 1:
        raise ValueError("Need at least one training episode, validation episode and epoch")

    root = Path(LOG_DIR) / str(TASK) / "teacher"
    root.mkdir(parents=True, exist_ok=True)
    robot, world, value, target = load_dataset(root)
    # Temporary experiment: hide the critic value without changing the model or labels.
    value = torch.zeros_like(value)
    # Skip vision and keep the 11 sensors, cube coordinates and timestep.
    robot = torch.cat([robot[:, :11], robot[:, -4:]], dim=1)

    # The last seeds are reserved for validation and never enter a gradient update.
    split = TEACHER_EPISODES - TEACHER_VAL_EPISODES
    baseline = (target[:split].mean() - target[split:]).square().mean()
    torch.manual_seed(0)
    dims = (robot.size(1), world.size(1))
    teacher = Discriminator(*dims)
    optimizer = torch.optim.Adam(teacher.parameters(), lr=TEACHER_LR)

    run_dir = root / datetime.now().strftime("%Y%m%d_%H%M%S")
    best_loss = float("inf")
    with SummaryWriter(log_dir=str(run_dir)) as writer:
        for epoch in range(1, TEACHER_EPOCHS + 1):
            teacher.train()
            prediction = teacher(robot[:split], world[:split], value[:split])
            loss = discriminator_loss(prediction, target[:split])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Compare both sets with the same updated weights.
            teacher.eval()
            with torch.no_grad():
                scores = teacher(robot, world, value)
                train_loss = discriminator_loss(scores[:split], target[:split]).item()
                val_loss = discriminator_loss(scores[split:], target[split:]).item()

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            writer.add_scalar("loss/mean_baseline", baseline.item(), epoch)
            writer.add_scalar("teacher/predicted_error", scores[split:].mean().item(), epoch)
            writer.add_scalar("teacher/observed_error", target[split:].mean().item(), epoch)
            writer.flush()
            print(f"Epoch {epoch}/{TEACHER_EPOCHS} | train: {train_loss:.3f} | validation: {val_loss:.3f}")

            if val_loss < best_loss:
                best_loss = val_loss
                torch.save({"dims": dims, "state_dict": teacher.state_dict(), "epoch": epoch},
                           run_dir / "teacher.pt")

    print(f"Best validation MSE: {best_loss:.3f} | mean baseline: {baseline.item():.3f}")
    print(f"Saved best teacher and TensorBoard logs in {run_dir}")


if __name__ == "__main__":
    train()
