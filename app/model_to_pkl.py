"""
Exporte la trajectoire reellement produite par une politique entrainee (mjlab)
vers un fichier .pkl au meme format que le pipeline (fps, root_pos, root_rot xyzw, dof_pos).

Utile pour capturer ce que le robot fait VRAIMENT (post-entrainement RL), par opposition
au mouvement de reference d'origine, notamment pour le deploiement reel via play_motion.py.

Usage:
    python model_to_pkl.py \
        --checkpoint ~/logs/rsl_rl/g1_tracking/<timestamp>/model_<N>.pt \
        --motion-file ~/motions_local/mon_geste.npz \
        --output mon_geste_policy_replay.pkl \
        --num-steps 1100
"""

import argparse
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    return np.stack([x, y, z, w], axis=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Mjlab-Tracking-Flat-Unitree-G1")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--motion-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-steps", type=int, default=1100)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)

    motion_cmd = env_cfg.commands["motion"]
    motion_cmd.motion_file = args.motion_file
    env_cfg.scene.num_envs = 1

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    wrapped_env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped_env, asdict(agent_cfg), device=device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    obs, _ = wrapped_env.reset()

    robot_data = env.unwrapped.scene["robot"].data
    joint_names = list(env.unwrapped.scene["robot"].joint_names)
    print(f"Articulations ({len(joint_names)}): {joint_names}")

    root_pos_list = []
    root_rot_list = []
    dof_pos_list = []

    for step in range(args.num_steps):
        with torch.no_grad():
            action = policy(obs)
        step_result = wrapped_env.step(action)
        obs = step_result[0]

        root_pos_list.append(robot_data.root_link_pos_w[0].cpu().numpy().copy())
        root_rot_list.append(robot_data.root_link_quat_w[0].cpu().numpy().copy())  # wxyz
        dof_pos_list.append(robot_data.joint_pos[0].cpu().numpy().copy())

        if step % 100 == 0:
            print(f"Step {step}/{args.num_steps}", end="\r", flush=True)

    root_pos = np.stack(root_pos_list)
    root_rot_wxyz = np.stack(root_rot_list)
    root_rot_xyzw = quat_wxyz_to_xyzw(root_rot_wxyz)
    dof_pos = np.stack(dof_pos_list)

    motion_data = {
        "fps": args.fps,
        "root_pos": root_pos.astype(np.float32),
        "root_rot": root_rot_xyzw.astype(np.float32),
        "dof_pos": dof_pos.astype(np.float32),
        "dof_names": joint_names,
    }

    with open(args.output, "wb") as f:
        pickle.dump(motion_data, f)

    print(f"\nExport termine : {args.output}")
    print(f"  root_pos: {root_pos.shape}, root_rot: {root_rot_xyzw.shape}, dof_pos: {dof_pos.shape}")


if __name__ == "__main__":
    main()
