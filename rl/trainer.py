"""Boucle d'entraînement RL : collecte -> mise à jour de PPO -> sauvegarde -> journal.

`train` ne dépend pas de Windows : il reçoit un environnement quelconque offrant
reset() / step() (le vrai jeu via DrivingEnv, ou le simulateur).
"""

import csv
import os
import time
from collections import Counter
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # Sauvegarde les courbes sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import RUNS_DIR
from .env import RespawnError
from .policy import ActorCritic, save_policy
from .ppo import PPO, RolloutBuffer

LOG_FIELDS = [
    "update", "total_steps", "reward_per_step", "mean_speed", "episodes", "mean_episode_length",
    "off_road", "barrier", "stuck", "timeout", "lag", "policy_loss", "value_loss", "kl",
    "clip_fraction", "explained_variance", "std_steer", "std_throttle", "std_brake", "actor_trained",
]


class NoControl:
    """Pas de clavier (simulateur, tests) : jamais de pause."""

    def poll(self):
        return None

    def wait_resume(self):
        return "resume"


def _to_tensor(obs, device):
    return torch.from_numpy(obs).unsqueeze(0).to(device)


def collect(env, policy, buffer, obs, config, control, log):
    """Remplit le tampon. Retourne (obs suivante, statistiques, interruption).

    interruption : None, "pause" ou "stop". Après une pause, la collecte en cours est abandonnée."""
    device = next(policy.parameters()).device
    stats = {"rewards": 0.0, "speed": 0.0, "episodes": 0, "length": 0, "reasons": Counter()}
    episode_length = 0

    while not buffer.is_full():
        command = control.poll()
        if command in ("pause", "stop"):
            env.pad.neutral()
            return obs, stats, command

        raw, log_prob, value = policy.act(_to_tensor(obs, device))
        env_action = ActorCritic.to_env_action(raw)[0].cpu().numpy()
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        episode_length += 1

        if truncated:
            # Coupure par la limite de durée (pas une vraie fin) : on ajoute la valeur estimée de la suite
            reward += config.gamma * policy.value(_to_tensor(next_obs, device)).item()

        buffer.add(obs, raw[0].cpu().numpy(), log_prob.item(), value.item(), reward, terminated or truncated)
        stats["rewards"] += reward
        stats["speed"] += info["speed"]

        obs = next_obs
        if terminated or truncated:
            stats["episodes"] += 1
            stats["length"] += episode_length
            stats["reasons"][info["reason"] if terminated else "timeout"] += 1
            episode_length = 0
            try:
                obs = env.reset()
            except RespawnError as error:
                log(f"\n{error}\nRemettez la voiture sur la route à la main, puis appuyez sur Entrée.")
                if control.wait_resume() == "stop":
                    return obs, stats, "stop"
                obs = env.reset()
    return obs, stats, None


def save_progress_plot(rows, path):
    if not rows:
        return
    updates = [row["update"] for row in rows]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(updates, [row["reward_per_step"] for row in rows])
    axes[0].set_title("Récompense moyenne par image")
    axes[1].plot(updates, [row["mean_speed"] for row in rows])
    axes[1].set_title("Vitesse moyenne (1 = vitesse max calibrée)")
    axes[2].plot(updates, [row["mean_episode_length"] for row in rows])
    axes[2].set_title("Durée moyenne d'un épisode (images)")
    for axis in axes:
        axis.set_xlabel("Mise à jour")
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def train(env, policy, config, run_dir=None, best_model_path="model_rl.pth", n_updates=100,
          control=None, log=print, start_update=0, optimizer_state=None, best_reward=-float("inf")):
    """Entraîne `policy` par PPO. Retourne la liste des lignes du journal."""
    control = control or NoControl()
    device = next(policy.parameters()).device
    run_dir = run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "log.csv")

    ppo = PPO(policy, config)
    if optimizer_state:
        ppo.actor_optimizer.load_state_dict(optimizer_state["actor"])
        ppo.critic_optimizer.load_state_dict(optimizer_state["critic"])

    log(f"Dossier de la session : {run_dir}")
    log("Entrée : pause / reprise. Échap ou Ctrl+C : arrêt propre.")
    obs = env.reset()
    obs_shape = obs.shape
    rows, total_steps = [], 0
    update = start_update

    try:
        while update < n_updates:
            buffer = RolloutBuffer(config.rollout_steps, obs_shape, policy.ACTION_DIM)
            lag_before = env.lag_count
            started = time.perf_counter()
            obs, stats, interruption = collect(env, policy, buffer, obs, config, control, log)

            if interruption == "stop":
                break
            if interruption == "pause":
                log("Pause (collecte en cours abandonnée). Entrée pour reprendre, Échap pour arrêter.")
                if control.wait_resume() == "stop":
                    break
                obs = env.reset()
                continue

            update += 1
            total_steps += buffer.size
            with torch.no_grad():
                last_value = policy.value(_to_tensor(obs, device)).item()
            buffer.compute_advantages(last_value, config.gamma, config.gae_lambda)

            env.pad.neutral()  # La voiture ne reçoit plus d'ordres pendant l'apprentissage
            actor_enabled = update > config.critic_warmup_updates
            ppo_stats = ppo.update(buffer, actor_enabled)

            std = torch.clamp(policy.log_std, min=policy.min_log_std).exp().detach().cpu().numpy()
            reasons, episodes = stats["reasons"], stats["episodes"]
            row = {
                "update": update,
                "total_steps": total_steps,
                "reward_per_step": stats["rewards"] / buffer.size,
                "mean_speed": stats["speed"] / buffer.size,
                "episodes": episodes,
                "mean_episode_length": stats["length"] / episodes if episodes else float("nan"),
                "off_road": reasons["off_road"], "barrier": reasons["barrier"],
                "stuck": reasons["stuck"], "timeout": reasons["timeout"],
                "lag": env.lag_count - lag_before,
                "policy_loss": ppo_stats["policy_loss"], "value_loss": ppo_stats["value_loss"],
                "kl": ppo_stats["kl"], "clip_fraction": ppo_stats["clip_fraction"],
                "explained_variance": ppo_stats["explained_variance"],
                "std_steer": std[0], "std_throttle": std[1], "std_brake": std[2],
                "actor_trained": int(actor_enabled),
            }
            rows.append(row)

            new_file = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=LOG_FIELDS)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            save_progress_plot(rows, os.path.join(run_dir, "progress.png"))

            # Meilleur modèle : plus forte récompense moyenne par image (on attend la fin de l'échauffement)
            saved = ""
            if actor_enabled and row["reward_per_step"] > best_reward:
                best_reward = row["reward_per_step"]
                save_policy(policy, best_model_path)
                saved = " | meilleur modèle sauvegardé"

            torch.save(
                {"policy": policy.state_dict(), "update": update, "n_stack": policy.n_stack,
                 "stack_stride": policy.stack_stride, "best_reward": best_reward,
                 "optimizer": {"actor": ppo.actor_optimizer.state_dict(), "critic": ppo.critic_optimizer.state_dict()}},
                os.path.join(run_dir, "latest.pt"),
            )

            log(
                f"Maj {update:3d}/{n_updates} | {time.perf_counter() - started:5.1f}s | "
                f"récomp/image {row['reward_per_step']:6.3f} | vitesse {row['mean_speed']:.2f} | "
                f"épisodes {episodes:2d} (route {reasons['off_road']}, barrière {reasons['barrier']}, "
                f"arrêt {reasons['stuck']}) | KL {row['kl']:.4f} | VarExp {row['explained_variance']:.2f}"
                f"{'' if actor_enabled else ' | échauffement du critique'}{saved}"
            )
            obs = env.reset()  # Repart d'une voiture bien placée après la pause d'apprentissage
    except KeyboardInterrupt:
        log("\nArrêt demandé (Ctrl+C).")
    finally:
        env.close()
        log(f"Terminé : {update} mises à jour, {total_steps} images. Journal : {csv_path}")
    return rows
