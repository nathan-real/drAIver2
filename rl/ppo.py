"""PPO (Proximal Policy Optimization), écrit à la main pour rester lisible.

Principe, en deux phases qui se répètent :
  1. COLLECTE : l'agent conduit `rollout_steps` images avec sa politique actuelle (avec un
     peu de hasard pour explorer) et on mémorise ce qu'il a vu, fait et gagné.
  2. MISE À JOUR : on améliore la politique pour que les actions qui ont mieux réussi que
     prévu deviennent plus probables, sans trop s'éloigner de l'ancienne politique (le
     "clip" de PPO) : c'est ce qui rend l'apprentissage stable.

"Mieux que prévu" = l'avantage, estimé par GAE à partir des valeurs du critique.

Ce module ne connaît ni le jeu ni les images : il fonctionne avec toute politique qui offre
`evaluate`, `actor_parameters` et `critic_parameters` (voir policy.ActorCritic).
"""

import numpy as np
import torch
import torch.nn.functional as F

from .config import PPOConfig


class RolloutBuffer:
    """Mémoire d'une collecte. Les observations restent en uint8 pour économiser la RAM."""

    def __init__(self, steps, obs_shape, action_dim):
        self.obs = np.zeros((steps, *obs_shape), np.uint8)
        self.actions = np.zeros((steps, action_dim), np.float32)  # Actions brutes (non bornées)
        self.log_probs = np.zeros(steps, np.float32)
        self.values = np.zeros(steps, np.float32)
        self.rewards = np.zeros(steps, np.float32)
        self.dones = np.zeros(steps, np.float32)  # 1 si l'épisode se termine à cette image
        self.size = 0
        self.capacity = steps

    def add(self, obs, action, log_prob, value, reward, done):
        i = self.size
        self.obs[i], self.actions[i], self.log_probs[i] = obs, action, log_prob
        self.values[i], self.rewards[i], self.dones[i] = value, reward, float(done)
        self.size += 1

    def is_full(self):
        return self.size >= self.capacity

    def compute_advantages(self, last_value, gamma, lam):
        """GAE : avantage de chaque action, mélange de récompenses réelles et de valeurs prédites.

        `last_value` : valeur de la situation qui suit la dernière image (pour prolonger la
        collecte au-delà de sa fin). Aucune propagation à travers une fin d'épisode."""
        n = self.size
        advantages = np.zeros(n, np.float32)
        running = 0.0
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * not_done - self.values[t]
            running = delta + gamma * lam * not_done * running
            advantages[t] = running
        self.advantages = advantages
        self.returns = advantages + self.values[:n]


def explained_variance(predicted, target):
    # 1 = le critique prédit parfaitement, 0 = aussi bon qu'une constante, < 0 = pire
    variance = np.var(target)
    return float("nan") if variance < 1e-8 else float(1.0 - np.var(target - predicted) / variance)


class PPO:
    def __init__(self, policy, config=None):
        self.policy = policy
        self.config = config or PPOConfig()
        self.actor_optimizer = torch.optim.Adam(policy.actor_parameters(), lr=self.config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(policy.critic_parameters(), lr=self.config.critic_lr)

    def update(self, buffer, actor_enabled=True):
        """Une mise à jour sur le contenu du tampon (GAE déjà calculé).

        actor_enabled=False : seul le critique apprend (échauffement : l'acteur reste intact
        tant que le critique n'est pas capable de juger correctement les situations)."""
        cfg = self.config
        device = next(self.policy.parameters()).device
        n = buffer.size

        obs = torch.from_numpy(buffer.obs[:n]).to(device)
        actions = torch.from_numpy(buffer.actions[:n]).to(device)
        old_log_probs = torch.from_numpy(buffer.log_probs[:n]).to(device)
        returns = torch.from_numpy(buffer.returns).to(device)
        advantages = torch.from_numpy(buffer.advantages).to(device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "kl": 0.0, "clip_fraction": 0.0, "batches": 0}
        stop = False

        for _ in range(cfg.epochs):
            order = torch.randperm(n, device=device)
            for start in range(0, n, cfg.minibatch_size):
                batch = order[start : start + cfg.minibatch_size]
                log_probs, entropy, values = self.policy.evaluate(obs[batch], actions[batch])

                log_ratio = log_probs - old_log_probs[batch]
                ratio = log_ratio.exp()
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                policy_loss = -torch.min(ratio * advantages[batch], clipped * advantages[batch]).mean()
                value_loss = F.smooth_l1_loss(values, returns[batch])

                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean().item()  # Écart entre ancienne et nouvelle politique
                    clip_fraction = ((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item()

                self.critic_optimizer.zero_grad()
                self.actor_optimizer.zero_grad()
                loss = 0.5 * value_loss
                if actor_enabled:
                    loss = loss + policy_loss - cfg.entropy_coef * entropy.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.critic_parameters(), cfg.max_grad_norm)
                self.critic_optimizer.step()
                if actor_enabled:
                    torch.nn.utils.clip_grad_norm_(self.policy.actor_parameters(), cfg.max_grad_norm)
                    self.actor_optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["kl"] += kl
                stats["clip_fraction"] += clip_fraction
                stats["batches"] += 1

                # Arrêt anticipé : la politique a déjà assez bougé
                if actor_enabled and kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
            if stop:
                break

        batches = max(stats.pop("batches"), 1)
        stats = {key: value / batches for key, value in stats.items()}
        with torch.no_grad():
            predicted = np.concatenate(
                [self.policy.value(obs[i : i + 512]).cpu().numpy() for i in range(0, n, 512)]
            )
        stats["explained_variance"] = explained_variance(predicted, buffer.returns)
        stats["early_stop"] = float(stop)
        return stats
