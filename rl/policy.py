"""Réseau acteur-critique pour le RL, démarré à partir du modèle supervisé.

L'ACTEUR (la politique) reprend l'architecture de SteeringNet (model.py), avec trois
différences :
  1. la première convolution reçoit N images empilées (3*N canaux) au lieu d'une (3) ;
  2. trois sorties au lieu d'une : direction (tanh), accélérateur et frein (sigmoïde) ;
  3. pas de Dropout (il rendrait la politique aléatoire entre la collecte et l'apprentissage).

Le CRITIQUE estime la valeur d'une situation (la récompense future attendue). Il a son propre
réseau convolutif, initialisé au hasard : il apprend sans toucher aux réglages de l'acteur.

TRANSFERT DU MODÈLE SUPERVISÉ (`load_supervised`) :
  - les convolutions et les couches linéaires sont copiées telles quelles ;
  - la première convolution : poids copiés pour l'image COURANTE (les 3 derniers canaux),
    mis à ZÉRO pour les images passées. Au départ l'acteur ignore donc l'historique et
    donne exactement la même direction que model.pth. L'historique ne servira que si le RL
    y trouve un intérêt ;
  - accélérateur initialisé à `init_throttle` et frein à `init_brake`, indépendamment de l'image.
"""

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from .config import PPOConfig


def conv_stack(in_channels):
    # Même enchaînement que SteeringNet.features (les indices 0, 2, 4, 6 sont les convolutions)
    return nn.Sequential(
        nn.Conv2d(in_channels, 24, kernel_size=5, stride=2, padding=2),  # 24 x 14 x 64
        nn.ReLU(),
        nn.Conv2d(24, 36, kernel_size=5, stride=2, padding=2),  # 36 x 7 x 32
        nn.ReLU(),
        nn.Conv2d(36, 48, kernel_size=3, stride=2, padding=1),  # 48 x 4 x 16
        nn.ReLU(),
        nn.Conv2d(48, 64, kernel_size=3, padding=1),  # 64 x 4 x 16
        nn.ReLU(),
    )


def mlp_head(outputs):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 4 * 16, 100),
        nn.ReLU(),
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, outputs),
    )


def logit(p):
    return math.log(p / (1.0 - p))


class ActorCritic(nn.Module):
    ACTION_DIM = 3  # direction, accélérateur, frein

    def __init__(self, n_stack=4, init_std=(0.10, 0.15, 0.10), min_std=0.02, stack_stride=1):
        super().__init__()
        self.n_stack = n_stack
        self.stack_stride = stack_stride  # Écart entre images empilées : doit être le même au jeu qu'à l'entraînement
        self.min_log_std = math.log(min_std)

        self.actor_features = conv_stack(3 * n_stack)
        self.actor_head = mlp_head(self.ACTION_DIM)
        self.log_std = nn.Parameter(torch.log(torch.tensor(init_std, dtype=torch.float32)))

        self.critic_features = conv_stack(3 * n_stack)
        self.critic_head = mlp_head(1)

    # ----- Transfert depuis le modèle supervisé -----

    def load_supervised(self, state_dict, init_throttle=0.4, init_brake=0.02):
        """Charge les poids de model.pth (SteeringNet) dans l'acteur. Voir l'en-tête du fichier."""
        state = dict(state_dict)
        actor = self.actor_features.state_dict()
        for key in actor:
            if key == "0.weight":
                # (24, 3, 5, 5) -> (24, 3N, 5, 5) : image courante = derniers canaux, le reste à zéro
                weight = torch.zeros_like(actor[key])
                weight[:, -3:] = state["features.0.weight"]
                actor[key] = weight
            else:
                actor[key] = state[f"features.{key}"]
        self.actor_features.load_state_dict(actor)

        head = self.actor_head.state_dict()
        head["1.weight"], head["1.bias"] = state["regressor.1.weight"], state["regressor.1.bias"]
        head["3.weight"], head["3.bias"] = state["regressor.4.weight"], state["regressor.4.bias"]
        head["5.weight"] = torch.zeros_like(head["5.weight"])  # Pédales : indépendantes de l'image au départ
        head["5.bias"] = torch.zeros_like(head["5.bias"])
        head["5.weight"][0] = state["regressor.6.weight"][0]  # Ligne 0 = direction
        head["5.bias"][0] = state["regressor.6.bias"][0]
        head["5.bias"][1] = logit(init_throttle)
        head["5.bias"][2] = logit(init_brake)
        self.actor_head.load_state_dict(head)

    # ----- Calcul -----

    @staticmethod
    def _normalize(x):
        # Les observations sont stockées en uint8 ; process_frame les donnait divisées par 255
        return x.float() / 255.0 if x.dtype == torch.uint8 else x

    def mean_action(self, x):
        out = self.actor_head(self.actor_features(self._normalize(x)))
        return torch.cat([torch.tanh(out[:, :1]), torch.sigmoid(out[:, 1:])], dim=1)

    def value(self, x):
        return self.critic_head(self.critic_features(self._normalize(x))).squeeze(1)

    def distribution(self, x):
        std = torch.clamp(self.log_std, min=self.min_log_std).exp()
        return Normal(self.mean_action(x), std)

    @torch.no_grad()
    def act(self, x, deterministic=False):
        """Retourne (action brute, log-probabilité, valeur). L'action brute est l'échantillon non
        borné : c'est lui qui sert aux calculs de PPO. Pour le jeu, passer par to_env_action."""
        dist = self.distribution(x)
        raw = dist.mean if deterministic else dist.sample()
        return raw, dist.log_prob(raw).sum(-1), self.value(x)

    def evaluate(self, x, raw_action):
        dist = self.distribution(x)
        return dist.log_prob(raw_action).sum(-1), dist.entropy().sum(-1), self.value(x)

    @staticmethod
    def to_env_action(raw):
        """Borne l'action pour le jeu : direction dans [-1, 1], pédales dans [0, 1]."""
        low = torch.tensor([-1.0, 0.0, 0.0], device=raw.device)
        return torch.minimum(torch.maximum(raw, low), torch.ones_like(raw))

    def actor_parameters(self):
        return list(self.actor_features.parameters()) + list(self.actor_head.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic_features.parameters()) + list(self.critic_head.parameters())


def build_policy(supervised_path=None, config=None, n_stack=4, device="cpu", stack_stride=1):
    """Crée l'acteur-critique, et y charge le modèle supervisé si un chemin est donné."""
    config = config or PPOConfig()
    policy = ActorCritic(n_stack, config.init_std, config.min_std, stack_stride)
    if supervised_path:
        state = torch.load(supervised_path, map_location="cpu")
        policy.load_supervised(state, config.init_throttle, config.init_brake)
    return policy.to(device)


def save_policy(policy, path):
    # Contrairement à model.pth, on sauvegarde aussi n_stack (forme de la 1re couche) et l'écart
    # entre images empilées : sans eux, le modèle ne peut pas être rejoué correctement
    torch.save({"n_stack": policy.n_stack, "stack_stride": policy.stack_stride, "state_dict": policy.state_dict()}, path)


def load_policy(path, config=None, device="cpu"):
    data = torch.load(path, map_location=device)
    config = config or PPOConfig()
    policy = ActorCritic(data["n_stack"], config.init_std, config.min_std, data.get("stack_stride", 1))
    policy.load_state_dict(data["state_dict"])
    return policy.to(device).eval()
