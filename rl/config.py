"""Tous les réglages du module RL au même endroit.

- Les zones de l'image sont des fractions (x0, y0, x1, y1) comprises entre 0 et 1.
  Elles ne dépendent donc pas de la résolution. Elles sont calées sur la capture de
  référence du dossier settings/ : à revérifier avec `debug_vision.py` si la caméra
  ou la fenêtre du jeu change.
- Les récompenses sont décrites dans RewardConfig. C'est là qu'on règle l'équilibre
  entre "aller vite" et "ne pas sortir".
"""

from dataclasses import dataclass

TARGET_FPS = 15  # Même cadence que recorder.py et main.py
FRAME_TIME = 1.0 / TARGET_FPS
MODEL_FRAME_SIZE = (128, 72)  # (largeur, hauteur) : image donnée au réseau, comme au dataset


@dataclass
class VisionConfig:
    """Détection de la route, des barrières et de la vitesse à partir de l'image seule."""

    # Image d'analyse (plus grande que celle du réseau, pour mieux voir le mouvement)
    frame_size: tuple = (320, 180)

    # La voiture est fixe à l'écran (caméra de poursuite) : on la masque pour le mouvement
    car_box: tuple = (0.33, 0.37, 0.67, 0.80)

    # Zones juste à côté des roues : si la route y disparaît, la voiture sort
    wheel_left: tuple = (0.26, 0.68, 0.325, 0.80)
    wheel_right: tuple = (0.675, 0.68, 0.74, 0.80)
    offroad_ratio: float = 0.5  # Part de route minimale dans la zone la plus mauvaise
    good_ratio: float = 0.9  # Au-dessus, la voiture est considérée parfaitement sur la route
    # Les lignes blanches de la route comptent comme de la route (pixels clairs et neutres)
    line_l_min: float = 150.0
    line_chroma_max: float = 7.0

    # Zones de contact avec une barrière (de part et d'autre de la voiture)
    barrier_left: tuple = (0.16, 0.55, 0.34, 0.85)
    barrier_right: tuple = (0.66, 0.55, 0.84, 0.85)
    barrier_ratio_min: float = 0.04  # Part de pixels "bois" dans la zone pour parler de contact
    # Pixel "barrière" = sombre ET chaud (bois brun). Valeurs en échelle Lab d'OpenCV.
    barrier_l_max: float = 95.0
    barrier_b_min: float = 14.0  # (b - 128) minimal : couleur jaune-brun
    barrier_a_max: float = -3.0  # (a - 128) maximal : pas de gris neutre

    # Estimation de la vitesse par flux optique sur le sol devant la voiture
    # Bande haute du sol : plus bas dans l'image, le sol "zoome" trop d'une image à l'autre et le
    # flux optique sous-estime la vitesse (mesuré sur le simulateur).
    flow_roi: tuple = (0.0, 0.44, 1.0, 0.60)
    horizon_y: float = 0.32  # Ligne d'horizon (fraction de la hauteur), sert à corriger la perspective
    flow_scale: float = 0.5  # Le flux est calculé sur une image réduite (plus rapide)
    texture_min_grad: float = 25.0  # Seuil de contraste local : le flux n'est fiable que sur les zones texturées
    min_flow_pixels: int = 60  # En dessous, on garde l'ancienne vitesse
    speed_smoothing: float = 0.5  # Lissage de la vitesse entre deux images (0 = aucun)
    dt_min: float = 0.02
    dt_max: float = 0.5


@dataclass
class RewardConfig:
    """Récompenses, punitions et règles de fin d'épisode.

    Ordre de grandeur : à pleine vitesse sur la route, la voiture gagne `speed_weight`
    par image (15 images/s). Une sortie de route coûte `offroad_end` d'un coup, plus
    toute la récompense qu'elle ne gagnera plus.
    """

    # Récompense : vitesse (normalisée, 1 = vitesse max calibrée) x qualité de position sur la route
    speed_weight: float = 1.0
    speed_cap: float = 1.2  # Plafond, pour ne pas récompenser le bruit de mesure

    # Malus de lenteur, proportionnel au manque de vitesse sous `slow_speed`
    slow_speed: float = 0.25
    slow_weight: float = 0.5

    # Punitions à chaque image passée hors route / contre une barrière
    offroad_step: float = 1.0
    barrier_step: float = 2.0

    # Fin d'épisode : nombre d'images consécutives avant de déclarer l'événement (anti-bruit)
    offroad_max_frames: int = 10  # ~0,7 s hors route
    barrier_max_frames: int = 3
    stuck_speed: float = 0.03  # Vitesse considérée comme "à l'arrêt"
    stuck_frames: int = 45  # ~3 s à l'arrêt
    grace_frames: int = 20  # Après une remise en route, pas de malus de lenteur (~1,3 s)

    # Punitions ponctuelles à la fin de l'épisode
    offroad_end: float = 10.0
    barrier_end: float = 15.0
    stuck_end: float = 5.0


@dataclass
class EnvConfig:
    """Environnement de conduite : empilement d'images et remise en route."""

    n_stack: int = 4  # Image courante + 3 précédentes
    stack_stride: int = 1  # Écart entre images empilées (2 = une image sur deux, mouvement plus visible)
    max_episode_steps: int = 1000  # ~66 s, puis l'épisode est coupé (sans punition)

    # Remise en route après une sortie : bouton "Respawn" de Slow Roads
    respawn_mode: str = "gamepad"  # "gamepad" (bouton de la manette virtuelle) ou "keyboard" (touche)
    respawn_button: str = "Y"  # Y sur manette Xbox = Triangle sur PS4 (à vérifier dans le jeu)
    respawn_key: int = 0x52  # Touche R (code Windows), utilisée si respawn_mode == "keyboard"
    respawn_settle_s: float = 1.2  # Attente après le respawn avant de vérifier
    respawn_retries: int = 3
    respawn_min_road: float = 0.8  # Part de route exigée à côté des roues pour valider le respawn


@dataclass
class PPOConfig:
    """Hyperparamètres de PPO. Valeurs de départ prudentes pour affiner un modèle déjà bon."""

    rollout_steps: int = 1024  # ~68 s de conduite par mise à jour
    minibatch_size: int = 128
    epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    target_kl: float = 0.02  # Arrêt anticipé des epochs si la politique bouge trop
    max_grad_norm: float = 0.5
    entropy_coef: float = 0.0

    actor_lr: float = 3e-5  # Petit : l'acteur sait déjà conduire, on l'affine
    critic_lr: float = 3e-4  # Plus grand : le critique part de zéro
    critic_warmup_updates: int = 3  # Mises à jour où seul le critique apprend (l'acteur reste intact)

    # Bruit d'exploration initial (écart-type) : direction, accélérateur, frein
    init_std: tuple = (0.10, 0.15, 0.10)
    min_std: float = 0.02
    init_throttle: float = 0.4  # Même valeur que THROTTLE dans main.py
    init_brake: float = 0.02


# Fichiers
CALIBRATION_PATH = "rl_calibration.json"
BC_MODEL_PATH = "model.pth"  # Modèle supervisé de départ
RL_MODEL_PATH = "model_rl.pth"  # Meilleur modèle RL
RUNS_DIR = "rl_runs"  # Journaux et sauvegardes d'entraînement
