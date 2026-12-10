"""Calibration : ce qui dépend du jeu, de la météo ou de la caméra.

Deux choses sont mesurées une fois, puis sauvegardées dans rl_calibration.json :
- la couleur de la route (asphalte), pour la distinguer de l'herbe ;
- l'échelle de vitesse : à quelle valeur de "mouvement de la route" correspond
  l'arrêt (0) et la vitesse maximale (1).

Les valeurs par défaut viennent de la capture de référence de Slow Roads
(printemps, plein jour, soleil) et suffisent pour tester, mais pas pour entraîner.
"""

import json
import os
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class Calibration:
    # Couleur de l'asphalte en Lab d'OpenCV : canaux a et b (la chrominance)
    road_a: float = 129.0
    road_b: float = 136.0
    road_tol: float = 8.0  # Distance maximale en (a, b) pour être de la "route"
    l_min: float = 35.0  # Luminosité tolérée (la route à l'ombre est plus sombre)
    l_max: float = 215.0

    # Échelle de vitesse, en unités du flux optique (voir vision.py)
    speed_floor: float = 0.0  # Valeur mesurée à l'arrêt (bruit)
    speed_ref: float = 8.0  # Valeur à la vitesse maximale
    calibrated: bool = False

    def save(self, path):
        with open(path, "w") as file:
            json.dump(asdict(self), file, indent=2)

    @classmethod
    def load(cls, path):
        if not os.path.exists(path):
            return cls()
        with open(path) as file:
            data = json.load(file)
        known = {key: value for key, value in data.items() if key in cls.__dataclass_fields__}
        return cls(**known)


def _zone_slice(box, width, height):
    x0, y0, x1, y1 = box
    return slice(int(y0 * height), int(y1 * height)), slice(int(x0 * width), int(x1 * width))


def fit_road_color(frames, vision_cfg):
    """Déduit la couleur de la route des zones à côté des roues.

    `frames` : images BGR d'analyse, prises voiture sur la route.
    Retourne un dict de champs de Calibration (road_a, road_b, road_tol, l_min, l_max).
    """
    pixels = []
    for frame in frames:
        height, width = frame.shape[:2]
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        for box in (vision_cfg.wheel_left, vision_cfg.wheel_right):
            rows, cols = _zone_slice(box, width, height)
            pixels.append(lab[rows, cols].reshape(-1, 3))
    pixels = np.concatenate(pixels).astype(np.float32)

    # Médiane puis on retire les valeurs aberrantes (lignes blanches, ombres, herbe)
    median_ab = np.median(pixels[:, 1:], axis=0)
    distance = np.hypot(pixels[:, 1] - median_ab[0], pixels[:, 2] - median_ab[1])
    road = pixels[distance <= 12.0]
    if len(road) < 50:
        raise ValueError("Pas assez de pixels de route à côté des roues : la voiture est-elle sur la route ?")

    road_a, road_b = road[:, 1].mean(), road[:, 2].mean()
    spread = max(road[:, 1].std(), road[:, 2].std())
    l_low, l_high = np.percentile(road[:, 0], [1, 99])
    return {
        "road_a": float(road_a),
        "road_b": float(road_b),
        "road_tol": float(np.clip(4.0 * spread + 3.0, 6.0, 14.0)),
        "l_min": float(max(20.0, l_low - 25.0)),
        "l_max": float(min(240.0, l_high + 25.0)),
    }


def fit_speed(rest_speeds, drive_speeds):
    """Échelle de vitesse : arrêt = médiane au repos, vitesse max = percentile 95 en roulant."""
    floor = float(np.median(rest_speeds)) if len(rest_speeds) else 0.0
    ref = float(np.percentile(drive_speeds, 95))
    return {"speed_floor": floor, "speed_ref": ref}
