"""Vision par ordinateur : tout ce que l'agent "sait" du jeu vient de cette image.

Aucune donnée interne du jeu n'est lue. À partir de l'image d'analyse (BGR, 320 x 180)
on déduit :
- si la voiture est sur la route (couleur de l'asphalte à côté des roues) ;
- si elle touche une barrière (pixels sombres et bruns juste à côté de la voiture) ;
- sa vitesse (défilement du sol entre deux images, par flux optique).

Tout est fait avec OpenCV classique, sans réseau de neurones : quelques millisecondes
par image, donc compatible avec les 15 images par seconde.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .calibration import Calibration
from .config import VisionConfig


@dataclass
class VisionResult:
    road_left: float  # Part de route dans la zone à gauche des roues (0 à 1)
    road_right: float
    road_score: float  # min(gauche, droite) : la roue la plus proche du bord
    road_factor: float  # 0 = au bord/hors route, 1 = bien sur la route (sert à la récompense)
    off_road: bool
    barrier_ratio: float  # Part de pixels "barrière" dans les zones de contact
    barrier_contact: bool
    speed_units: float  # Vitesse lissée, en unités du flux optique (sert à la calibration)
    speed: float  # Vitesse normalisée : 0 = arrêt, 1 = vitesse max calibrée
    flow_pixels: int  # Nombre de pixels utilisés pour la vitesse (0 = pas de mesure)
    road_mask: object = None  # Masques pour l'affichage de debug (None si non demandés)
    barrier_mask: object = None


def zone_bounds(box, width, height):
    """Convertit une zone en fractions vers des indices de pixels (au moins 1 pixel)."""
    x0, y0, x1, y1 = box
    px0, py0 = int(x0 * width), int(y0 * height)
    px1, py1 = max(int(x1 * width), px0 + 1), max(int(y1 * height), py0 + 1)
    return px0, py0, px1, py1


def zone_ratio(mask, box):
    px0, py0, px1, py1 = zone_bounds(box, mask.shape[1], mask.shape[0])
    return float(mask[py0:py1, px0:px1].mean())


class RoadAnalyzer:
    def __init__(self, calibration=None, config=None, keep_masks=False):
        self.calibration = calibration or Calibration()
        self.config = config or VisionConfig()
        self.keep_masks = keep_masks
        self._close_kernel = np.ones((3, 3), np.uint8)
        self._flow_cache = None
        self.reset()

    def reset(self):
        # À appeler au début de chaque épisode : plus d'image précédente
        self._prev_gray = None
        self._prev_time = None
        self._speed_units = 0.0

    # ----- Route et barrières -----

    def _masks(self, frame):
        cal, cfg = self.calibration, self.config
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lightness = lab[..., 0]
        a = lab[..., 1].astype(np.float32)
        b = lab[..., 2].astype(np.float32)

        # Route : chrominance proche de l'asphalte, luminosité tolérante
        distance_sq = (a - cal.road_a) ** 2 + (b - cal.road_b) ** 2
        road = (distance_sq <= cal.road_tol**2) & (lightness >= cal.l_min) & (lightness <= cal.l_max)
        # Lignes blanches : claires et neutres, elles font partie de la chaussée
        white = (lightness >= cfg.line_l_min) & (np.hypot(a - 128.0, b - 128.0) <= cfg.line_chroma_max)
        cx0, cy0, cx1, cy1 = zone_bounds(cfg.car_box, frame.shape[1], frame.shape[0])
        white[cy0:cy1, cx0:cx1] = False  # La carrosserie blanche n'est pas une ligne de route
        road = road | white
        road = cv2.morphologyEx(road.astype(np.uint8), cv2.MORPH_CLOSE, self._close_kernel)

        # Barrière : sombre ET chaude (bois). L'asphalte, même à l'ombre, reste neutre.
        barrier = (
            (lightness < cfg.barrier_l_max)
            & ((b - 128.0) > cfg.barrier_b_min)
            & ((a - 128.0) < cfg.barrier_a_max)
        ).astype(np.uint8)
        return road, barrier

    # ----- Vitesse -----

    def _flow_geometry(self, height, width):
        # Masque des pixels utilisables (sol devant la voiture, hors voiture) et facteur de
        # perspective par ligne. Calculés une fois par taille d'image.
        key = (height, width)
        if self._flow_cache is not None and self._flow_cache[0] == key:
            return self._flow_cache[1], self._flow_cache[2]

        cfg = self.config
        roi = np.zeros((height, width), bool)
        px0, py0, px1, py1 = zone_bounds(cfg.flow_roi, width, height)
        roi[py0:py1, px0:px1] = True
        cx0, cy0, cx1, cy1 = zone_bounds(cfg.car_box, width, height)
        roi[cy0:cy1, cx0:cx1] = False  # La voiture ne bouge pas par rapport à la caméra

        # Sur un sol plat, le déplacement vertical d'un point est proportionnel au carré de sa
        # distance sous l'horizon. En divisant par ce carré, toutes les lignes donnent la même
        # vitesse, quelle que soit leur hauteur dans l'image.
        below_horizon = np.arange(height, dtype=np.float32) / height - cfg.horizon_y
        row_factor = np.maximum(below_horizon, 0.05) ** 2
        row_factor = np.repeat(row_factor[:, None], width, axis=1)

        self._flow_cache = (key, roi, row_factor)
        return roi, row_factor

    def _update_speed(self, frame, timestamp):
        cfg = self.config
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, None, fx=cfg.flow_scale, fy=cfg.flow_scale, interpolation=cv2.INTER_AREA)

        used = 0
        if self._prev_gray is not None and self._prev_gray.shape == small.shape:
            dt = float(np.clip(timestamp - self._prev_time, cfg.dt_min, cfg.dt_max))
            flow = cv2.calcOpticalFlowFarneback(self._prev_gray, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            height, width = small.shape
            roi, row_factor = self._flow_geometry(height, width)

            # Le flux n'est fiable que là où il y a du contraste (pas sur l'asphalte uni)
            grad = np.abs(cv2.Sobel(self._prev_gray, cv2.CV_16S, 1, 0)) + np.abs(
                cv2.Sobel(self._prev_gray, cv2.CV_16S, 0, 1)
            )
            valid = roi & (grad > cfg.texture_min_grad)
            used = int(valid.sum())

            if used >= cfg.min_flow_pixels:
                # Déplacement vertical (en fractions de la hauteur), corrigé de la perspective, par seconde
                moving_down = flow[..., 1][valid] / height
                raw = float(np.median(moving_down / row_factor[valid])) / dt
                smoothing = cfg.speed_smoothing
                self._speed_units = smoothing * self._speed_units + (1.0 - smoothing) * raw
            else:
                self._speed_units *= 0.9  # Pas de mesure : on laisse la vitesse retomber doucement

        self._prev_gray, self._prev_time = small, timestamp
        return used

    # ----- Analyse complète d'une image -----

    def analyze(self, frame, timestamp):
        cfg, cal = self.config, self.calibration
        road, barrier = self._masks(frame)

        road_left = zone_ratio(road, cfg.wheel_left)
        road_right = zone_ratio(road, cfg.wheel_right)
        road_score = min(road_left, road_right)
        road_factor = float(np.clip((road_score - cfg.offroad_ratio) / (cfg.good_ratio - cfg.offroad_ratio), 0.0, 1.0))

        barrier_ratio = max(zone_ratio(barrier, cfg.barrier_left), zone_ratio(barrier, cfg.barrier_right))

        flow_pixels = self._update_speed(frame, timestamp)
        scale = max(cal.speed_ref - cal.speed_floor, 1e-6)
        speed = max(0.0, (self._speed_units - cal.speed_floor) / scale)

        return VisionResult(
            road_left=road_left,
            road_right=road_right,
            road_score=road_score,
            road_factor=road_factor,
            off_road=road_score < cfg.offroad_ratio,
            barrier_ratio=barrier_ratio,
            barrier_contact=barrier_ratio >= cfg.barrier_ratio_min,
            speed_units=self._speed_units,
            speed=speed,
            flow_pixels=flow_pixels,
            road_mask=road if self.keep_masks else None,
            barrier_mask=barrier if self.keep_masks else None,
        )
