"""Faux jeu de course en pseudo-3D, pour tester tout le code RL sans Slow Roads.

Il imite ce que voit l'agent : une route grise, de l'herbe, des clôtures en bois, une
voiture blanche fixe au centre, avec les couleurs mesurées sur la capture de référence.
Le sol a une texture ancrée dans le monde : en avançant, elle défile comme dans le vrai jeu,
ce qui permet de tester l'estimation de vitesse.

Il offre les mêmes méthodes que le vrai jeu vu par DrivingEnv :
  - écran : grab()                              (image BGR 16:9)
  - manette : send(), respawn(), neutral()
  - temps : clock(), sleep()                    (temps simulé, donc aucune attente réelle)

ATTENTION : ce n'est pas un test de performance. Le modèle supervisé a appris sur
Slow Roads et ne saura pas conduire ici. Ce simulateur sert à vérifier que le code
tourne et que la détection / les récompenses réagissent correctement.
"""

import math

import cv2
import numpy as np


def _lab_to_bgr(l, a, b):
    return cv2.cvtColor(np.uint8([[[l, a, b]]]), cv2.COLOR_LAB2BGR)[0, 0].astype(np.int16)


# Couleurs mesurées sur la capture de référence (Lab d'OpenCV)
SKY = _lab_to_bgr(199, 124, 104)
ROAD = _lab_to_bgr(120, 129, 136)
GRASS = _lab_to_bgr(140, 116, 158)
WOOD = _lab_to_bgr(45, 121, 150)
WHITE = _lab_to_bgr(225, 128, 127)

ROAD_HALF_WIDTH = 3.5  # m
FENCE_OFFSET = 3.0  # m entre le bord de la route et la clôture
CAMERA_HEIGHT = 1.46  # m, déduit de la perspective de la capture de référence
HORIZON = 0.32  # fraction de la hauteur
WHEEL_BASE = 2.7


def curvature(s):
    """Courbure de la route (1/m, positive = vers la droite) en fonction de l'abscisse s."""
    return 0.004 * np.sin(0.05 * s) + 0.003 * np.sin(0.13 * s + 1.0)


def _hash_noise(i, j):
    # Bruit pseudo-aléatoire déterministe en [0, 1), fonction de cellules entières du monde
    h = (i.astype(np.int64) * 73856093) ^ (j.astype(np.int64) * 19349663)
    return ((h * 2654435761) % 4096) / 4096.0


def _smooth_noise(u, v, cell):
    # Bruit "de valeur" lisse : interpolation entre des valeurs aléatoires placées sur une grille
    # de pas `cell`. Sert à fabriquer un sol dont la texture a des détails à plusieurs échelles.
    x, y = u / cell, v / cell
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    top = _hash_noise(x0, y0) * (1 - fx) + _hash_noise(x0 + 1, y0) * fx
    bottom = _hash_noise(x0, y0 + 1) * (1 - fx) + _hash_noise(x0 + 1, y0 + 1) * fx
    return top * (1 - fy) + bottom * fy


def ground_texture(along, across):
    # Texture du sol en [-0.5, 0.5], ancrée dans le monde : 3 échelles (8 m, 2 m, 0,5 m)
    value = 0.5 * _smooth_noise(along, across, 8.0) + 0.3 * _smooth_noise(along, across, 2.0) + 0.2 * _smooth_noise(along, across, 0.5)
    return value - 0.5


class SimGame:
    def __init__(self, width=320, height=180, seed=0):
        self.width, self.height = width, height
        self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.controls = (0.0, 0.0, 0.0)
        self.respawn_count = 0
        self.place()

    # ----- Interface "temps" -----
    def clock(self):
        return self.time

    def sleep(self, seconds):
        self.advance(seconds)

    # ----- Interface "manette" -----
    def send(self, steering, throttle, brake):
        self.controls = (float(steering), float(throttle), float(brake))

    def neutral(self):
        self.controls = (0.0, 0.0, 0.0)

    def respawn(self):
        self.respawn_count += 1
        self.place(s=self.s, offset=0.0, heading=0.0, speed=0.0)

    # ----- Physique -----
    def place(self, s=0.0, offset=0.0, heading=0.0, speed=0.0):
        """s : abscisse sur la route (m). offset : écart latéral au centre (m, + = droite).
        heading : cap relatif à la route (rad, + = vers la droite). speed : m/s."""
        self.s, self.x, self.psi, self.v = float(s), float(offset), float(heading), float(speed)

    def advance(self, seconds):
        steps = max(1, int(math.ceil(seconds * 60)))
        dt = seconds / steps
        for _ in range(steps):
            steering, throttle, brake = self.controls
            off_road = abs(self.x) > ROAD_HALF_WIDTH - 0.8
            drag = 0.2 * (4.0 if off_road else 1.0)
            accel = 5.0 * throttle - 9.0 * brake - drag * self.v - (0.3 if self.v > 0.1 else 0.0)
            self.v = max(0.0, self.v + accel * dt)

            angle = steering * 0.4 / (1.0 + 0.1 * self.v)
            self.psi += (self.v * math.tan(angle) / WHEEL_BASE - curvature(self.s) * self.v) * dt
            self.psi = float(np.clip(self.psi, -1.3, 1.3))
            self.x += self.v * math.sin(self.psi) * dt
            self.s += self.v * math.cos(self.psi) * dt
        self.time += seconds

    # ----- Rendu -----
    def _center_lateral(self, distances):
        # Position latérale du centre de la route (m, + = droite), vue de la caméra, à ces distances
        grid = np.linspace(0.0, 160.0, 321)
        kappa = curvature(self.s + grid)
        heading = np.concatenate([[0.0], np.cumsum((kappa[1:] + kappa[:-1]) / 2 * np.diff(grid))])
        lateral = np.concatenate([[0.0], np.cumsum((heading[1:] + heading[:-1]) / 2 * np.diff(grid))])
        return np.interp(distances, grid, lateral) - self.x - self.psi * distances

    def grab(self):
        width, height = self.width, self.height
        horizon = int(HORIZON * height)
        focal = 0.8 * width
        image = np.empty((height, width, 3), np.int16)
        image[:horizon] = SKY

        rows = np.arange(horizon + 1, height)
        below = (rows - horizon).astype(np.float32)
        distance = np.minimum(focal * CAMERA_HEIGHT / below, 160.0)
        center = self._center_lateral(distance)  # (rows,)

        cols = np.arange(width, dtype=np.float32)
        lateral = (cols[None, :] - width / 2) * CAMERA_HEIGHT / below[:, None]  # (rows, cols), en m
        from_center = lateral - center[:, None]  # position dans le repère de la route

        # Texture ancrée dans le monde, en (abscisse le long de la route, position dans la route)
        along = (self.s + distance)[:, None] * np.ones((1, width))
        noise = ground_texture(along, from_center)

        on_road = np.abs(from_center) <= ROAD_HALF_WIDTH
        ground = np.where(on_road[..., None], ROAD, GRASS).astype(np.float32)
        ground += np.where(on_road, 40.0, 150.0)[..., None] * noise[..., None]

        # Lignes blanches : bords de route et pointillés du centre (ancrés dans le monde)
        pixel_m = CAMERA_HEIGHT / below[:, None]  # taille d'un pixel en m
        edge = (np.abs(np.abs(from_center) - (ROAD_HALF_WIDTH - 0.2)) < np.maximum(0.1, pixel_m))
        dashes = ((self.s + distance) % 12.0 < 5.0)[:, None]
        center_line = (np.abs(from_center) < np.maximum(0.1, pixel_m)) & dashes
        ground[edge | center_line] = WHITE

        image[horizon + 1 :] = np.clip(ground, 0, 255).astype(np.int16)
        image[horizon] = image[horizon + 1]
        image = np.clip(image, 0, 255).astype(np.uint8)

        self._draw_fences(image, horizon, focal)
        self._draw_car(image)
        return image

    def _draw_fences(self, image, horizon, focal):
        post_spacing = 3.0
        first = math.ceil(self.s / post_spacing) * post_spacing
        distances = np.arange(first, first + 150.0, post_spacing) - self.s
        distances = distances[distances > 1.5][::-1]  # Du plus loin au plus proche
        centers = self._center_lateral(distances)
        color = tuple(int(c) for c in WOOD)
        width = image.shape[1]

        for side in (-1, 1):
            offset = side * (ROAD_HALF_WIDTH + FENCE_OFFSET)
            previous = None  # (x, base, échelle) du poteau précédent, pour tracer les lisses
            for distance, center in zip(distances, centers):
                scale = focal / distance  # pixels par mètre à cette distance
                x = width / 2 + (center + offset) * scale
                base = horizon + CAMERA_HEIGHT * scale
                if not -80 < x < width + 80:
                    previous = None
                    continue
                half_width = max(1.0, 0.12 * scale)
                cv2.rectangle(image, (int(x - half_width), int(base - 1.0 * scale)), (int(x + half_width), int(base)), color, -1)
                if previous is not None:
                    for rail_height in (0.9, 0.5):
                        start_point = (int(previous[0]), int(previous[1] - rail_height * previous[2]))
                        end_point = (int(x), int(base - rail_height * scale))
                        cv2.line(image, start_point, end_point, color, max(1, int(0.07 * scale)))
                previous = (x, base, scale)

    def _draw_car(self, image):
        height, width = image.shape[:2]
        x0, y0, x1, y1 = int(0.34 * width), int(0.40 * height), int(0.66 * width), int(0.78 * height)
        white = tuple(int(c) for c in WHITE)
        cv2.rectangle(image, (x0, y0), (x1, y1), white, -1)
        cv2.rectangle(image, (x0 + (x1 - x0) // 6, y0 + (y1 - y0) // 8), (x1 - (x1 - x0) // 6, y0 + (y1 - y0) // 2), (90, 70, 50), -1)
        cv2.rectangle(image, (x0 + 4, y1 - (y1 - y0) // 3), (x0 + (x1 - x0) // 4, y1 - (y1 - y0) // 5), (40, 40, 160), -1)
        cv2.rectangle(image, (x1 - (x1 - x0) // 4, y1 - (y1 - y0) // 3), (x1 - 4, y1 - (y1 - y0) // 5), (40, 40, 160), -1)


def expert_action(game, target_speed=14.0):
    """Conducteur de référence qui LIT L'ÉTAT INTERNE du simulateur. Réservé aux tests :
    l'agent RL, lui, n'a accès qu'à l'image."""
    target_heading = float(np.clip(-0.12 * game.x, -0.3, 0.3))
    feed_forward = curvature(game.s) * WHEEL_BASE
    steering = 2.5 * (target_heading - game.psi) + 5.0 * feed_forward
    throttle = float(np.clip(0.5 + 0.2 * (target_speed - game.v), 0.0, 1.0))
    brake = float(np.clip(0.2 * (game.v - target_speed - 2.0), 0.0, 1.0))
    return float(np.clip(steering, -1, 1)), throttle, brake
