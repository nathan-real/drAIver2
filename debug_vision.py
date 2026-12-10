"""Montre ce que la vision "voit" : route, barrières, zones de mesure, vitesse.

C'est l'outil à utiliser AVANT tout entraînement pour vérifier que la détection marche
dans votre jeu, et pour régler les zones de rl/config.py si besoin.

  uv run python debug_vision.py                            # en direct sur l'écran (q ou Échap : quitter)
  uv run python debug_vision.py --image capture.png        # sur une capture d'écran (écrit debug_vision.png)
  uv run python debug_vision.py --sim                      # sur le simulateur (démonstration)

Légende : vert = route détectée, rouge = barrière détectée.
Cadres : blanc = voiture, vert/rouge = zones à côté des roues (rouge = hors route),
orange = zones de contact avec une barrière, bleu = zone où la vitesse est mesurée.
"""

import argparse
import time

import cv2
import numpy as np

from rl.calibration import Calibration
from rl.config import CALIBRATION_PATH, FRAME_TIME, VisionConfig
from rl.vision import RoadAnalyzer, zone_bounds

SCALE = 3  # Agrandissement de l'affichage


def draw_overlay(frame, result, config):
    height, width = frame.shape[:2]
    shown = frame.copy()
    if result.road_mask is not None:
        shown[result.road_mask > 0] = (0.65 * shown[result.road_mask > 0] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
    if result.barrier_mask is not None:
        shown[result.barrier_mask > 0] = (0.3 * shown[result.barrier_mask > 0] + 0.7 * np.array([0, 0, 255])).astype(np.uint8)
    shown = cv2.resize(shown, (width * SCALE, height * SCALE), interpolation=cv2.INTER_NEAREST)

    def rectangle(box, color):
        x0, y0, x1, y1 = zone_bounds(box, width, height)
        cv2.rectangle(shown, (x0 * SCALE, y0 * SCALE), (x1 * SCALE, y1 * SCALE), color, 1)

    rectangle(config.car_box, (255, 255, 255))
    rectangle(config.flow_roi, (255, 120, 0))
    off_color = (0, 0, 255) if result.off_road else (0, 200, 0)
    rectangle(config.wheel_left, off_color)
    rectangle(config.wheel_right, off_color)
    rectangle(config.barrier_left, (0, 140, 255))
    rectangle(config.barrier_right, (0, 140, 255))

    lines = [
        f"route G {result.road_left:.2f}  D {result.road_right:.2f}  -> {'HORS ROUTE' if result.off_road else 'sur la route'}",
        f"barriere {result.barrier_ratio:.3f}  -> {'CONTACT' if result.barrier_contact else 'rien'}",
        f"vitesse {result.speed:.2f}  (flux {result.speed_units:.2f}, {result.flow_pixels} px)",
    ]
    for index, text in enumerate(lines):
        y = 20 + index * 22
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(shown, (3, y - text_height - 3), (9 + text_width, y + 5), (0, 0, 0), -1)  # Fond noir lisible
        cv2.putText(shown, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return shown


def to_16_9(image):
    # Même rognage que recorder.py / main.py : on retire le haut pour obtenir du 16:9
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    return image[max(0, height - int(width * 9 / 16)) :, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", help="Analyser une capture d'écran au lieu du direct")
    parser.add_argument("--out", default="debug_vision.png", help="Fichier de sortie pour --image")
    parser.add_argument("--sim", action="store_true", help="Utiliser le simulateur")
    parser.add_argument("--calibration", default=CALIBRATION_PATH)
    args = parser.parse_args()

    calibration = Calibration.load(args.calibration)
    config = VisionConfig()
    analyzer = RoadAnalyzer(calibration, config, keep_masks=True)
    if not calibration.calibrated:
        print(f"(Pas de calibration : {args.calibration} absent, valeurs par défaut de Slow Roads.)")

    if args.image:
        image = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise SystemExit(f"Image introuvable : {args.image}")
        frame = cv2.resize(to_16_9(image), config.frame_size, interpolation=cv2.INTER_AREA)
        result = analyzer.analyze(frame, 0.0)
        cv2.imwrite(args.out, draw_overlay(frame, result, config))
        print(f"Écrit : {args.out}")
        return

    if args.sim:
        from rl.sim import SimGame, expert_action

        game = SimGame()
        game.place(speed=10)
        grab, now = game.grab, game.clock
        step = lambda: (game.send(*expert_action(game, 12.0)), game.advance(FRAME_TIME))  # noqa: E731
    else:
        from rl.windows_io import ScreenGrabber

        grabber = ScreenGrabber()
        grab, now = grabber.grab, time.perf_counter
        step = lambda: None  # noqa: E731

    print("Fenêtre ouverte. q ou Échap pour quitter.")
    while True:
        started = time.perf_counter()
        step()
        frame = cv2.resize(grab(), config.frame_size, interpolation=cv2.INTER_AREA)
        result = analyzer.analyze(frame, now())
        cv2.imshow("drAIver - vision", draw_overlay(frame, result, config))
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break
        time.sleep(max(0.0, FRAME_TIME - (time.perf_counter() - started)))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
