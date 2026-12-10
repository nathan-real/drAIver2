"""Calibration de la vision : couleur de la route et échelle de vitesse.

À faire une fois, puis à refaire si l'on change la météo, l'heure, la saison ou la caméra.
Vous conduisez vous-même (clavier ou manette du jeu) : ce script ne fait que regarder
l'écran. La voiture doit rester SUR la route pendant les trois phases.

  1. immobile (4 s)               -> mesure du bruit de la vitesse à l'arrêt
  2. doucement (8 s)              -> vérifie que la vitesse mesurée augmente
  3. à fond, en ligne droite (10 s) -> définit la vitesse maximale (= 1 dans la récompense)

Résultat : rl_calibration.json, lu par l'entraînement.

  uv run python calibrate.py
"""

import time

import cv2
import numpy as np

from rl.calibration import Calibration, fit_road_color, fit_speed
from rl.config import CALIBRATION_PATH, FRAME_TIME, TARGET_FPS, VisionConfig
from rl.vision import RoadAnalyzer
from rl.windows_io import ScreenGrabber

PHASES = [
    ("immobile", 4, "Voiture ARRÊTÉE sur la route (frein)."),
    ("doucement", 8, "Roulez DOUCEMENT et régulièrement (environ un tiers de la vitesse max)."),
    ("à fond", 10, "Accélérez À FOND sur la ligne droite la plus longue possible."),
]
SKIP_SECONDS = 1.0  # On ignore le début de chaque phase (la vitesse lissée se stabilise)


def countdown(seconds):
    for remaining in range(seconds, 0, -1):
        print(f"  {remaining}...", end="", flush=True)
        time.sleep(1)
    print(" go !")


def record(grabber, analyzer, config, seconds):
    analyzer.reset()
    frames, speeds = [], []
    start = next_tick = time.perf_counter()
    while time.perf_counter() - start < seconds:
        next_tick += FRAME_TIME
        frame = cv2.resize(grabber.grab(), config.frame_size, interpolation=cv2.INTER_AREA)
        speeds.append(analyzer.analyze(frame, time.perf_counter()).speed_units)
        frames.append(frame)
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    skip = int(SKIP_SECONDS * TARGET_FPS)
    return frames, np.array(speeds[skip:])


def main():
    config = VisionConfig()
    grabber = ScreenGrabber()
    analyzer = RoadAnalyzer(Calibration(), config)  # Vitesse brute : étalonnage neutre
    print(__doc__)

    all_frames, speeds = [], {}
    for name, seconds, instruction in PHASES:
        input(f"\nPhase « {name} » : {instruction}\nAppuyez sur Entrée, puis cliquez sur la fenêtre du jeu.")
        countdown(5)
        frames, speeds[name] = record(grabber, analyzer, config, seconds)
        all_frames += frames[:: 3]  # Une image sur trois suffit pour la couleur
        print(f"  mesure : médiane {np.median(speeds[name]):.2f}, max {np.max(speeds[name]):.2f}")

    road = fit_road_color(all_frames, config)
    speed = fit_speed(speeds["immobile"], speeds["à fond"])
    calibration = Calibration(**road, **speed, calibrated=True)

    # ---- Vérifications : on prévient plutôt que de laisser un mauvais réglage fausser l'entraînement
    warnings = []
    noise = float(np.std(speeds["immobile"]))
    slow, fast = np.median(speeds["doucement"]), np.median(speeds["à fond"])
    if slow < calibration.speed_floor + 3 * noise + 0.05:
        warnings.append("La vitesse n'est pas détectée quand vous roulez doucement. Regardez debug_vision.py : "
                        "la zone bleue doit couvrir du sol texturé (herbe, bord de route).")
    if fast < 1.3 * slow:
        warnings.append("La vitesse mesurée n'augmente presque pas entre « doucement » et « à fond » : la mesure "
                        "sature. La récompense de vitesse ne distinguera plus les vitesses élevées.")
    if calibration.speed_floor > 0.3 * calibration.speed_ref:
        warnings.append("Le bruit à l'arrêt est important par rapport à la vitesse max : mesure peu fiable.")

    checker = RoadAnalyzer(calibration, config)
    scores = [checker.analyze(frame, 0.0).road_score for frame in all_frames]
    on_road = float(np.mean(np.array(scores) >= 0.9))
    if on_road < 0.8:
        warnings.append(f"La route n'est reconnue à côté des roues que dans {on_road:.0%} des images : "
                        "la voiture est-elle restée sur la route ? Vérifiez avec debug_vision.py.")

    calibration.save(CALIBRATION_PATH)
    print(f"\nCouleur de la route : a={calibration.road_a:.1f} b={calibration.road_b:.1f} tolérance {calibration.road_tol:.1f}")
    print(f"Vitesse : arrêt = {calibration.speed_floor:.2f}, maximale = {calibration.speed_ref:.2f} (unités du flux)")
    print(f"Route reconnue à côté des roues : {on_road:.0%} des images")
    print(f"Sauvegardé dans {CALIBRATION_PATH}")
    for message in warnings:
        print(f"\nATTENTION : {message}")
    if not warnings:
        print("\nCalibration cohérente.")


if __name__ == "__main__":
    main()
