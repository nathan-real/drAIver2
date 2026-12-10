"""Entrées/sorties avec le vrai jeu : capture d'écran, manette virtuelle, clavier.

Windows uniquement, comme main.py et recorder.py (ViGEmBus, ctypes.windll).
Les imports de mss et vgamepad sont faits à la création des objets, pour que le reste
du code RL (et le simulateur) fonctionne sans eux.

Interface attendue par DrivingEnv (le simulateur SimGame offre la même) :
  screen.grab()  -> image BGR 16:9
  pad.send(steering, throttle, brake), pad.respawn(), pad.neutral()
"""

import ctypes
import time

import cv2
import numpy as np

# Codes Windows des touches du clavier
KEY_ENTER = 0x0D
KEY_ESCAPE = 0x1B
KEY_LEFT = 0x25
KEY_UP = 0x26
KEY_RIGHT = 0x27
KEY_DOWN = 0x28


def is_pressed(key):
    # Lit le clavier même quand la fenêtre active est celle du jeu (comme main.py)
    return bool(ctypes.windll.user32.GetAsyncKeyState(key) & 0x8000)


class ScreenGrabber:
    """Capture de l'écran principal, rognée en 16:9, identique à recorder.py et main.py."""

    def __init__(self, monitor_index=1):
        import mss

        self.sct = mss.mss()
        self.monitor = self.sct.monitors[monitor_index]

    def grab(self):
        img_bgra = np.array(self.sct.grab(self.monitor))
        height, width = img_bgra.shape[:2]
        target_height = int(width * 9 / 16)
        crop_amount = max(0, height - target_height)
        return cv2.cvtColor(img_bgra[crop_amount:height, :], cv2.COLOR_BGRA2BGR)


class VirtualGamepad:
    """Manette Xbox virtuelle (vgamepad) : direction, accélérateur, frein et respawn."""

    def __init__(self, respawn_mode="gamepad", respawn_button="Y", respawn_key=0x52):
        import vgamepad as vg

        self.vg = vg
        self.pad = vg.VX360Gamepad()
        self.respawn_mode = respawn_mode
        self.respawn_key = respawn_key
        self.respawn_button = getattr(vg.XUSB_BUTTON, f"XUSB_GAMEPAD_{respawn_button}")

    def send(self, steering, throttle, brake):
        self.pad.left_joystick_float(x_value_float=steering, y_value_float=0.0)
        self.pad.right_trigger_float(value_float=throttle)
        self.pad.left_trigger_float(value_float=brake)
        self.pad.update()

    def neutral(self):
        self.pad.reset()
        self.pad.update()

    def respawn(self):
        """Replace la voiture sur la route avec le bouton (ou la touche) de respawn du jeu."""
        self.neutral()
        if self.respawn_mode == "keyboard":
            ctypes.windll.user32.keybd_event(self.respawn_key, 0, 0, 0)
            time.sleep(0.15)
            ctypes.windll.user32.keybd_event(self.respawn_key, 0, 2, 0)  # 2 = relâchement
        else:
            self.pad.press_button(self.respawn_button)
            self.pad.update()
            time.sleep(0.15)
            self.pad.release_button(self.respawn_button)
            self.pad.update()


class KeyboardControl:
    """Commandes de l'entraînement au clavier : Entrée = pause / reprise, Échap = arrêt propre."""

    def __init__(self):
        self._enter_was_pressed = False

    def poll(self):
        """Retourne "pause", "stop" ou None. Réagit à l'appui, pas au maintien."""
        if is_pressed(KEY_ESCAPE):
            return "stop"
        enter = is_pressed(KEY_ENTER)
        command = "pause" if (enter and not self._enter_was_pressed) else None
        self._enter_was_pressed = enter
        return command

    def wait_resume(self):
        """Bloque jusqu'à un nouvel appui sur Entrée. Retourne "stop" si Échap est pressé."""
        while is_pressed(KEY_ENTER):  # Attend le relâchement de l'appui qui a mis en pause
            time.sleep(0.02)
        while True:
            if is_pressed(KEY_ESCAPE):
                return "stop"
            if is_pressed(KEY_ENTER):
                while is_pressed(KEY_ENTER):
                    time.sleep(0.02)
                self._enter_was_pressed = False
                return "resume"
            time.sleep(0.05)
