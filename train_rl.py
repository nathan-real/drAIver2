"""Entraînement par renforcement (PPO) à partir du modèle supervisé.

L'agent conduit dans le vrai jeu, reçoit des récompenses calculées à partir de l'image seule
(vitesse, route, barrières) et améliore sa politique. Le modèle supervisé model.pth sert de
point de départ : au début l'agent conduit exactement comme avant.

AVANT DE LANCER (voir RECAP_RL.txt) :
  1. uv run python debug_vision.py     -> vérifier que route / barrières / vitesse sont bien détectées
  2. uv run python calibrate.py        -> écrit rl_calibration.json
  3. Dans le jeu : bouton de respawn à vérifier (Triangle de la manette = Y de la manette virtuelle)

  uv run python train_rl.py                                  # nouvel entraînement
  uv run python train_rl.py --resume rl_runs/<session>/latest.pt
  uv run python train_rl.py --sim --updates 3                # essai sans le jeu (simulateur)

Pendant l'entraînement : Entrée = pause / reprise, Échap ou Ctrl+C = arrêt propre.
Le meilleur modèle est sauvegardé dans model_rl.pth ; journaux et courbes dans rl_runs/.
"""

import argparse
import dataclasses
import time

import torch

from rl.calibration import Calibration
from rl.config import BC_MODEL_PATH, CALIBRATION_PATH, RL_MODEL_PATH, RUNS_DIR, EnvConfig, PPOConfig
from rl.env import DrivingEnv
from rl.policy import ActorCritic, build_policy
from rl.reward import RewardTracker
from rl.trainer import NoControl, train
from rl.vision import RoadAnalyzer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=BC_MODEL_PATH, help="Modèle supervisé de départ")
    parser.add_argument("--resume", help="Reprendre depuis rl_runs/<session>/latest.pt")
    parser.add_argument("--updates", type=int, default=200, help="Nombre total de mises à jour")
    parser.add_argument("--rollout-steps", type=int, default=PPOConfig.rollout_steps, help="Images par mise à jour")
    parser.add_argument("--output", default=RL_MODEL_PATH, help="Où sauvegarder le meilleur modèle")
    parser.add_argument("--calibration", default=CALIBRATION_PATH)
    parser.add_argument("--no-calib", action="store_true", help="Passer outre l'absence de calibration (déconseillé)")
    parser.add_argument("--respawn-mode", choices=["gamepad", "keyboard"], default=EnvConfig.respawn_mode)
    parser.add_argument("--respawn-button", default=EnvConfig.respawn_button, help="Bouton de la manette (Y, A, B, X...)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sim", action="store_true", help="Simulateur à la place du jeu (test de la chaîne)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    ppo_config = dataclasses.replace(PPOConfig(), rollout_steps=args.rollout_steps)
    env_config = dataclasses.replace(EnvConfig(), respawn_mode=args.respawn_mode, respawn_button=args.respawn_button)

    calibration = Calibration.load(args.calibration)
    if not calibration.calibrated and not args.sim and not args.no_calib:
        raise SystemExit(
            f"Pas de calibration ({args.calibration}). Lancez d'abord :  uv run python calibrate.py\n"
            "(Sans elle, l'échelle de vitesse est fausse et la récompense n'a pas de sens.)"
        )

    # ---- Politique : reprise d'une session ou départ du modèle supervisé
    start_update, optimizer_state, best_reward = 0, None, -float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        policy = ActorCritic(checkpoint["n_stack"], ppo_config.init_std, ppo_config.min_std,
                             checkpoint.get("stack_stride", 1)).to(device)
        policy.load_state_dict(checkpoint["policy"])
        start_update, optimizer_state = checkpoint["update"], checkpoint["optimizer"]
        best_reward = checkpoint.get("best_reward", best_reward)
        print(f"Reprise à la mise à jour {start_update} ({args.resume})")
    else:
        policy = build_policy(args.model, ppo_config, env_config.n_stack, device, env_config.stack_stride)
        print(f"Départ du modèle supervisé : {args.model}")
    env_config = dataclasses.replace(env_config, n_stack=policy.n_stack, stack_stride=policy.stack_stride)

    # ---- Monde : vrai jeu ou simulateur
    analyzer = RoadAnalyzer(calibration)
    if args.sim:
        from rl.sim import SimGame

        game = SimGame(seed=args.seed)
        env = DrivingEnv(game, game, analyzer, RewardTracker(), env_config, clock=game.clock, sleep=game.sleep)
        control = NoControl()
    else:
        from rl.windows_io import KeyboardControl, ScreenGrabber, VirtualGamepad

        pad = VirtualGamepad(env_config.respawn_mode, env_config.respawn_button, env_config.respawn_key)
        env = DrivingEnv(ScreenGrabber(), pad, analyzer, RewardTracker(), env_config)
        control = KeyboardControl()
        print("Mettez le jeu au premier plan, voiture sur la route.")
        for remaining in range(5, 0, -1):
            print(f"  démarrage dans {remaining}...", end="\r", flush=True)
            time.sleep(1)
        print(" " * 40)

    print(f"Appareil : {device} | {ppo_config.rollout_steps} images par mise à jour | "
          f"{ppo_config.critic_warmup_updates} mises à jour d'échauffement du critique")
    train(env, policy, ppo_config, run_dir=None, best_model_path=args.output, n_updates=args.updates,
          control=control, start_update=start_update, optimizer_state=optimizer_state, best_reward=best_reward)


if __name__ == "__main__":
    main()
