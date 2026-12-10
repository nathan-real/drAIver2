"""Tests du module RL. Lancer depuis la racine du projet :

    uv run python tests/test_rl.py        (ou : uv run pytest tests/test_rl.py)

Ils n'ont besoin ni du jeu ni de la manette : les tests de bout en bout utilisent le
simulateur rl/sim.py. Les tests qui dépendent de model.pth ou de la capture de référence
(settings/) sont ignorés si ces fichiers sont absents.
"""

import dataclasses
import glob
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rl.calibration import Calibration, fit_road_color  # noqa: E402
from rl.config import EnvConfig, PPOConfig, RewardConfig, VisionConfig  # noqa: E402
from rl.env import DrivingEnv, FrameStack, RespawnError, resolve_pedals, to_model_frame  # noqa: E402
from rl.policy import ActorCritic, build_policy, load_policy, save_policy  # noqa: E402
from rl.ppo import PPO, RolloutBuffer  # noqa: E402
from rl.reward import RewardTracker  # noqa: E402
from rl.sim import SimGame, expert_action  # noqa: E402
from rl.trainer import train  # noqa: E402
from rl.vision import RoadAnalyzer, VisionResult  # noqa: E402


class Skip(Exception):
    pass


def reference_screenshot():
    files = sorted(glob.glob(os.path.join(ROOT, "settings", "*142714.png")))
    if not files:
        raise Skip("capture de référence absente")
    image = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
    height, width = image.shape[:2]
    return cv2.cvtColor(image[height - int(width * 9 / 16) :, :], cv2.COLOR_BGRA2BGR)


def make_env(seed=0, calibration=None, env_config=None, game=None):
    game = game or SimGame(seed=seed)
    env = DrivingEnv(game, game, RoadAnalyzer(calibration), RewardTracker(), env_config or EnvConfig(),
                     clock=game.clock, sleep=game.sleep)
    return game, env


def fake_vision(**changes):
    base = dict(road_left=1.0, road_right=1.0, road_score=1.0, road_factor=1.0, off_road=False,
                barrier_ratio=0.0, barrier_contact=False, speed_units=5.0, speed=0.6, flow_pixels=500)
    base.update(changes)
    return VisionResult(**base)


# ---------------------------------------------------------------- transfert du modèle supervisé

def test_actor_starts_identical_to_supervised_model():
    from model import SteeringNet
    from processing import process_frame

    if not os.path.exists("model.pth"):
        raise Skip("model.pth absent")
    supervised = SteeringNet()
    supervised.load_state_dict(torch.load("model.pth", map_location="cpu"))
    supervised.eval()
    policy = build_policy("model.pth", n_stack=4).eval()

    rng = np.random.default_rng(0)
    frame = reference_screenshot()
    current = to_model_frame(frame)
    # Trois images passées aléatoires : l'acteur ne doit PAS en tenir compte au départ
    stack = FrameStack(4)
    stack.reset(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(rng.integers(0, 256, current.shape, dtype=np.uint8))
    stack.push(current)

    with torch.no_grad():
        expected = supervised(torch.from_numpy(process_frame(cv2.resize(frame, (128, 72)))).permute(2, 0, 1)[None]).item()
        mean = policy.mean_action(torch.from_numpy(stack.get())[None])[0]
    assert abs(mean[0].item() - expected) < 1e-6, (mean[0].item(), expected)
    assert abs(mean[1].item() - 0.4) < 1e-5 and abs(mean[2].item() - 0.02) < 1e-5


def test_uint8_round_trip_is_exact():
    from processing import process_frame

    frame = reference_screenshot()
    reference = process_frame(cv2.resize(frame, (128, 72), interpolation=cv2.INTER_LINEAR))
    restored = torch.from_numpy(to_model_frame(frame)).float() / 255.0
    assert np.array_equal(reference, restored.numpy())


def test_policy_save_and_load():
    policy = ActorCritic(n_stack=3)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "p.pth")
        save_policy(policy, path)
        loaded = load_policy(path)
    x = torch.randint(0, 256, (2, 9, 27, 128), dtype=torch.uint8)
    assert torch.allclose(policy.eval().mean_action(x), loaded.mean_action(x))


# ---------------------------------------------------------------- piles d'images

def test_frame_stack_order_and_stride():
    stack = FrameStack(n_stack=3, stride=2)
    frames = [np.full((27, 128, 3), i, np.uint8) for i in range(6)]
    stack.reset(frames[0])
    for frame in frames[1:]:
        stack.push(frame)
    out = stack.get()
    assert out.shape == (9, 27, 128)
    # Du plus ancien au plus récent : images 1, 3, 5
    assert [int(out[i * 3, 0, 0]) for i in range(3)] == [1, 3, 5]


def test_resolve_pedals():
    assert resolve_pedals(0.6, 0.2) == (0.6, 0.0)
    assert resolve_pedals(0.1, 0.5) == (0.0, 0.5)


# ---------------------------------------------------------------- vision

def test_vision_on_reference_screenshot():
    result = RoadAnalyzer().analyze(cv2.resize(reference_screenshot(), (320, 180), interpolation=cv2.INTER_AREA), 0.0)
    assert not result.off_road and result.road_score > 0.9
    assert not result.barrier_contact


def test_vision_detects_leaving_the_road_and_fences_in_sim():
    analyzer = RoadAnalyzer()
    scores = {}
    for offset in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        game = SimGame()
        game.place(s=20, offset=offset, speed=10)
        scores[offset] = analyzer.analyze(game.grab(), 0.0)
    assert not scores[0.0].off_road and not scores[1.0].off_road
    assert scores[3.0].off_road and scores[5.0].off_road
    assert not scores[0.0].barrier_contact
    assert scores[5.0].barrier_contact  # clôture à 1,5 m de la voiture


def test_speed_estimate_increases_with_real_speed():
    analyzer = RoadAnalyzer()
    estimates = []
    speeds = (0, 4, 8, 12, 16)
    for speed in speeds:
        game = SimGame()
        game.place(s=60, speed=speed)
        analyzer.reset()
        values = []
        for _ in range(8):
            game.v, game.x, game.psi = speed, 0.0, 0.0
            game.advance(1 / 15)
            values.append(analyzer.analyze(game.grab(), game.clock()).speed_units)
        estimates.append(np.median(values[2:]))
    assert all(b > a for a, b in zip(estimates, estimates[1:])), estimates
    assert np.corrcoef(speeds, estimates)[0, 1] > 0.99
    assert estimates[0] < 0.2  # À l'arrêt : bruit négligeable


# ---------------------------------------------------------------- récompenses

def test_reward_signs():
    tracker = RewardTracker()
    for _ in range(25):  # On sort de la période de grâce
        tracker.step(fake_vision())
    fast = tracker.step(fake_vision(speed=0.9)).value
    medium = tracker.step(fake_vision(speed=0.5)).value
    slow = tracker.step(fake_vision(speed=0.05)).value
    off = tracker.step(fake_vision(off_road=True, road_score=0.0, road_factor=0.0)).value
    barrier = tracker.step(fake_vision(barrier_contact=True)).value
    assert fast > medium > 0 > slow
    assert off < 0 and barrier < medium


def test_reward_rewards_speed_only_on_the_road():
    tracker = RewardTracker()
    edge = tracker.step(fake_vision(speed=1.0, road_factor=0.0, road_score=0.5)).parts["speed"]
    good = tracker.step(fake_vision(speed=1.0, road_factor=1.0)).parts["speed"]
    assert edge == 0.0 and good > 0.9


def test_reward_episode_endings():
    config = RewardConfig()
    tracker = RewardTracker(config)
    for _ in range(config.offroad_max_frames - 1):
        result = tracker.step(fake_vision(off_road=True, road_factor=0.0, road_score=0.0))
        assert not result.terminated
    result = tracker.step(fake_vision(off_road=True, road_factor=0.0, road_score=0.0))
    assert result.terminated and result.reason == "off_road" and result.parts["terminal"] == -config.offroad_end

    tracker.reset()  # Un événement isolé ne termine pas l'épisode
    tracker.step(fake_vision(off_road=True, road_factor=0.0, road_score=0.0))
    assert not tracker.step(fake_vision()).terminated

    tracker.reset()
    results = [tracker.step(fake_vision(barrier_contact=True)) for _ in range(config.barrier_max_frames)]
    assert results[-1].reason == "barrier"

    tracker.reset()
    results = [tracker.step(fake_vision(speed=0.0)) for _ in range(config.grace_frames + config.stuck_frames)]
    assert results[-1].reason == "stuck"
    assert not any(r.reason for r in results[: config.grace_frames])  # Pas de verdict pendant la grâce


# ---------------------------------------------------------------- environnement

def test_env_expert_drives_a_full_episode_without_termination():
    game, env = make_env(calibration=Calibration(speed_ref=8.0), env_config=EnvConfig(max_episode_steps=250))
    obs = env.reset()
    assert obs.shape == (12, 27, 128) and obs.dtype == np.uint8
    total, truncated, terminated = 0.0, False, False
    for _ in range(250):
        obs, reward, terminated, truncated, info = env.step(expert_action(game, 14.0))
        total += reward
        if terminated or truncated:
            break
    assert truncated and not terminated, info
    assert total / 250 > 0.3


def test_env_reset_recovers_after_leaving_the_road():
    game, env = make_env()
    env.reset()
    game.place(s=game.s, offset=6.0, heading=0.5, speed=8)  # Voiture dans l'herbe
    obs = env.reset()
    assert abs(game.x) < 0.1 and game.respawn_count >= 2
    assert obs.shape == (12, 27, 128)


def test_env_raises_when_respawn_never_works():
    class BrokenRespawn(SimGame):
        def respawn(self):
            self.respawn_count += 1  # Ne fait rien

    game = BrokenRespawn()
    game.place(s=10, offset=6.0)
    _, env = make_env(game=game)
    try:
        env.reset()
    except RespawnError:
        assert game.respawn_count == EnvConfig().respawn_retries
        return
    raise AssertionError("RespawnError attendue")


# ---------------------------------------------------------------- PPO

def test_gae_matches_reference_computation():
    buffer = RolloutBuffer(5, (1,), 1)
    rewards, values, dones = [1.0, 0.5, -1.0, 2.0, 0.3], [0.2, 0.4, 0.1, 0.6, 0.5], [0, 0, 1, 0, 0]
    for r, v, d in zip(rewards, values, dones):
        buffer.add(np.zeros(1, np.uint8), np.zeros(1), 0.0, v, r, d)
    gamma, lam, last_value = 0.9, 0.8, 0.7
    buffer.compute_advantages(last_value, gamma, lam)

    expected = np.zeros(5)
    for t in range(5):  # Définition directe : somme des deltas pondérés, coupée à la fin d'épisode
        total, weight = 0.0, 1.0
        for k in range(t, 5):
            next_value = last_value if k == 4 else values[k + 1]
            delta = rewards[k] + gamma * next_value * (1 - dones[k]) - values[k]
            total += weight * delta
            if dones[k]:
                break
            weight *= gamma * lam
        expected[t] = total
    assert np.allclose(buffer.advantages, expected, atol=1e-5)
    assert np.allclose(buffer.returns, expected + np.array(values), atol=1e-5)


class ToyPolicy(torch.nn.Module):
    """Politique minuscule pour tester PPO seul : trouver a = cible, où la cible est lue dans l'observation."""

    ACTION_DIM = 1

    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        self.critic = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
        self.log_std = torch.nn.Parameter(torch.tensor([np.log(0.3)], dtype=torch.float32))

    def _x(self, obs):
        return obs.float() / 127.5 - 1.0

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(self._x(obs)), self.log_std.exp())

    def act(self, obs):
        with torch.no_grad():
            dist = self.distribution(obs)
            raw = dist.sample()
            return raw, dist.log_prob(raw).sum(-1), self.value(obs)

    def evaluate(self, obs, raw):
        dist = self.distribution(obs)
        return dist.log_prob(raw).sum(-1), dist.entropy().sum(-1), self.value(obs)

    def value(self, obs):
        return self.critic(self._x(obs)).squeeze(-1)

    def actor_parameters(self):
        return list(self.actor.parameters()) + [self.log_std]

    def critic_parameters(self):
        return list(self.critic.parameters())


def test_ppo_learns_a_simple_task():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    policy = ToyPolicy()
    config = dataclasses.replace(PPOConfig(), minibatch_size=128, epochs=6, actor_lr=3e-3, critic_lr=3e-3, gamma=0.0)
    ppo = PPO(policy, config)

    def collect_batch(n=512):
        buffer = RolloutBuffer(n, (1,), 1)
        errors = []
        for _ in range(n):
            obs = rng.integers(0, 256, (1,), dtype=np.uint8)
            raw, log_prob, value = policy.act(torch.from_numpy(obs)[None])
            target = obs[0] / 127.5 - 1.0
            reward = -float((raw.item() - target) ** 2)
            errors.append(-reward)
            buffer.add(obs, raw[0].numpy(), log_prob.item(), value.item(), reward, True)
        buffer.compute_advantages(0.0, config.gamma, config.gae_lambda)
        return buffer, float(np.mean(errors))

    first_error = None
    for _ in range(60):
        buffer, error = collect_batch()
        first_error = first_error if first_error is not None else error
        ppo.update(buffer)
    _, final_error = collect_batch(2048)
    assert first_error > 0.3 and final_error < 0.05, (first_error, final_error)


def test_critic_warmup_leaves_actor_untouched():
    torch.manual_seed(0)
    policy = ActorCritic(n_stack=2)
    config = dataclasses.replace(PPOConfig(), minibatch_size=16, epochs=1)
    ppo = PPO(policy, config)
    buffer = RolloutBuffer(32, (6, 27, 128), 3)
    rng = np.random.default_rng(0)
    for _ in range(32):
        obs = rng.integers(0, 256, (6, 27, 128), dtype=np.uint8)
        raw, log_prob, value = policy.act(torch.from_numpy(obs)[None])
        buffer.add(obs, raw[0].numpy(), log_prob.item(), value.item(), float(rng.normal()), False)
    buffer.compute_advantages(0.0, 0.99, 0.95)

    actor_before = [p.detach().clone() for p in policy.actor_parameters()]
    critic_before = [p.detach().clone() for p in policy.critic_parameters()]
    ppo.update(buffer, actor_enabled=False)
    assert all(torch.equal(a, b) for a, b in zip(actor_before, policy.actor_parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(critic_before, policy.critic_parameters()))
    ppo.update(buffer, actor_enabled=True)
    assert not all(torch.equal(a, b) for a, b in zip(actor_before, policy.actor_parameters()))


# ---------------------------------------------------------------- entraînement complet (simulateur)

def test_training_loop_runs_and_saves_in_simulator():
    torch.manual_seed(0)
    game, env = make_env(seed=2)
    config = dataclasses.replace(PPOConfig(), rollout_steps=96, minibatch_size=48, epochs=1, critic_warmup_updates=1)
    policy = build_policy("model.pth" if os.path.exists("model.pth") else None, config, n_stack=4)
    steering_head_before = policy.actor_head[5].weight.detach().clone()
    with tempfile.TemporaryDirectory() as folder:
        rows = train(env, policy, config, run_dir=folder, best_model_path=os.path.join(folder, "best.pth"),
                     n_updates=2, log=lambda *args: None)
        files = set(os.listdir(folder))
        assert {"log.csv", "latest.pt", "progress.png", "best.pth"} <= files, files
        assert len(rows) == 2 and rows[0]["actor_trained"] == 0 and rows[1]["actor_trained"] == 1
        assert all(np.isfinite(r["value_loss"]) and np.isfinite(r["policy_loss"]) for r in rows)
        reloaded = load_policy(os.path.join(folder, "best.pth"))
        assert reloaded.n_stack == 4
    assert not torch.equal(steering_head_before, policy.actor_head[5].weight)  # L'acteur a bien appris à la maj 2


# ---------------------------------------------------------------- calibration

def test_road_color_calibration_on_reference_screenshot():
    frame = cv2.resize(reference_screenshot(), (320, 180), interpolation=cv2.INTER_AREA)
    fitted = fit_road_color([frame], VisionConfig())
    assert abs(fitted["road_a"] - 129) < 3 and abs(fitted["road_b"] - 136) < 3, fitted


def test_calibration_file_round_trip():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "c.json")
        Calibration(road_a=120.5, speed_ref=12.0, calibrated=True).save(path)
        loaded = Calibration.load(path)
        assert loaded.road_a == 120.5 and loaded.speed_ref == 12.0 and loaded.calibrated
        assert Calibration.load(os.path.join(folder, "absent.json")).calibrated is False


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"OK       {name}")
        except Skip as reason:
            print(f"IGNORÉ   {name} ({reason})")
        except Exception as error:  # noqa: BLE001
            failed += 1
            print(f"ÉCHEC    {name}: {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passés" if not failed else f"\n{failed} test(s) en échec")
    sys.exit(1 if failed else 0)
