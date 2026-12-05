"""Unit and integration tests for fixed-deck (fixed-match) training and evaluation.

Run with: pytest tests/test_fixed_decks.py tests/test_resume.py tests/test_rewards.py -v
"""
from collections import Counter
from functools import partial
import os
import shutil

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

import gym_locm
from gym_locm import agents
from gym_locm.agents import RLBattleAgent
from gym_locm.envs.battle import LOCMBattleSingleEnv
from gym_locm.experiments.papers.dissertation import train as train_module
from gym_locm.toolbox import trainer_battle
from gym_locm.toolbox.networks import build_network
from gym_locm.toolbox.trainer_battle import Evaluator, FixedAdversary

CONF_DIR = os.path.join(os.path.dirname(train_module.__file__), "conf")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(gym_locm.__file__), ".."))


def _make_single_env(seed, **kwargs):
    return LOCMBattleSingleEnv(
        battle_agent=agents.GreedyBattleAgent(),
        deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=seed,
        **kwargs,
    )


@pytest.mark.parametrize("d", [1, 4, 16])
@pytest.mark.parametrize("shuffle", [False, True])
def test_paired_schedule_no_seat_locking(d, shuffle):
    """Every match seed must appear equally often as 1st and 2nd player even for even D."""
    deck_seeds = [1000 + k for k in range(d)]
    env = _make_single_env(
        seed=deck_seeds,
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=shuffle,
        schedule_seed=12345,
    )

    seen_pairs = []
    for _ in range(4 * d):
        env.reset()
        seen_pairs.append((env._seed, env.play_first))

    counts = Counter(seen_pairs)
    assert len(counts) == 2 * d
    for s in deck_seeds:
        assert counts[(s, True)] == 2
        assert counts[(s, False)] == 2

    if not shuffle:
        expected_epoch = [(s, pf) for s in deck_seeds for pf in (True, False)]
        assert seen_pairs[: 2 * d] == expected_epoch
        assert seen_pairs[2 * d :] == expected_epoch


def test_fast_forward_schedule_matches_stepping():
    deck_seeds = [500, 501, 502, 503]
    env_a = _make_single_env(
        seed=deck_seeds,
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=777,
    )
    env_b = _make_single_env(
        seed=deck_seeds,
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=777,
    )

    for _ in range(11):
        env_a.reset()
    env_b.fast_forward_schedule(11)

    seq_a = []
    seq_b = []
    for _ in range(12):
        env_a.reset()
        env_b.reset()
        seq_a.append((env_a._seed, env_a.play_first))
        seq_b.append((env_b._seed, env_b.play_first))

    assert seq_a == seq_b


def test_sb3_ppo_does_not_overwrite_fixed_seed_list():
    """SB3 BaseAlgorithm.set_random_seed calls env.seed(int); verify fixed seed_list survives."""
    deck_seeds = [2000, 2001, 2002, 2003]
    recorded = []

    class TrackingEnv(LOCMBattleSingleEnv):
        def reset(self, *, seed=None, options=None):
            obs, info = super().reset(seed=seed, options=options)
            recorded.append((self._seed, self.play_first))
            return obs, info

    def make_env():
        return TrackingEnv(
            battle_agent=agents.GreedyBattleAgent(),
            deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
            reward_functions=["win-loss"],
            reward_weights=[1.0],
            use_average_deck=True,
            version="1.5",
            dict_observations=True,
            seed=deck_seeds,
            play_first=False,
            alternate_roles=True,
            paired_seed_schedule=True,
            shuffle_seed_pairs=True,
            schedule_seed=999,
        )

    vec_env = DummyVecEnv([make_env])
    model = build_network(
        vec_env,
        seed=42,
        feature_extractor="simple",
        actor_critic="simple",
        neurons=32,
        layers=1,
        activation="relu",
        n_steps=128,
        nminibatches=128,
        noptepochs=1,
        cliprange=0.2,
        vf_coef=1.0,
        ent_coef=0.005,
        learning_rate=1e-3,
        compile_model=False,
    )
    model.learn(total_timesteps=256)
    vec_env.close()

    assert len(recorded) >= 4
    assert all(s in deck_seeds for s, _ in recorded)
    assert any(pf is True for _, pf in recorded)
    assert any(pf is False for _, pf in recorded)


def test_default_env_behavior_unchanged():
    """Without paired_seed_schedule, int seeds still increment and alternate roles as before."""
    env = _make_single_env(seed=100, play_first=False, alternate_roles=True)
    seen = []
    for _ in range(4):
        env.reset()
        seen.append((env._seed, env.play_first))
    assert seen == [(101, True), (102, False), (103, True), (104, False)]


class _DeterministicMaskAgent(RLBattleAgent):
    """Minimal deterministic RLAgent returning integer actions for Evaluator tests."""

    def __init__(self):
        super().__init__(model=None, deterministic=True)

    def act(self, state, episode_start=None, action_masks=None):
        masks = state["action_mask"]
        return np.array(
            [int(np.flatnonzero(m)[-1]) if np.any(m) else 0 for m in masks],
            dtype=np.int64,
        )


def test_evaluator_paired_seed_list_covers_all_pairs():
    """Evaluator with seed_list evaluates exact 2*len(seed_list) paired episodes."""
    deck_seeds = [300, 301, 302, 303]
    env_params = dict(
        battle_agent=agents.GreedyBattleAgent(),
        deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    ev = Evaluator(
        "battle",
        env_params,
        episodes=2 * len(deck_seeds),
        seed=None,
        num_envs=1,
        seed_list=deck_seeds,
        panel_name="eval_train_decks_vs_GreedyBattleAgent",
    )
    try:
        agent = _DeterministicMaskAgent()
        res1 = ev.run(agent, play_first=False, alternate_roles=True)
        res2 = ev.run(agent, play_first=False, alternate_roles=True)
        # Deterministic agent on deterministic paired schedule gives identical results across runs
        assert res1["win_rate"] == res2["win_rate"]
        assert res1["win_rate_1p"] == res2["win_rate_1p"]
        assert res1["win_rate_2p"] == res2["win_rate_2p"]
        assert ev.panel_name == "eval_train_decks_vs_GreedyBattleAgent"
    finally:
        ev.close()


class _FakeWandbRun:
    def __init__(self, group):
        self.group = group
        self.logged = []
        self.config = self

    def log(self, info):
        self.logged.append(dict(info))

    def update(self, *args, **kwargs):
        pass


class _NoOpCallback(BaseCallback):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def _on_step(self) -> bool:
        return True


def test_hydra_sweep_interpolation_and_dual_eval_smoke(monkeypatch):
    """Test Hydra sweep interpolation, 3-panel W&B logging, fixed-deck confinement, and resume."""
    rel = "gym_locm/experiments/papers/dissertation/runs/ZA-EN-D4_26694059"
    full = os.path.join(REPO_ROOT, rel)
    shutil.rmtree(full, ignore_errors=True)

    # Use fast OSL opponent for smoke test so pytest finishes quickly
    logged_panels = []
    train_seeds_seen = []

    monkeypatch.setattr(trainer_battle, "WandbCallback", _NoOpCallback)
    orig_init = FixedAdversary.__init__

    def spying_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        # Attach a fake wandb_run so we verify the 3 distinct panel names logged
        self.wandb_run = _FakeWandbRun(group="ZA-EN-D4")
        raw_env = self.env.envs[0]
        orig_reset = raw_env.reset

        def tracked_reset(*a, **kw):
            out = orig_reset(*a, **kw)
            train_seeds_seen.append((raw_env._seed, raw_env.play_first))
            return out

        raw_env.reset = tracked_reset
        logged_panels.append(self.wandb_run)

    monkeypatch.setattr(FixedAdversary, "__init__", spying_init)

    try:
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONF_DIR, version_base="1.2"):
            cfg = compose(
                config_name="config",
                overrides=[
                    "model=zone_attn",
                    "model.actor_critic=enumerated",
                    "adversary=fixed",
                    "adversary.battle_agent=osl",
                    "seed=26694059",
                    "num_decks=4",
                    "train_episodes=12",
                    "num_evals=2",
                    "eval_episodes=4",
                    "n_steps=128",
                    "learning_rate=0.0005",
                    "no_tracking=true",
                    "wandb_group=ZA-EN-D${num_decks}",
                    "path=gym_locm/experiments/papers/dissertation/runs/${wandb_group}_${seed}",
                ],
            )
            assert cfg.wandb_group == "ZA-EN-D4"
            assert cfg.path == rel
            train_module.main.__wrapped__(cfg)

        # Verify every training episode stayed within the 4-deck pool
        expected_pool = {26694059 + k for k in range(4)}
        assert len(train_seeds_seen) >= 12
        assert all(s in expected_pool for s, _ in train_seeds_seen)

        # Verify all 3 W&B eval panels were logged separately
        all_keys = {k for entry in logged_panels[0].logged for k in entry.keys()}
        assert "eval_vs_GreedyBattleAgent/win_rate" in all_keys
        assert "eval_vs_ByteRL/win_rate" in all_keys
        assert "eval_train_decks_vs_GreedyBattleAgent/win_rate" in all_keys

        # Verify checkpoints were saved in the interpolated path
        saved = sorted(int(f[:-4]) for f in os.listdir(full) if f.endswith(".zip"))
        assert saved == [0, 6, 12]
    finally:
        shutil.rmtree(full, ignore_errors=True)


def test_train_decks_evaluator_isolates_battle_agent_state():
    """eval_train_decks evaluator must not share or mutate training env's battle_agent state."""
    rel = "gym_locm/experiments/papers/dissertation/runs/_test_isolated_eval"
    full = os.path.join(REPO_ROOT, rel)
    shutil.rmtree(full, ignore_errors=True)

    deck_agent = agents.ByteRL()
    opp_agent = agents.ByteRL()
    env_params = dict(
        battle_agent=opp_agent,
        deck_building_agents=(deck_agent, deck_agent),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    model_builder = partial(
        build_network,
        feature_extractor="simple",
        actor_critic="simple",
    )
    model_params = dict(
        neurons=32,
        layers=1,
        activation="relu",
        n_steps=64,
        nminibatches=64,
        noptepochs=1,
        cliprange=0.2,
        vf_coef=1.0,
        ent_coef=0.005,
        learning_rate=1e-3,
        compile_model=False,
    )

    trainer = None
    try:
        trainer = FixedAdversary(
            task="battle",
            model_builder=model_builder,
            model_params=model_params,
            env_params=env_params,
            eval_env_params=[],
            train_episodes=10,
            eval_episodes=4,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
            wandb_run=None,
            num_decks=4,
        )

        train_env = trainer.env.envs[0]
        train_eval = trainer.evaluators[-1]
        eval_env = train_eval.env.envs[0]

        assert train_env.battle_agent is not eval_env.battle_agent
        assert train_env.battle_agent.agent is not eval_env.battle_agent.agent

        # Reset training env until playing second so opp_agent plays Turn 1 and populates state
        while True:
            train_env.reset()
            if not train_env.play_first:
                break

        hs_before = train_env.battle_agent.agent._bt_hs_new.copy()
        intf_before = train_env.battle_agent.agent.intf
        card_set_before = intf_before.card_set.copy()

        train_eval.run(_DeterministicMaskAgent(), play_first=False, alternate_roles=True)

        assert train_env.battle_agent.agent.intf is intf_before
        assert np.array_equal(train_env.battle_agent.agent.intf.card_set, card_set_before)
        assert np.array_equal(train_env.battle_agent.agent._bt_hs_new, hs_before)
    finally:
        if trainer is not None:
            trainer.env.close()
            for ev in trainer.evaluators:
                ev.close()
        shutil.rmtree(full, ignore_errors=True)
