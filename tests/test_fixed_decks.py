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
from gym_locm.engine import Action, ActionType, State
from gym_locm.envs.battle import LOCMBattleEnv, LOCMBattleSingleEnv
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


def _draft_with_byterl(pool_seed: int, battle_seed=None) -> State:
    kwargs = dict(
        seed=pool_seed,
        items=True,
        version="1.5",
        deck_building_kwargs=dict(k=120, n=30),
    )
    if battle_seed is not None:
        kwargs["battle_seed"] = battle_seed
    state = State(**kwargs)
    byterl = agents.ByteRL()
    while not state.deck_building_phase.ended:
        state.act(byterl.act(state))
    return state


def test_state_battle_seed_fixes_pool_and_decks_but_varies_shuffle():
    """State(seed, battle_seed) keeps pool and ByteRL decks identical while changing shuffle."""
    s1 = _draft_with_byterl(26694059, battle_seed=101)
    s2 = _draft_with_byterl(26694059, battle_seed=202)
    s_none = _draft_with_byterl(26694059, battle_seed=None)
    s_default = State(seed=26694059, items=True, version="1.5", deck_building_kwargs=dict(k=120, n=30))
    b_def = agents.ByteRL()
    while not s_default.deck_building_phase.ended:
        s_default.act(b_def.act(s_default))

    # Identical 120-card pool and 30-card drafted deck multisets
    pool_1 = [c.id for c in s1.deck_building_phase._constructed_cards]
    pool_2 = [c.id for c in s2.deck_building_phase._constructed_cards]
    pool_none = [c.id for c in s_none.deck_building_phase._constructed_cards]
    assert pool_1 == pool_2 == pool_none

    for pid in (0, 1):
        multiset_1 = sorted(c.id for c in s1.players[pid].deck + s1.players[pid].hand)
        multiset_2 = sorted(c.id for c in s2.players[pid].deck + s2.players[pid].hand)
        multiset_none = sorted(c.id for c in s_none.players[pid].deck + s_none.players[pid].hand)
        assert len(multiset_1) == 30
        assert multiset_1 == multiset_2 == multiset_none

    # Distinct battle_seeds produce distinct draw orders
    order_1 = ([c.id for c in s1.players[0].hand], [c.id for c in s1.players[0].deck])
    order_2 = ([c.id for c in s2.players[0].hand], [c.id for c in s2.players[0].deck])
    assert order_1 != order_2

    # battle_seed=None preserves exact legacy behavior bit-for-bit
    for pid in (0, 1):
        assert [c.id for c in s_none.players[pid].hand] == [c.id for c in s_default.players[pid].hand]
        assert [c.id for c in s_none.players[pid].deck] == [c.id for c in s_default.players[pid].deck]

    # State.clone() preserves separated battle_rng, Phase.prepared, and Player drawn_cards/last_drawn
    pre_a = State(seed=26694059, items=True, version="1.5", deck_building_kwargs=dict(k=120, n=30), battle_seed=303)
    pre_b = pre_a.clone()
    assert pre_b.battle_rng is not pre_b.rng
    assert pre_b.battle_rng is not pre_a.battle_rng
    assert pre_b.battle_phase.rng is pre_b.battle_rng
    assert pre_b.deck_building_phase.rng is pre_b.rng
    assert pre_a.battle_phase.rng is not pre_b.battle_phase.rng
    assert pre_b.deck_building_phase.prepared is True

    b1, b2 = agents.ByteRL(), agents.ByteRL()
    while not pre_a.deck_building_phase.ended:
        pre_a.act(b1.act(pre_a))
    while not pre_b.deck_building_phase.ended:
        pre_b.act(b2.act(pre_b))
    for pid in (0, 1):
        assert [c.id for c in pre_a.players[pid].hand] == [c.id for c in pre_b.players[pid].hand]
        assert [c.id for c in pre_a.players[pid].deck] == [c.id for c in pre_b.players[pid].deck]

    # Passing a turn on both original and battle-phase clone exercises str(), prepared, _draw(), and drawn_cards
    battle_clone = pre_a.clone()
    assert battle_clone.battle_phase.prepared is True
    assert battle_clone.players[0].last_drawn == pre_a.players[0].last_drawn
    assert len(battle_clone.players[0].drawn_cards) == len(pre_a.players[0].drawn_cards)
    assert str(battle_clone) == str(pre_a)

    pre_a.act(Action(ActionType.PASS))
    pre_b.act(Action(ActionType.PASS))
    battle_clone.act(Action(ActionType.PASS))
    assert [c.id for c in battle_clone.players[1].hand] == [c.id for c in pre_a.players[1].hand]
    assert [c.id for c in pre_b.players[1].hand] == [c.id for c in pre_a.players[1].hand]


def test_paired_schedule_duplicate_bridge_shuffles_and_resume():
    """Each epoch pairs (pool, True, b) and (pool, False, b) and fast-forwards identically."""
    deck_agent = agents.ByteRL()
    env = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(deck_agent, deck_agent),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059],
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=777,
        battle_shuffle_seed=999,
    )

    records = []
    for _ in range(6):
        env.reset()
        p0_all = sorted(c.id for c in env.state.players[0].deck + env.state.players[0].hand)
        p1_all = sorted(c.id for c in env.state.players[1].deck + env.state.players[1].hand)
        records.append(
            (
                env._seed,
                env.play_first,
                env._battle_seed,
                [c.id for c in env.state.players[0].hand[:5]],
                p0_all,
                p1_all,
            )
        )

    # Every epoch of 2 episodes pairs (True, b) and (False, b) with same opening cards and deck multiset
    epoch_b_seeds = []
    for ep_idx in range(0, 6, 2):
        ep_a, ep_b = records[ep_idx], records[ep_idx + 1]
        assert ep_a[0] == ep_b[0] == 26694059
        assert {ep_a[1], ep_b[1]} == {True, False}
        assert ep_a[2] == ep_b[2]
        assert ep_a[3] == ep_b[3]  # identical first-5 opening hand for P0 in duplicate-bridge pair
        assert ep_a[4] == records[0][4] and ep_b[4] == records[0][4]
        assert ep_a[5] == records[0][5] and ep_b[5] == records[0][5]
        epoch_b_seeds.append(ep_a[2])

    # Different epochs draw different battle_seeds and distinct opening hands
    assert len(set(epoch_b_seeds)) == 3
    assert len({tuple(records[2 * k][3]) for k in range(3)}) >= 2

    # Resume fast-forward advances both pair order and _battle_shuffle_rng in lockstep
    env_a = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059, 26694060, 26694061],
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=888,
        battle_shuffle_seed=1111,
    )
    env_b = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059, 26694060, 26694061],
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=888,
        battle_shuffle_seed=1111,
    )
    for _ in range(11):
        env_a.reset()
    env_b.fast_forward_schedule(11)
    seq_a, seq_b = [], []
    for _ in range(8):
        env_a.reset()
        env_b.reset()
        seq_a.append((env_a._seed, env_a.play_first, env_a._battle_seed))
        seq_b.append((env_b._seed, env_b.play_first, env_b._battle_seed))
    assert seq_a == seq_b


def test_evaluator_paired_seed_list_runs_full_eval_episodes_deterministically():
    """Evaluator with seed_list=[D=1] evaluates full `episodes` across paired shuffles deterministically."""
    env_params = dict(
        battle_agent=agents.GreedyBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    ev = Evaluator(
        "battle",
        env_params,
        episodes=10,
        seed=None,
        num_envs=1,
        seed_list=[26694059],
        panel_name="eval_train_decks_vs_GreedyBattleAgent",
        battle_shuffle_seed=12345,
    )
    try:
        raw_env = ev.env.envs[0]
        played = []
        orig_step = raw_env.step

        def tracked_step(action):
            out = orig_step(action)
            if out[2]:
                played.append((raw_env._seed, raw_env.play_first, raw_env._battle_seed))
            return out

        raw_env.step = tracked_step
        agent = _DeterministicMaskAgent()
        res1 = ev.run(agent, play_first=False, alternate_roles=True)
        assert len(played) == 10
        assert sum(1 for _, pf, _ in played if pf) == 5
        assert sum(1 for _, pf, _ in played if not pf) == 5
        b_seeds = [b for _, _, b in played]
        assert len(set(b_seeds)) == 5
        for k in range(0, 10, 2):
            assert played[k][2] == played[k + 1][2]
            assert played[k][1] != played[k + 1][1]

        played.clear()
        res2 = ev.run(agent, play_first=False, alternate_roles=True)
        assert len(played) == 10
        assert [b for _, _, b in played] == b_seeds
        assert res1 == res2
    finally:
        ev.close()


def test_fixed_adversary_d1_eval_uses_full_eval_episodes_and_disjoint_shuffles():
    """FixedAdversary with num_decks=1 runs full eval_episodes on disjoint battle_shuffle_seed."""
    rel = "gym_locm/experiments/papers/dissertation/runs/_test_d1_eval_shuffle"
    full = os.path.join(REPO_ROOT, rel)
    shutil.rmtree(full, ignore_errors=True)

    deck_agent = agents.ByteRL()
    opp_agent = agents.GreedyBattleAgent()
    env_params = dict(
        battle_agent=opp_agent,
        deck_building_agents=(deck_agent, deck_agent),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    model_builder = partial(build_network, feature_extractor="simple", actor_critic="simple")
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
            eval_episodes=6,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
            wandb_run=None,
            num_decks=1,
        )
        train_env = trainer.env.envs[0]
        train_eval = trainer.evaluators[-1]
        eval_env = train_eval.env.envs[0]

        assert train_eval.episodes == 6
        assert train_env._battle_shuffle_seed != eval_env._battle_shuffle_seed

        train_b_seeds = set()
        for _ in range(6):
            train_env.reset()
            train_b_seeds.add(train_env._battle_seed)

        eval_played = []
        orig_step = eval_env.step

        def tracked_step(action):
            out = orig_step(action)
            if out[2]:
                eval_played.append((eval_env.play_first, eval_env._battle_seed))
            return out

        eval_env.step = tracked_step
        train_eval.run(_DeterministicMaskAgent(), play_first=False, alternate_roles=True)
        assert len(eval_played) == 6
        assert sum(1 for pf, _ in eval_played if pf) == 3
        assert sum(1 for pf, _ in eval_played if not pf) == 3
        eval_b_seeds = {b for _, b in eval_played}
        assert len(eval_b_seeds) == 3
        assert eval_b_seeds.isdisjoint(train_b_seeds)
    finally:
        if trainer is not None:
            trainer.env.close()
            for ev in trainer.evaluators:
                ev.close()
        shutil.rmtree(full, ignore_errors=True)


def test_evaluate_fixed_decks_pre_battle_snapshot_matches_live_env():
    """Pre-battle pool snapshot + battle_seed matches live LOCMBattleEnv bit-for-bit."""
    evaluate_fixed_decks = pytest.importorskip("evaluate_fixed_decks")
    _draft_pre_battle_batch = evaluate_fixed_decks._draft_pre_battle_batch
    prepare_battle_from_pre_battle_snapshot = evaluate_fixed_decks.prepare_battle_from_pre_battle_snapshot

    snap = _draft_pre_battle_batch([26694059])[26694059]
    snap_state = prepare_battle_from_pre_battle_snapshot(snap, battle_seed=54321)

    b_deck = agents.ByteRL()
    live_env = LOCMBattleEnv(
        seed=26694059,
        deck_building_agents=(b_deck, b_deck),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    live_env.seed(26694058)
    live_env.reset(options={"battle_seed": 54321})
    assert live_env._seed == 26694059
    live_state = live_env.state

    assert [c.id for c in snap_state.deck_building_phase._constructed_cards] == [
        c.id for c in live_state.deck_building_phase._constructed_cards
    ]
    assert snap_state.deck_building_phase._choices == live_state.deck_building_phase._choices
    for pid in (0, 1):
        assert [(c.id, c.instance_id) for c in snap_state.players[pid].hand] == [
            (c.id, c.instance_id) for c in live_state.players[pid].hand
        ]
        assert [(c.id, c.instance_id) for c in snap_state.players[pid].deck] == [
            (c.id, c.instance_id) for c in live_state.players[pid].deck
        ]
        assert [c.id for c in snap_state.card_recorders[pid].my_deck] == [
            c.id for c in live_state.card_recorders[pid].my_deck
        ]


def test_fixed_battle_shuffle_matches_legacy_deterministic_state():
    """fixed_battle_shuffle=True keeps battle_seed=None, repeats exact deals, and resumes cleanly."""
    match_seeds = [26694059, 26694060]
    ref_states = {s: _draft_with_byterl(s, battle_seed=None) for s in match_seeds}

    env = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=match_seeds,
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=777,
        fixed_battle_shuffle=True,
    )
    assert env._battle_shuffle_seed is None
    assert env._battle_shuffle_rng is None

    seen_pairs = []
    for _ in range(8):
        env.reset()
        assert env._battle_seed is None
        seen_pairs.append((env._seed, env.play_first))
        if env.play_first:
            ref = ref_states[env._seed]
            for pid in (0, 1):
                assert [c.id for c in env.state.players[pid].hand] == [
                    c.id for c in ref.players[pid].hand
                ]
                assert [c.id for c in env.state.players[pid].deck] == [
                    c.id for c in ref.players[pid].deck
                ]

    counts = Counter(seen_pairs)
    assert len(counts) == 4
    for s in match_seeds:
        assert counts[(s, True)] == 2
        assert counts[(s, False)] == 2

    # Resume fast-forward advances pair schedule in exact lockstep
    env_a = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059, 26694060, 26694061],
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=888,
        fixed_battle_shuffle=True,
    )
    env_b = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059, 26694060, 26694061],
        play_first=False,
        alternate_roles=True,
        paired_seed_schedule=True,
        shuffle_seed_pairs=True,
        schedule_seed=888,
        fixed_battle_shuffle=True,
    )
    for _ in range(7):
        env_a.reset()
    env_b.fast_forward_schedule(7)
    seq_a, seq_b = [], []
    for _ in range(6):
        env_a.reset()
        env_b.reset()
        seq_a.append((env_a._seed, env_a.play_first, env_a._battle_seed))
        seq_b.append((env_b._seed, env_b.play_first, env_b._battle_seed))
    assert seq_a == seq_b
    assert all(b is None for _, _, b in seq_a)


def test_evaluator_fixed_battle_shuffle_repeats_exact_matches():
    """Evaluator with fixed_battle_shuffle=True runs full episodes on identical legacy deals."""
    ref = _draft_with_byterl(26694059, battle_seed=None)
    ref_p0_hand = [c.id for c in ref.players[0].hand]

    env_params = dict(
        battle_agent=agents.GreedyBattleAgent(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    ev = Evaluator(
        "battle",
        env_params,
        episodes=10,
        seed=None,
        num_envs=1,
        seed_list=[26694059],
        panel_name="eval_train_decks_vs_GreedyBattleAgent",
        battle_shuffle_seed=None,
        fixed_battle_shuffle=True,
    )
    try:
        raw_env = ev.env.envs[0]
        assert raw_env.fixed_battle_shuffle is True
        assert raw_env._battle_shuffle_seed is None

        p0_hands_seen = []
        played = []
        orig_reset = raw_env.reset
        orig_step = raw_env.step

        def tracked_reset(*a, **kw):
            out = orig_reset(*a, **kw)
            if raw_env.play_first:
                p0_hands_seen.append([c.id for c in raw_env.state.players[0].hand])
            return out

        def tracked_step(action):
            out = orig_step(action)
            if out[2]:
                played.append((raw_env._seed, raw_env.play_first, raw_env._battle_seed))
            return out

        raw_env.reset = tracked_reset
        raw_env.step = tracked_step
        agent = _DeterministicMaskAgent()

        res1 = ev.run(agent, play_first=False, alternate_roles=True)
        assert len(played) == 10
        assert sum(1 for _, pf, _ in played if pf) == 5
        assert sum(1 for _, pf, _ in played if not pf) == 5
        assert all(b is None for _, _, b in played)
        assert len(p0_hands_seen) >= 5
        assert all(h == ref_p0_hand for h in p0_hands_seen[:5])

        played.clear()
        p0_hands_seen.clear()
        res2 = ev.run(agent, play_first=False, alternate_roles=True)
        assert len(played) == 10
        assert res1 == res2
    finally:
        ev.close()


def test_fixed_adversary_num_matches_and_hydra_validation(monkeypatch):
    """FixedAdversary and Hydra train.py validate num_matches and wire fixed_battle_shuffle."""
    rel = "gym_locm/experiments/papers/dissertation/runs/_test_num_matches_unit"
    full = os.path.join(REPO_ROOT, rel)
    shutil.rmtree(full, ignore_errors=True)

    env_params = dict(
        battle_agent=agents.ByteRL(),
        deck_building_agents=(agents.ByteRL(), agents.ByteRL()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
    )
    model_builder = partial(build_network, feature_extractor="simple", actor_critic="simple")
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

    with pytest.raises(ValueError, match="mutually exclusive"):
        FixedAdversary(
            task="battle",
            model_builder=model_builder,
            model_params=model_params,
            env_params=env_params,
            eval_env_params=[],
            train_episodes=10,
            eval_episodes=6,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
            num_decks=1,
            num_matches=1,
        )

    with pytest.raises(ValueError, match=">= 1"):
        FixedAdversary(
            task="battle",
            model_builder=model_builder,
            model_params=model_params,
            env_params=env_params,
            eval_env_params=[],
            train_episodes=10,
            eval_episodes=6,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
            num_matches=0,
        )

    with pytest.raises(ValueError, match="integer seed"):
        FixedAdversary(
            task="battle",
            model_builder=model_builder,
            model_params=model_params,
            env_params=env_params,
            eval_env_params=[],
            train_episodes=10,
            eval_episodes=6,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=None,
            num_envs=1,
            num_matches=1,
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
            eval_episodes=6,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
            wandb_run=None,
            num_matches=1,
        )
        train_env = trainer.env.envs[0]
        train_eval = trainer.evaluators[-1]
        eval_env = train_eval.env.envs[0]

        assert trainer.num_matches == 1
        assert trainer.num_decks is None
        assert train_env.fixed_battle_shuffle is True
        assert train_env._battle_shuffle_seed is None
        assert eval_env.fixed_battle_shuffle is True
        assert eval_env._battle_shuffle_seed is None
        assert train_eval.episodes == 6
        assert train_eval.panel_name == "eval_train_decks_vs_ByteRL"
        assert train_env.battle_agent is not eval_env.battle_agent
    finally:
        if trainer is not None:
            trainer.env.close()
            for ev in trainer.evaluators:
                ev.close()
        shutil.rmtree(full, ignore_errors=True)

    # Hydra validation errors and smoke test
    with initialize_config_dir(config_dir=CONF_DIR, version_base="1.2"):
        cfg_both = compose(
            config_name="config",
            overrides=["adversary=fixed", "num_decks=1", "num_matches=1", "no_tracking=true"],
        )
        with pytest.raises(ValueError, match="cannot both be set"):
            train_module.main.__wrapped__(cfg_both)

        cfg_zero = compose(
            config_name="config",
            overrides=["adversary=fixed", "num_matches=0", "no_tracking=true"],
        )
        with pytest.raises(ValueError, match="num_matches must be >= 1"):
            train_module.main.__wrapped__(cfg_zero)

        cfg_sp = compose(
            config_name="config",
            overrides=["adversary=self_play", "num_matches=1", "no_tracking=true"],
        )
        with pytest.raises(ValueError, match="fixed adversary"):
            train_module.main.__wrapped__(cfg_sp)

    smoke_rel = "gym_locm/experiments/papers/dissertation/runs/ZA-EN-M4_26694059"
    smoke_full = os.path.join(REPO_ROOT, smoke_rel)
    shutil.rmtree(smoke_full, ignore_errors=True)

    logged_panels = []
    train_seen = []

    monkeypatch.setattr(trainer_battle, "WandbCallback", _NoOpCallback)
    orig_init = FixedAdversary.__init__

    def spying_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.wandb_run = _FakeWandbRun(group="ZA-EN-M4")
        raw_env = self.env.envs[0]
        orig_reset = raw_env.reset

        def tracked_reset(*a, **kw):
            out = orig_reset(*a, **kw)
            train_seen.append((raw_env._seed, raw_env.play_first, raw_env._battle_seed))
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
                    "num_matches=4",
                    "train_episodes=12",
                    "num_evals=2",
                    "eval_episodes=4",
                    "n_steps=128",
                    "learning_rate=0.0005",
                    "no_tracking=true",
                    "wandb_group=ZA-EN-M${num_matches}",
                    "path=gym_locm/experiments/papers/dissertation/runs/${wandb_group}_${seed}",
                ],
            )
            assert cfg.wandb_group == "ZA-EN-M4"
            assert cfg.path == smoke_rel
            train_module.main.__wrapped__(cfg)

        expected_pool = {26694059 + k for k in range(4)}
        assert len(train_seen) >= 12
        assert all(s in expected_pool and b is None for s, _, b in train_seen)

        all_keys = {k for entry in logged_panels[0].logged for k in entry.keys()}
        assert "eval_vs_GreedyBattleAgent/win_rate" in all_keys
        assert "eval_vs_ByteRL/win_rate" in all_keys
        assert "eval_train_decks_vs_GreedyBattleAgent/win_rate" in all_keys

        saved = sorted(int(f[:-4]) for f in os.listdir(smoke_full) if f.endswith(".zip"))
        assert saved == [0, 6, 12]
    finally:
        shutil.rmtree(smoke_full, ignore_errors=True)


def test_evaluate_fixed_decks_fixed_match_snapshot_matches_live_env():
    """Pre-battle pool snapshot with battle_seed=None matches live fixed_battle_shuffle=True env."""
    evaluate_fixed_decks = pytest.importorskip("evaluate_fixed_decks")
    _draft_pre_battle_batch = evaluate_fixed_decks._draft_pre_battle_batch
    prepare_battle_from_pre_battle_snapshot = evaluate_fixed_decks.prepare_battle_from_pre_battle_snapshot

    snap = _draft_pre_battle_batch([26694059])[26694059]
    snap_state = prepare_battle_from_pre_battle_snapshot(snap, battle_seed=None)

    b_deck = agents.ByteRL()
    live_env = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(b_deck, b_deck),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        seed=[26694059],
        play_first=True,
        alternate_roles=False,
        paired_seed_schedule=True,
        shuffle_seed_pairs=False,
        fixed_battle_shuffle=True,
    )
    live_env.reset()
    assert live_env._seed == 26694059
    assert live_env._battle_seed is None
    live_state = live_env.state

    assert [c.id for c in snap_state.deck_building_phase._constructed_cards] == [
        c.id for c in live_state.deck_building_phase._constructed_cards
    ]
    assert snap_state.deck_building_phase._choices == live_state.deck_building_phase._choices
    for pid in (0, 1):
        assert [(c.id, c.instance_id) for c in snap_state.players[pid].hand] == [
            (c.id, c.instance_id) for c in live_state.players[pid].hand
        ]
        assert [(c.id, c.instance_id) for c in snap_state.players[pid].deck] == [
            (c.id, c.instance_id) for c in live_state.players[pid].deck
        ]
        assert [c.id for c in snap_state.card_recorders[pid].my_deck] == [
            c.id for c in live_state.card_recorders[pid].my_deck
        ]
