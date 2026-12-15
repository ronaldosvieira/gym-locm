"""Unit and integration tests for perfect_info hidden-information observations and encoders."""
from functools import partial
import os
import shutil

import numpy as np
import pytest
import torch as th
from gymnasium import spaces
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import gym_locm
from gym_locm import agents
from gym_locm.engine import Action, ActionType
from gym_locm.envs.battle import LOCMBattleEnv, LOCMBattleSelfPlayEnv, LOCMBattleSingleEnv
from gym_locm.experiments.papers.dissertation import train as train_module
from gym_locm.toolbox.networks import build_network
from gym_locm.toolbox.networks.feature_extractors.base import is_perfect_info_space
from gym_locm.toolbox.trainer_battle import FixedAdversary

CONF_DIR = os.path.join(os.path.dirname(train_module.__file__), "conf")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(gym_locm.__file__), ".."))

ALL_EXTRACTORS = [
    ("simple", "simple", {"neurons": 64, "layers": 1}),
    ("deep_sets", "enumerated", {}),
    ("zone_attn", "enumerated", {}),
    ("full_attn", "enumerated", {}),
    ("gnn", "enumerated", {}),
]


def _make_single_env(seed=26694059, *, perfect_info=False, play_first=True, battle_agent=None):
    return LOCMBattleSingleEnv(
        battle_agent=battle_agent or agents.GreedyBattleAgent(),
        deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        perfect_info=perfect_info,
        play_first=play_first,
        alternate_roles=False,
        seed=seed,
    )


def _unique_param_count(model) -> int:
    return sum(p.numel() for p in model.policy.parameters())


def test_backwards_compatibility_when_perfect_info_false():
    env = _make_single_env(seed=26694059, perfect_info=False)
    obs, _ = env.reset()
    expected_keys = {
        "player_stats",
        "player_deck",
        "player_hand",
        "player_lane0",
        "player_lane1",
        "opponent_stats",
        "opponent_lane0",
        "opponent_lane1",
        "action_mask",
    }
    assert set(obs.keys()) == expected_keys
    assert set(env.observation_space.spaces.keys()) == expected_keys

    p0 = env.state.current_player
    assert np.allclose(obs["player_deck"][0], env.encode_card(p0.deck[0], version="1.5"))

    vec_env = DummyVecEnv([lambda: _make_single_env(perfect_info=False)])
    try:
        for fe_name, ac_name, fe_kwargs in ALL_EXTRACTORS:
            extra = dict(neurons=fe_kwargs.get("neurons", 0), layers=fe_kwargs.get("layers", 0))
            model = build_network(
                vec_env,
                seed=42,
                feature_extractor=fe_name,
                actor_critic=ac_name,
                n_steps=64,
                nminibatches=64,
                noptepochs=1,
                cliprange=0.2,
                vf_coef=1.0,
                ent_coef=0.005,
                learning_rate=5e-4,
                activation="relu",
                compile_model=False,
                **extra,
            )
            assert not hasattr(model.policy.features_extractor, "deck_pos_emb")
            if fe_name == "zone_attn":
                assert _unique_param_count(model) == 174_549
    finally:
        vec_env.close()


def test_guardrails_reject_invalid_perfect_info_configs():
    with pytest.raises(ValueError, match="dict_observations=True"):
        LOCMBattleEnv(dict_observations=False, perfect_info=True)

    with pytest.raises(ValueError, match="LOCMBattleSelfPlayEnv"):
        LOCMBattleSelfPlayEnv(dict_observations=True, perfect_info=True)

    partial_space = spaces.Dict(
        {
            "player_deck": spaces.Box(-1.0, 1.0, shape=(30, 17), dtype=np.float32),
            "opponent_hand": spaces.Box(-1.0, 1.0, shape=(8, 17), dtype=np.float32),
        }
    )
    with pytest.raises(ValueError, match="both"):
        is_perfect_info_space(partial_space)

    for adv in ("self_play", "hybrid"):
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=CONF_DIR, version_base="1.2"):
            cfg = compose(
                config_name="config",
                overrides=[f"adversary={adv}", "perfect_info=true", "model=zone_attn"],
            )
        with pytest.raises(ValueError, match="fixed adversary"):
            train_module.main.__wrapped__(cfg)


@pytest.mark.parametrize("play_first", [True, False])
def test_opponent_state_and_actions_unchanged_under_perfect_info(play_first):
    """Spy on the opponent in LOCMBattleSingleEnv: perfect_info must not alter opponent inputs or choices."""

    def play_match(perfect_info: bool):
        opp_trace = []
        base_opp = agents.GreedyBattleAgent()
        orig_act = base_opp.act

        class SpyOpp(agents.Agent):
            def seed(self, seed):
                base_opp.seed(seed)

            def reset(self):
                base_opp.reset()

            def act(self, state):
                action = orig_act(state)
                opp_trace.append(
                    (
                        state.turn,
                        int(state.current_player.id),
                        [c.instance_id for c in state.current_player.hand],
                        [c.instance_id for c in state.current_player.deck],
                        state.opposing_player.health,
                        str(state),
                        str(action),
                    )
                )
                return action

        env = _make_single_env(
            seed=26694059,
            perfect_info=perfect_info,
            play_first=play_first,
            battle_agent=SpyOpp(),
        )
        obs, _ = env.reset()
        terminated = False
        steps = 0
        while not terminated and steps < 200:
            mask = np.asarray(obs["action_mask"], dtype=bool)
            non_pass = np.flatnonzero(mask[1:]) + 1
            action = int(non_pass[0]) if len(non_pass) > 0 else 0
            obs, _, terminated, _, _ = env.step(action)
            steps += 1
        return opp_trace

    trace_normal = play_match(perfect_info=False)
    trace_pi = play_match(perfect_info=True)
    assert len(trace_normal) > 0
    assert trace_normal == trace_pi


@pytest.mark.parametrize("play_first", [True, False])
def test_draw_order_alignment_shift_and_cache_parity(play_first):
    env = LOCMBattleSingleEnv(
        battle_agent=agents.PassBattleAgent(),
        deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
        reward_functions=["win-loss"],
        reward_weights=[1.0],
        use_average_deck=True,
        version="1.5",
        dict_observations=True,
        perfect_info=True,
        play_first=play_first,
        alternate_roles=False,
        seed=86411248,
    )
    obs, _ = env.reset()
    p0, p1 = env.state.current_player, env.state.opposing_player

    assert np.allclose(obs["player_deck"][0], env.encode_card(p0.deck[-1], version="1.5"))
    assert np.allclose(obs["player_deck"][1], env.encode_card(p0.deck[-2], version="1.5"))
    assert np.allclose(obs["opponent_deck"][0], env.encode_card(p1.deck[-1], version="1.5"))
    for idx, card in enumerate(p1.hand):
        assert np.allclose(obs["opponent_hand"][idx], env.encode_card(card, version="1.5"))
    assert np.allclose(obs["opponent_hand"][len(p1.hand) :], 0.0)
    assert np.allclose(obs["player_deck"][len(p0.deck) :], 0.0)
    assert np.allclose(obs["opponent_deck"][len(p1.deck) :], 0.0)

    # Cached vs uncached encoding must match bit-for-bit across all 11 keys.
    assert len(env._static_card_cache) > 0
    env._static_card_cache = {}
    uncached = env.encode_state()
    for k in obs:
        assert np.array_equal(np.asarray(obs[k]), np.asarray(uncached[k]))

    # Passing turn 1 makes p0 draw the card that was in player_deck[0] at start of turn 2.
    old_hand_len = len(p0.hand)
    assert old_hand_len < 8
    next_draw_vec = np.array(obs["player_deck"][0], copy=True)
    second_draw_vec = np.array(obs["player_deck"][1], copy=True)
    obs2, _, terminated, _, _ = env.step(0)
    assert not terminated
    assert len(env.state.current_player.hand) == old_hand_len + 1
    assert np.allclose(obs2["player_hand"][old_hand_len], next_draw_vec)
    assert np.allclose(obs2["player_deck"][0], second_draw_vec)


def _to_obs_batch(obs: dict, device) -> dict[str, th.Tensor]:
    return {
        k: th.as_tensor(np.asarray(v), device=device).unsqueeze(0).float()
        if k != "action_mask"
        else th.as_tensor(np.asarray(v), device=device).unsqueeze(0)
        for k, v in obs.items()
    }


def _distinct_card_pair():
    card_a = np.zeros(17, dtype=np.float32)
    card_a[0] = 1.0
    card_a[4] = 0.25
    card_a[5] = 0.30
    card_a[6] = 0.25
    card_b = np.zeros(17, dtype=np.float32)
    card_b[1] = 1.0
    card_b[4] = 0.75
    card_b[5] = 0.60
    card_b[6] = 0.10
    card_b[16] = 0.50
    return card_a, card_b


@pytest.mark.parametrize("fe_name,ac_name,fe_kwargs", ALL_EXTRACTORS)
def test_all_encoders_perfect_info_sensitivity_masking_and_reload(tmp_path, fe_name, ac_name, fe_kwargs):
    env = _make_single_env(seed=26694059, perfect_info=True)
    obs_raw, _ = env.reset()
    vec_env = DummyVecEnv([lambda: _make_single_env(seed=26694059, perfect_info=True)])
    try:
        model = build_network(
            vec_env,
            seed=42,
            feature_extractor=fe_name,
            actor_critic=ac_name,
            n_steps=64,
            nminibatches=64,
            noptepochs=1,
            cliprange=0.2,
            vf_coef=1.0,
            ent_coef=0.005,
            learning_rate=5e-4,
            activation="relu",
            compile_model=False,
            neurons=fe_kwargs.get("neurons", 0),
            layers=fe_kwargs.get("layers", 0),
        )
        if fe_name == "zone_attn":
            assert _unique_param_count(model) == 183_701

        model.policy.set_training_mode(False)
        card_a, card_b = _distinct_card_pair()
        base_obs = {k: np.array(v, copy=True) for k, v in obs_raw.items()}
        base_obs["player_deck"][0] = card_a
        base_obs["player_deck"][1] = card_b
        base_obs["player_deck"][25:] = 0.0
        base_obs["opponent_deck"][0] = card_a
        base_obs["opponent_deck"][1] = card_b
        base_obs["opponent_deck"][25:] = 0.0
        base_obs["opponent_hand"][0] = card_a
        base_obs["opponent_hand"][1:] = 0.0

        out_key = "latent" if fe_name == "simple" else "state"

        def _extract(obs_dict):
            with th.no_grad():
                feats = model.policy.extract_features(
                    _to_obs_batch(obs_dict, model.device),
                    model.policy.features_extractor,
                )
                return feats[out_key].clone()

        base_feat = _extract(base_obs)

        # Own deck order sensitivity
        swap_p_deck = {k: np.array(v, copy=True) for k, v in base_obs.items()}
        swap_p_deck["player_deck"][0], swap_p_deck["player_deck"][1] = card_b, card_a
        assert not th.allclose(base_feat, _extract(swap_p_deck), atol=1e-6)

        # Opponent deck order sensitivity
        swap_op_deck = {k: np.array(v, copy=True) for k, v in base_obs.items()}
        swap_op_deck["opponent_deck"][0], swap_op_deck["opponent_deck"][1] = card_b, card_a
        assert not th.allclose(base_feat, _extract(swap_op_deck), atol=1e-6)

        # Opponent hand sensitivity
        mod_op_hand = {k: np.array(v, copy=True) for k, v in base_obs.items()}
        mod_op_hand["opponent_hand"][0] = card_b
        assert not th.allclose(base_feat, _extract(mod_op_hand), atol=1e-6)

        # Empty trailing slots receive zero positional embedding offset
        fe = model.policy.features_extractor
        if hasattr(fe, "deck_pos_emb"):
            with th.no_grad():
                fe.deck_pos_emb.data[:, 25:, :] += 5.0
            assert th.allclose(base_feat, _extract(base_obs), atol=1e-6)

        # Checkpoint save + PPO.load round-trip
        ckpt_file = os.path.join(str(tmp_path), f"{fe_name}_pi.zip")
        model.save(ckpt_file)
        reloaded = PPO.load(ckpt_file, env=vec_env)
        reloaded.policy.set_training_mode(False)

        act_before, _ = model.predict(base_obs, deterministic=True)
        act_after, _ = reloaded.predict(base_obs, deterministic=True)
        assert int(act_before) == int(act_after)
    finally:
        vec_env.close()


def test_fixed_adversary_training_with_perfect_info():
    rel = "gym_locm/experiments/papers/dissertation/runs/_test_perfect_info_unit"
    full = os.path.join(REPO_ROOT, rel)
    shutil.rmtree(full, ignore_errors=True)
    try:
        env_params = dict(
            battle_agent=agents.PassBattleAgent(),
            deck_building_agents=(agents.RandomDraftAgent(), agents.RandomDraftAgent()),
            reward_functions=["win-loss"],
            reward_weights=[1.0],
            use_average_deck=True,
            version="1.5",
            dict_observations=True,
            perfect_info=True,
        )
        builder = partial(build_network, feature_extractor="zone_attn", actor_critic="enumerated")
        model_params = dict(
            layers=0,
            neurons=0,
            activation="relu",
            n_steps=64,
            nminibatches=64,
            noptepochs=1,
            cliprange=0.2,
            vf_coef=1.0,
            ent_coef=0.005,
            learning_rate=5e-4,
            gamma=0.99,
            gae_lambda=0.98,
            lstm=False,
            compile_model=False,
        )
        trainer = FixedAdversary(
            task="battle",
            model_builder=builder,
            model_params=model_params,
            env_params=env_params,
            eval_env_params=[env_params],
            train_episodes=4,
            eval_episodes=2,
            num_evals=1,
            role="alternate",
            path=rel,
            seed=26694059,
            num_envs=1,
        )
        trainer.run()
        ckpt_path = os.path.join(full, "4.zip")
        assert os.path.isfile(ckpt_path)

        reloaded = PPO.load(ckpt_path, device="cpu")
        assert reloaded.policy.features_extractor.perfect_info is True
        env = _make_single_env(seed=26694059, perfect_info=True)
        obs, _ = env.reset()
        action, _ = reloaded.predict(obs, deterministic=True)
        assert env.action_space.contains(int(action))
    finally:
        shutil.rmtree(full, ignore_errors=True)


def test_seat_evaluator_pool_auto_detects_perfect_info():
    evaluate_150k_gold = pytest.importorskip("evaluate_150k_gold")

    def _build_za(perfect_info: bool):
        vec = DummyVecEnv([lambda: _make_single_env(seed=26694059, perfect_info=perfect_info)])
        try:
            return build_network(
                vec,
                seed=26694059,
                feature_extractor="zone_attn",
                actor_critic="enumerated",
                n_steps=64,
                nminibatches=64,
                noptepochs=1,
                cliprange=0.2,
                vf_coef=1.0,
                ent_coef=0.005,
                learning_rate=5e-4,
                compile_model=False,
            )
        finally:
            vec.close()

    std_model = _build_za(perfect_info=False)
    pi_model = _build_za(perfect_info=True)

    snaps = evaluate_150k_gold._draft_seed_batch([26694059, 69116504])
    pool = evaluate_150k_gold.SeatEvaluatorPool(snaps, [26694059, 69116504], num_envs=1)
    try:
        for model in (std_model, pi_model):
            for opp in ("ByteRL", "OSL"):
                for pf in (True, False):
                    res = pool.evaluate(model, opp, play_first=pf, deterministic=True, action_seed=123)
                    assert len(res["wins"]) == 2
                    assert 0.0 <= res["win_rate"] <= 1.0
        assert ("ByteRL", True, False) in pool.vec_envs
        assert ("ByteRL", True, True) in pool.vec_envs
    finally:
        pool.close()
