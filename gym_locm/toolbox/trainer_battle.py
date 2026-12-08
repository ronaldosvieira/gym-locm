import copy
from functools import partial
import json
import logging
import math
import os
import time
from typing import Callable, List, Tuple

import numpy as np
from abc import abstractmethod
from datetime import datetime
from statistics import mean

import torch as th
import torch.nn as nn

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.distributions import Distribution
from stable_baselines3.common.vec_env import (
    VecEnv as VecEnv3,
    DummyVecEnv as DummyVecEnv3,
    SubprocVecEnv as SubprocVecEnv3,
)
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO, RecurrentPPO
from wandb.integration.sb3 import WandbCallback

from gymnasium.spaces import Space, Box, Dict
from gym_locm import envs
from gym_locm.agents import Agent, RLAgent, RLBattleAgent, RLDraftAgent
from gym_locm.envs import LOCMBattleSingleEnv
from gym_locm.envs.battle import LOCMBattleSelfPlayEnv
from gym_locm.envs.rewards import available_rewards

verbose = True
REALLY_BIG_INT = 1_000_000_000

if verbose:
    logging.basicConfig(level=logging.DEBUG)


_REWARD_CLASS_TO_NAME = {
    cls: name.replace("-", "_") for name, cls in available_rewards.items()
}


def _get_reward_component_names(reward_functions) -> List[str]:
    """Map instantiated RewardFunction objects to snake_case metric names."""
    return [
        _REWARD_CLASS_TO_NAME.get(type(fn), type(fn).__name__)
        for fn in reward_functions
    ]


class TrainingSession:
    def __init__(self, task, params, path, seed, wandb_run=None):
        # initialize logger
        self.logger = logging.getLogger("{0}.{1}".format(__name__, type(self).__name__))

        # initialize results
        self.checkpoints = []
        self.win_rates = []
        self.win_rates_1p = []
        self.win_rates_2p = []
        self.episode_lengths = []
        self.battle_lengths = []
        self.health_diffs = []
        self.action_histograms = []
        
        self.turn_manas = []
        self.turn_hand_sizes = []
        self.lane_board_values = []
        self.lane_balances = []
        self.favorable_trades_ratios = []
        self.face_attacks = []
        self.creature_attacks = []
        self.skipped_dominant_actions = []

        self.start_time, self.end_time = None, None
        self.wandb_run = wandb_run

        # save parameters
        self.task = task
        self.params = params
        self.path = os.path.dirname(__file__) + "/../../" + path
        self.seed = seed

    @abstractmethod
    def _train(self):
        pass

    def run(self):
        # log start time
        self.start_time = datetime.now()
        self.logger.info(f"Training a {self.task} agent...")

        # do the training
        self._train()

        # log end time
        self.end_time = datetime.now()
        self.logger.info(
            f"End of training. Time elapsed: {self.end_time - self.start_time}."
        )


class FixedAdversary(TrainingSession):
    def __init__(
        self,
        task,
        model_builder,
        model_params,
        env_params,
        eval_env_params,
        train_episodes,
        eval_episodes,
        num_evals,
        role,
        path,
        seed,
        num_envs=1,
        lr_decay=None,
        lr_final=0.0,
        cr_decay=None,
        cr_final=0.0,
        wandb_run=None,
        resume_episodes=0,
        num_decks=None,
        num_matches=None,
    ):
        super(FixedAdversary, self).__init__(
            task, model_params, path, seed, wandb_run=wandb_run
        )

        if num_decks is not None and num_matches is not None:
            raise ValueError("num_decks and num_matches are mutually exclusive.")

        # episodes already done by the run being resumed (0 for fresh runs)
        self.resume_episodes = resume_episodes
        self.num_decks = num_decks
        self.num_matches = num_matches
        fixed_pool_size = num_matches if num_matches is not None else num_decks
        fixed_battle_shuffle = num_matches is not None

        # log start time
        start_time = time.perf_counter()

        # initialize parallel training environments
        self.logger.debug("Initializing training envs...")
        env = []

        env_class = LOCMBattleSingleEnv
        deck_seeds = None
        if fixed_pool_size is not None:
            if seed is None:
                raise ValueError("num_decks/num_matches requires an integer seed.")
            if fixed_pool_size < 1:
                raise ValueError(
                    f"num_decks/num_matches must be >= 1, got {fixed_pool_size}."
                )
            deck_seeds = [seed + k for k in range(fixed_pool_size)]

        for i in range(num_envs):
            if deck_seeds is not None:
                # fixed finite card-pool (random shuffles) or match-pool (fixed shuffles)
                env.append(
                    partial(
                        env_class,
                        seed=deck_seeds,
                        play_first=role == "first",
                        alternate_roles=role == "alternate",
                        paired_seed_schedule=True,
                        shuffle_seed_pairs=True,
                        schedule_seed=seed + 10_000_000 + i,
                        battle_shuffle_seed=(
                            None if fixed_battle_shuffle else seed + 200_000_000 + i
                        ),
                        fixed_battle_shuffle=fixed_battle_shuffle,
                        **env_params,
                    )
                )
            else:
                # no overlap between episodes at each concurrent env
                if seed is not None:
                    current_seed = seed + (train_episodes // num_envs) * i
                    # skip the games already played before the interruption
                    current_seed += resume_episodes // num_envs
                else:
                    current_seed = None

                # create the env (bind current_seed by value so each worker gets its distinct seed)
                env.append(
                    partial(
                        env_class,
                        seed=current_seed,
                        play_first=role == "first",
                        alternate_roles=role == "alternate",
                        **env_params,
                    )
                )

        # wrap envs in a vectorized env (use SubprocVecEnv when num_envs > 1)
        vec_cls = SubprocVecEnv3 if num_envs > 1 else DummyVecEnv3
        self.env: VecEnv3 = vec_cls(env)
        if deck_seeds is not None and resume_episodes > 0:
            self.env.env_method("fast_forward_schedule", resume_episodes // num_envs)
        self._episodes_so_far = resume_episodes

        # initialize evaluator
        self.logger.debug("Initializing evaluator...")
        eval_seed = seed + train_episodes if seed is not None else None
        self.evaluators: List[Evaluator] = [
            Evaluator(task, e, eval_episodes, eval_seed, num_envs)
            for e in eval_env_params
        ]
        self.eval_adversaries = [
            repr(e["battle_agent"]) for e in eval_env_params
        ]

        if deck_seeds is not None:
            # Add an in-distribution evaluator on the fixed training card pools against the training opponent
            max_train_eval_decks = max(1, eval_episodes // 2 if role == "alternate" else eval_episodes)
            train_eval_seeds = deck_seeds[: min(len(deck_seeds), max_train_eval_decks)]
            train_eval_episodes = (
                2 * max(1, eval_episodes // 2) if role == "alternate" else eval_episodes
            )
            train_adv_name = repr(env_params["battle_agent"])
            # Deep-copy stateful battle_agent (e.g. ByteRL LSTM/card_set) so eval never mutates training episode state
            train_eval_env_params = dict(env_params)
            train_eval_env_params["battle_agent"] = copy.deepcopy(env_params["battle_agent"])
            train_eval_env_params["battle_agent"].reset()
            self.evaluators.append(
                Evaluator(
                    task,
                    train_eval_env_params,
                    train_eval_episodes,
                    None,
                    num_envs,
                    seed_list=train_eval_seeds,
                    panel_name=f"eval_train_decks_vs_{train_adv_name}",
                    battle_shuffle_seed=(
                        None if fixed_battle_shuffle else seed + 300_000_000
                    ),
                    fixed_battle_shuffle=fixed_battle_shuffle,
                )
            )
            self.eval_adversaries.append(f"{train_adv_name} (train decks)")

        # build the model
        self.logger.debug("Building the model...")
        self.model = model_builder(self.env, seed, **model_params)

        # create necessary folders
        os.makedirs(self.path, exist_ok=True)

        # set tensorflow log dir
        # todo: check later if this was meant to be 'tensorboard_log' instead
        self.model.tensorflow_log = self.path

        # save parameters
        self.task = task
        self.train_episodes = train_episodes
        self.eval_episodes = eval_episodes
        self.num_evals = num_evals
        self.eval_frequency = train_episodes / num_evals
        self.role = role

        # decay schedule params (episode-based, applied in _training_callback)
        self.lr_decay = lr_decay
        self.lr_initial = float(model_params["learning_rate"])
        self.lr_final = lr_final
        self.cr_decay = cr_decay
        self.cr_initial = float(model_params["cliprange"])
        self.cr_final = cr_final

        # initialize control attributes
        if resume_episodes > 0:
            # continue the episode counter and eval schedule from the checkpoint
            self.env.set_attr("episodes", resume_episodes)
            self.model.last_eval = resume_episodes
            self.model.next_eval = resume_episodes + self.eval_frequency

            # evals already recorded (checkpoint at 0 included) before the interruption
            n_prior_evals = round(resume_episodes / self.eval_frequency) + 1
            self._prior_win_rates = n_prior_evals * len(self.evaluators)
        else:
            self.model.last_eval, self.model.next_eval = None, 0
            self._prior_win_rates = 0

        # log end time
        end_time = time.perf_counter()

        self.logger.debug(
            "Finished initializing training session "
            f"({round(end_time - start_time, ndigits=3)}s)."
        )

    def _training_callback(self, _locals=None, _globals=None):
        model = self.model
        if _locals is None or np.any(_locals.get("dones")):
            self._episodes_so_far = sum(self.env.get_attr("episodes"))
        episodes_so_far = self._episodes_so_far

        # Update decay schedules based on episode progress (exact — no timestep estimation needed)
        if self.lr_decay == "linear" or self.cr_decay == "linear":
            progress = min(episodes_so_far / self.train_episodes, 1.0)
            if self.lr_decay == "linear":
                current_lr = self.lr_initial + (self.lr_final - self.lr_initial) * progress
                self.model.lr_schedule = lambda _, lr=current_lr: lr
            if self.cr_decay == "linear":
                current_cr = self.cr_initial + (self.cr_final - self.cr_initial) * progress
                self.model.clip_range = lambda _, cr=current_cr: cr

        # if it is time to evaluate, do so
        if episodes_so_far >= model.next_eval:
            # save model
            model_path = self.path + f"/{episodes_so_far}"

            model.save(model_path, exclude=["adversary"])
            save_model_as_json(model, self.params["activation"], model_path)

            self.logger.debug(f"Saved model at {model_path}.zip/json.")

            # evaluate the model
            self.logger.info(f"Evaluating model ({episodes_so_far} episodes)...")
            start_time = time.perf_counter()

            agent_class = RLBattleAgent
            agent = agent_class(model, deterministic=True)

            for evaluator, eval_adversary in zip(
                self.evaluators, self.eval_adversaries
            ):
                if evaluator.seed_list is None and evaluator.seed is not None:
                    evaluator.seed = self.seed + self.train_episodes

                results = evaluator.run(
                    agent,
                    play_first=self.role == "first",
                    alternate_roles=self.role == "alternate",
                )

                end_time = time.perf_counter()
                self.logger.info(
                    f"Finished evaluating vs {eval_adversary} "
                    f"({round(end_time - start_time, 3)}s). "
                    f"wr: {round(results['win_rate'] * 100, 3)}%. "
                    f"Avg. rew: {results['mean_reward']:.3f}"
                )

                # save the results
                self.checkpoints.append(episodes_so_far)
                self.win_rates.append(results["win_rate"])
                self.win_rates_1p.append(results["win_rate_1p"])
                self.win_rates_2p.append(results["win_rate_2p"])
                self.episode_lengths.append(results["ep_length"])
                self.battle_lengths.append(results["battle_length"])
                self.health_diffs.append(results["health_diff"])
                self.action_histograms.append(results["act_hist"])
                self.turn_manas.append(results["mean_turn_mana"])
                self.turn_hand_sizes.append(results["mean_turn_hand_size"])
                self.lane_board_values.append(results["mean_lane_board_value"])
                self.lane_balances.append(results["mean_lane_balance"])
                self.face_attacks.append(results["mean_face_attacks"])
                self.creature_attacks.append(results["mean_creature_attacks"])
                self.favorable_trades_ratios.append(results["favorable_trades_ratio"])
                self.skipped_dominant_actions.append(results["mean_skipped_dominant_actions"])

                # upload stats to wandb, if enabled
                if self.wandb_run:
                    panel_name = evaluator.panel_name or f"eval_vs_{eval_adversary}"

                    info = dict()

                    info["checkpoint"] = episodes_so_far
                    info[panel_name + "/mean_reward"] = results["mean_reward"]
                    for comp_name, comp_val in results["mean_component_rewards"].items():
                        info[f"{panel_name}/mean_reward_{comp_name}"] = comp_val
                    info[panel_name + "/win_rate"] = results["win_rate"]
                    info[panel_name + "/win_rate_1p"] = results["win_rate_1p"]
                    info[panel_name + "/win_rate_2p"] = results["win_rate_2p"]
                    info[panel_name + "/mean_ep_length"] = results["ep_length"]
                    info[panel_name + "/mean_battle_length"] = results["battle_length"]
                    info[panel_name + "/mean_health_diff"] = results["health_diff"]
                    info[panel_name + "/mean_turn_mana"] = results["mean_turn_mana"]
                    info[panel_name + "/mean_turn_hand_size"] = results["mean_turn_hand_size"]
                    info[panel_name + "/mean_lane_board_value"] = results["mean_lane_board_value"]
                    info[panel_name + "/mean_lane_balance"] = results["mean_lane_balance"]
                    info[panel_name + "/mean_face_attacks"] = results["mean_face_attacks"]
                    info[panel_name + "/mean_creature_attacks"] = results["mean_creature_attacks"]
                    info[panel_name + "/favorable_trades_ratio"] = results["favorable_trades_ratio"]
                    info[panel_name + "/mean_skipped_dominant_actions"] = results["mean_skipped_dominant_actions"]

                    act_hist = results["act_hist"]
                    info[panel_name + "/win_rate"] = results["win_rate"]
                    info[panel_name + "/mean_ep_length"] = results["ep_length"]
                    info[panel_name + "/mean_battle_length"] = results["battle_length"]
                    info[panel_name + "/mean_health_diff"] = results["health_diff"]

                    info[panel_name + "/pass_actions"] = act_hist[0]
                    info[panel_name + "/summon_actions"] = sum(act_hist[1:17])

                    if self.env.get_attr("items", indices=[0])[0]:
                        info[panel_name + "/use_actions"] = sum(act_hist[17:121])
                        info[panel_name + "/attack_actions"] = sum(act_hist[121:])
                    else:
                        info[panel_name + "/attack_actions"] = sum(act_hist[17:])

                    self.wandb_run.log(info)

            # update control attributes
            model.last_eval = episodes_so_far
            model.next_eval += self.eval_frequency

        # if training should end, return False to end training
        training_is_finished = episodes_so_far >= self.train_episodes

        return not training_is_finished

    def _apply_decay_schedules(self, episodes_so_far):
        """Set LR and clip range for the given episode count (used on resume, so
        the first update after loading doesn't use the schedule pickled in the checkpoint)."""
        progress = min(episodes_so_far / self.train_episodes, 1.0)
        if self.lr_decay == "linear":
            current_lr = self.lr_initial + (self.lr_final - self.lr_initial) * progress
            self.model.lr_schedule = lambda _, lr=current_lr: lr
        if self.cr_decay == "linear":
            current_cr = self.cr_initial + (self.cr_final - self.cr_initial) * progress
            self.model.clip_range = lambda _, cr=current_cr: cr

    def _train(self):
        if self.resume_episodes > 0:
            # the checkpoint was already saved and evaluated before the interruption
            self.logger.info(f"Resuming training from episode {self.resume_episodes}.")
            self._apply_decay_schedules(self.resume_episodes)
        else:
            # save and evaluate starting model
            self._training_callback()

        callbacks = [
            TrainingCallback(self._training_callback),
            RolloutEndLogger(
                self.wandb_run,
                log_lr=self.lr_decay is not None,
                initial_episodes=self.resume_episodes,
            )
        ]

        if self.wandb_run:
            callbacks.append(WandbCallback(gradient_save_freq=0, verbose=0))

        try:
            # train the model
            self.model.learn(
                total_timesteps=REALLY_BIG_INT,
                reset_num_timesteps=False,
                callback=CallbackList(callbacks),
            )

        except KeyboardInterrupt:
            pass

        self.logger.debug(
            f"Training ended at {sum(self.env.get_attr('episodes'))} " f"episodes"
        )

        # save and evaluate final model, if not done yet
        if self._prior_win_rates + len(self.win_rates) < self.num_evals:
            self._training_callback()

        # close all envs
        self.env.close()

        for e in self.evaluators:
            e.close()


class SelfPlay(TrainingSession):
    def __init__(
        self,
        task,
        model_builder,
        model_params,
        env_params,
        eval_env_params,
        train_episodes,
        eval_episodes,
        num_evals,
        role,
        switch_frequency,
        path,
        seed,
        num_envs=1,
        lr_decay=None,
        lr_final=0.0,
        cr_decay=None,
        cr_final=0.0,
        wandb_run=None,
    ):
        super(SelfPlay, self).__init__(
            task, model_params, path, seed, wandb_run=wandb_run
        )

        # log start time
        start_time = time.perf_counter()

        # initialize parallel training environments
        self.logger.debug("Initializing training envs...")
        env = []

        env_class = LOCMBattleSelfPlayEnv

        for i in range(num_envs):
            # no overlap between episodes at each concurrent env
            if seed is not None:
                current_seed = seed + (train_episodes // num_envs) * i
            else:
                current_seed = None

            # create the env (bind current_seed by value so each worker gets its distinct seed)
            env.append(
                partial(
                    env_class,
                    seed=current_seed,
                    play_first=role == "first",
                    alternate_roles=role == "alternate",
                    **env_params,
                )
            )

        # wrap envs in a vectorized env (SelfPlay uses in-process adversary_policy closure)
        self.env: VecEnv3 = DummyVecEnv3(env)
        self._episodes_so_far = 0

        # initialize evaluator
        self.logger.debug("Initializing evaluator...")
        eval_seed = seed + train_episodes if seed is not None else None
        self.evaluators: List[Evaluator] = [
            Evaluator(task, e, eval_episodes, eval_seed, num_envs)
            for e in eval_env_params
        ]

        # build the model
        self.logger.debug("Building the model...")
        self.model = model_builder(self.env, seed, **model_params)
        self.model.adversary = model_builder(self.env, seed, **model_params)

        # initialize parameters of adversary models accordingly
        self.model.adversary.set_parameters(
            self.model.get_parameters(), exact_match=True
        )

        # set adversary models as adversary policies of the self-play envs
        def make_adversary_policy(model):
            def adversary_policy(obs):
                actions, _ = model.adversary.predict(obs)

                return actions

            return adversary_policy

        self.env.set_attr("adversary_policy", make_adversary_policy(self.model))

        # create necessary folders
        os.makedirs(self.path, exist_ok=True)

        # set tensorflow log dir
        self.model.tensorflow_log = self.path

        # save parameters
        self.task = task
        self.train_episodes = train_episodes
        self.eval_episodes = eval_episodes
        self.num_evals = num_evals
        self.eval_frequency = train_episodes / num_evals
        self.switch_frequency = switch_frequency
        self.num_switches = math.ceil(train_episodes / switch_frequency)
        self.eval_adversaries = [
            repr(e["battle_agent"]) for e in eval_env_params
        ]
        self.role = role

        # decay schedule params (episode-based, applied in _training_callback)
        self.lr_decay = lr_decay
        self.lr_initial = float(model_params["learning_rate"])
        self.lr_final = lr_final
        self.cr_decay = cr_decay
        self.cr_initial = float(model_params["cliprange"])
        self.cr_final = cr_final

        # initialize control attributes
        self.model.last_eval, self.model.next_eval = None, 0
        self.model.last_switch, self.model.next_switch = None, self.switch_frequency

        # log end time
        end_time = time.perf_counter()

        self.logger.debug(
            "Finished initializing training session "
            f"({round(end_time - start_time, ndigits=3)}s)."
        )

    def _training_callback(self, _locals=None, _globals=None):
        model = self.model
        if _locals is None or np.any(_locals.get("dones")):
            self._episodes_so_far = sum(self.env.get_attr("episodes"))
        episodes_so_far = self._episodes_so_far

        # Update decay schedules based on episode progress (exact — no timestep estimation needed)
        if self.lr_decay == "linear" or self.cr_decay == "linear":
            progress = min(episodes_so_far / self.train_episodes, 1.0)
            if self.lr_decay == "linear":
                current_lr = self.lr_initial + (self.lr_final - self.lr_initial) * progress
                self.model.lr_schedule = lambda _, lr=current_lr: lr
            if self.cr_decay == "linear":
                current_cr = self.cr_initial + (self.cr_final - self.cr_initial) * progress
                self.model.clip_range = lambda _, cr=current_cr: cr

        # if it is time to evaluate, do so
        if episodes_so_far >= model.next_eval:
            # save model
            model_path = self.path + f"/{episodes_so_far}"

            model.save(model_path, exclude=["adversary"])
            save_model_as_json(model, self.params["activation"], model_path)

            self.logger.debug(f"Saved model at {model_path}.zip/json.")

            # evaluate the model
            self.logger.info(f"Evaluating model ({episodes_so_far} episodes)...")
            start_time = time.perf_counter()

            agent_class = RLBattleAgent
            agent = agent_class(model, deterministic=True)

            for evaluator, eval_adversary in zip(
                self.evaluators, self.eval_adversaries
            ):
                if evaluator.seed_list is None and evaluator.seed is not None:
                    evaluator.seed = self.seed + self.train_episodes

                results = evaluator.run(
                    agent,
                    play_first=self.role == "first",
                    alternate_roles=self.role == "alternate",
                )

                end_time = time.perf_counter()
                self.logger.info(
                    f"Finished evaluating vs {eval_adversary} "
                    f"({round(end_time - start_time, 3)}s). "
                    f"wr: {round(results['win_rate'] * 100, 3)}%. "
                    f"Avg. rew: {results['mean_reward']:.3f}"
                )

                # save the results
                self.checkpoints.append(episodes_so_far)
                self.win_rates.append(results["win_rate"])
                self.win_rates_1p.append(results["win_rate_1p"])
                self.win_rates_2p.append(results["win_rate_2p"])
                self.episode_lengths.append(results["ep_length"])
                self.battle_lengths.append(results["battle_length"])
                self.health_diffs.append(results["health_diff"])
                self.action_histograms.append(results["act_hist"])
                self.turn_manas.append(results["mean_turn_mana"])
                self.turn_hand_sizes.append(results["mean_turn_hand_size"])
                self.lane_board_values.append(results["mean_lane_board_value"])
                self.lane_balances.append(results["mean_lane_balance"])
                self.face_attacks.append(results["mean_face_attacks"])
                self.creature_attacks.append(results["mean_creature_attacks"])
                self.favorable_trades_ratios.append(results["favorable_trades_ratio"])
                self.skipped_dominant_actions.append(results["mean_skipped_dominant_actions"])

                # upload stats to wandb, if enabled
                if self.wandb_run:
                    panel_name = evaluator.panel_name or f"eval_vs_{eval_adversary}"

                    info = dict()

                    info["checkpoint"] = episodes_so_far
                    info[panel_name + "/mean_reward"] = results["mean_reward"]
                    for comp_name, comp_val in results["mean_component_rewards"].items():
                        info[f"{panel_name}/mean_reward_{comp_name}"] = comp_val
                    info[panel_name + "/win_rate"] = results["win_rate"]
                    info[panel_name + "/win_rate_1p"] = results["win_rate_1p"]
                    info[panel_name + "/win_rate_2p"] = results["win_rate_2p"]
                    info[panel_name + "/mean_ep_length"] = results["ep_length"]
                    info[panel_name + "/mean_battle_length"] = results["battle_length"]
                    info[panel_name + "/mean_health_diff"] = results["health_diff"]
                    info[panel_name + "/mean_turn_mana"] = results["mean_turn_mana"]
                    info[panel_name + "/mean_turn_hand_size"] = results["mean_turn_hand_size"]
                    info[panel_name + "/mean_lane_board_value"] = results["mean_lane_board_value"]
                    info[panel_name + "/mean_lane_balance"] = results["mean_lane_balance"]
                    info[panel_name + "/mean_face_attacks"] = results["mean_face_attacks"]
                    info[panel_name + "/mean_creature_attacks"] = results["mean_creature_attacks"]
                    info[panel_name + "/favorable_trades_ratio"] = results["favorable_trades_ratio"]
                    info[panel_name + "/mean_skipped_dominant_actions"] = results["mean_skipped_dominant_actions"]

                    act_hist = results["act_hist"]

                    info[panel_name + "/pass_actions"] = act_hist[0]
                    info[panel_name + "/summon_actions"] = sum(act_hist[1:17])

                    if self.env.get_attr("items", indices=[0])[0]:
                        info[panel_name + "/use_actions"] = sum(act_hist[17:121])
                        info[panel_name + "/attack_actions"] = sum(act_hist[121:])
                    else:
                        info[panel_name + "/attack_actions"] = sum(act_hist[17:])

                    self.wandb_run.log(info)
            
            # update control attributes
            model.last_eval = episodes_so_far
            model.next_eval += self.eval_frequency

        # if it is time to update the adversary model, do so
        if episodes_so_far >= model.next_switch:
            model.last_switch = episodes_so_far
            model.next_switch += self.switch_frequency

            # update parameters of adversary models
            model.adversary.set_parameters(model.get_parameters(), exact_match=True)

            self.logger.debug("Parameters of adversary network updated.")

        # if training should end, return False to end training
        training_is_finished = episodes_so_far >= self.train_episodes

        return not training_is_finished

    def _train(self):
        # save and evaluate starting model
        self._training_callback()

        callbacks = [
            TrainingCallback(self._training_callback),
            RolloutEndLogger(self.wandb_run, log_lr=self.lr_decay is not None)
        ]

        if self.wandb_run:
            callbacks.append(WandbCallback(gradient_save_freq=0, verbose=0))

        try:
            # train the model
            self.model.learn(
                total_timesteps=REALLY_BIG_INT,
                reset_num_timesteps=False,
                callback=CallbackList(callbacks),
            )

        except KeyboardInterrupt:
            pass

        self.logger.debug(
            f"Training ended at {sum(self.env.get_attr('episodes'))} " f"episodes"
        )

        # save and evaluate final model, if not done yet
        if len(self.win_rates) < self.num_evals:
            self._training_callback()

        # close all envs
        self.env.close()

        for e in self.evaluators:
            e.close()


class FixedAndSelfPlayHybrid(TrainingSession):
    def __init__(
        self,
        task,
        model_builder,
        model_params,
        self_play_env_params,
        fixed_adversary_env_params,
        eval_env_params,
        train_episodes,
        eval_episodes,
        num_evals,
        role,
        switch_frequency,
        path,
        seed,
        num_self_play_envs=1,
        num_fixed_adversary_envs=1,
        lr_decay=None,
        lr_final=0.0,
        cr_decay=None,
        cr_final=0.0,
        wandb_run=None,
    ):
        super(FixedAndSelfPlayHybrid, self).__init__(
            task, model_params, path, seed, wandb_run=wandb_run
        )

        # log start time
        start_time = time.perf_counter()

        # initialize parallel training environments
        self.logger.debug("Initializing training envs...")
        env = []

        num_envs = num_self_play_envs + num_fixed_adversary_envs

        for i in range(num_envs):
            # no overlap between episodes at each concurrent env
            if seed is not None:
                current_seed = seed + (train_episodes // num_envs) * i
            else:
                current_seed = None

            if i < num_self_play_envs:
                env.append(
                    lambda: LOCMBattleSelfPlayEnv(
                        seed=current_seed,
                        play_first=role == "first",
                        alternate_roles=role == "alternate",
                        **self_play_env_params,
                    )
                )
            else:
                env.append(
                    lambda: LOCMBattleSingleEnv(
                        seed=current_seed,
                        play_first=role == "first",
                        alternate_roles=role == "alternate",
                        **fixed_adversary_env_params,
                    )
                )

        # wrap envs in a vectorized env
        self.env: VecEnv3 = DummyVecEnv3(env)
        self._episodes_so_far = 0

        # initialize evaluator
        self.logger.debug("Initializing evaluator...")
        eval_seed = seed + train_episodes if seed is not None else None
        self.evaluators: List[Evaluator] = [
            Evaluator(task, e, eval_episodes, eval_seed, num_envs)
            for e in eval_env_params
        ]

        # build the model
        self.logger.debug("Building the model...")
        self.model = model_builder(self.env, seed, **model_params)
        self.model.adversary = model_builder(self.env, seed, **model_params)

        # initialize parameters of the adversary model accordingly
        self.model.adversary.set_parameters(
            self.model.get_parameters(), exact_match=True
        )

        # set the adversary model as an adversary policy in the self-play envs
        def make_adversary_policy(model):
            def adversary_policy(obs):
                actions, _ = model.adversary.predict(obs)

                return actions

            return adversary_policy

        self.env.set_attr("adversary_policy", make_adversary_policy(self.model))

        # create necessary folders
        os.makedirs(self.path, exist_ok=True)

        # set tensorflow log dir
        self.model.tensorflow_log = self.path

        # save parameters
        self.task = task
        self.train_episodes = train_episodes
        self.eval_episodes = eval_episodes
        self.num_evals = num_evals
        self.eval_frequency = train_episodes / num_evals
        self.switch_frequency = switch_frequency
        self.num_switches = math.ceil(train_episodes / switch_frequency)
        self.eval_adversaries = [
            repr(e["battle_agent"]) for e in eval_env_params
        ]
        self.role = role

        # decay schedule params (episode-based, applied in _training_callback)
        self.lr_decay = lr_decay
        self.lr_initial = float(model_params["learning_rate"])
        self.lr_final = lr_final
        self.cr_decay = cr_decay
        self.cr_initial = float(model_params["cliprange"])
        self.cr_final = cr_final

        # initialize control attributes
        self.model.last_eval, self.model.next_eval = None, 0
        self.model.last_switch, self.model.next_switch = None, self.switch_frequency

        # log end time
        end_time = time.perf_counter()

        self.logger.debug(
            "Finished initializing training session "
            f"({round(end_time - start_time, ndigits=3)}s)."
        )

    def _training_callback(self, _locals=None, _globals=None):
        model = self.model
        if _locals is None or np.any(_locals.get("dones")):
            self._episodes_so_far = sum(self.env.get_attr("episodes"))
        episodes_so_far = self._episodes_so_far

        # Update decay schedules based on episode progress (exact — no timestep estimation needed)
        if self.lr_decay == "linear" or self.cr_decay == "linear":
            progress = min(episodes_so_far / self.train_episodes, 1.0)
            if self.lr_decay == "linear":
                current_lr = self.lr_initial + (self.lr_final - self.lr_initial) * progress
                self.model.lr_schedule = lambda _, lr=current_lr: lr
            if self.cr_decay == "linear":
                current_cr = self.cr_initial + (self.cr_final - self.cr_initial) * progress
                self.model.clip_range = lambda _, cr=current_cr: cr

        # if it is time to evaluate, do so
        if episodes_so_far >= model.next_eval:
            # save model
            model_path = self.path + f"/{episodes_so_far}"

            model.save(model_path, exclude=["adversary"])
            save_model_as_json(model, self.params["activation"], model_path)

            self.logger.debug(f"Saved model at {model_path}.zip/json.")

            # evaluate the model
            self.logger.info(f"Evaluating model ({episodes_so_far} episodes)...")
            start_time = time.perf_counter()

            agent_class = RLBattleAgent
            agent = agent_class(model, deterministic=True)

            for evaluator, eval_adversary in zip(
                self.evaluators, self.eval_adversaries
            ):
                if evaluator.seed_list is None and evaluator.seed is not None:
                    evaluator.seed = self.seed + self.train_episodes

                results = evaluator.run(
                    agent,
                    play_first=self.role == "first",
                    alternate_roles=self.role == "alternate",
                )

                end_time = time.perf_counter()
                self.logger.info(
                    f"Finished evaluating vs {eval_adversary} "
                    f"({round(end_time - start_time, 3)}s). "
                    f"wr: {round(results['win_rate'] * 100, 3)}%. "
                    f"Avg. rew: {results['mean_reward']:.3f}"
                )

                # save the results
                self.checkpoints.append(episodes_so_far)
                self.win_rates.append(results["win_rate"])
                self.win_rates_1p.append(results["win_rate_1p"])
                self.win_rates_2p.append(results["win_rate_2p"])
                self.episode_lengths.append(results["ep_length"])
                self.battle_lengths.append(results["battle_length"])
                self.health_diffs.append(results["health_diff"])
                self.action_histograms.append(results["act_hist"])
                self.turn_manas.append(results["mean_turn_mana"])
                self.turn_hand_sizes.append(results["mean_turn_hand_size"])
                self.lane_board_values.append(results["mean_lane_board_value"])
                self.lane_balances.append(results["mean_lane_balance"])
                self.face_attacks.append(results["mean_face_attacks"])
                self.creature_attacks.append(results["mean_creature_attacks"])
                self.favorable_trades_ratios.append(results["favorable_trades_ratio"])
                self.skipped_dominant_actions.append(results["mean_skipped_dominant_actions"])

                # upload stats to wandb, if enabled
                if self.wandb_run:
                    panel_name = evaluator.panel_name or f"eval_vs_{eval_adversary}"

                    info = dict()

                    info["checkpoint"] = episodes_so_far
                    info[panel_name + "/mean_reward"] = results["mean_reward"]
                    for comp_name, comp_val in results["mean_component_rewards"].items():
                        info[f"{panel_name}/mean_reward_{comp_name}"] = comp_val
                    info[panel_name + "/win_rate"] = results["win_rate"]
                    info[panel_name + "/win_rate_1p"] = results["win_rate_1p"]
                    info[panel_name + "/win_rate_2p"] = results["win_rate_2p"]
                    info[panel_name + "/mean_ep_length"] = results["ep_length"]
                    info[panel_name + "/mean_battle_length"] = results["battle_length"]
                    info[panel_name + "/mean_health_diff"] = results["health_diff"]
                    info[panel_name + "/mean_turn_mana"] = results["mean_turn_mana"]
                    info[panel_name + "/mean_turn_hand_size"] = results["mean_turn_hand_size"]
                    info[panel_name + "/mean_lane_board_value"] = results["mean_lane_board_value"]
                    info[panel_name + "/mean_lane_balance"] = results["mean_lane_balance"]
                    info[panel_name + "/mean_face_attacks"] = results["mean_face_attacks"]
                    info[panel_name + "/mean_creature_attacks"] = results["mean_creature_attacks"]
                    info[panel_name + "/favorable_trades_ratio"] = results["favorable_trades_ratio"]
                    info[panel_name + "/mean_skipped_dominant_actions"] = results["mean_skipped_dominant_actions"]

                    act_hist = results["act_hist"]

                    info[panel_name + "/pass_actions"] = act_hist[0]
                    info[panel_name + "/summon_actions"] = sum(act_hist[1:17])

                    if self.env.get_attr("items", indices=[0])[0]:
                        info[panel_name + "/use_actions"] = sum(act_hist[17:121])
                        info[panel_name + "/attack_actions"] = sum(act_hist[121:])
                    else:
                        info[panel_name + "/attack_actions"] = sum(act_hist[17:])

                    self.wandb_run.log(info)
                    
            # update control attributes
            model.last_eval = episodes_so_far
            model.next_eval += self.eval_frequency

        # if it is time to update the adversary model, do so
        if episodes_so_far >= model.next_switch:
            model.last_switch = episodes_so_far
            model.next_switch += self.switch_frequency

            # update parameters of adversary models
            model.adversary.set_parameters(model.get_parameters(), exact_match=True)

            self.logger.debug("Parameters of adversary network updated.")

        # if training should end, return False to end training
        training_is_finished = episodes_so_far >= self.train_episodes

        return not training_is_finished

    def _train(self):
        # save and evaluate starting model
        self._training_callback()

        callbacks = [
            TrainingCallback(self._training_callback),
            RolloutEndLogger(self.wandb_run, log_lr=self.lr_decay is not None)
        ]

        if self.wandb_run:
            callbacks.append(WandbCallback(gradient_save_freq=0, verbose=0))

        try:
            # train the model
            self.model.learn(
                total_timesteps=REALLY_BIG_INT,
                reset_num_timesteps=False,
                callback=CallbackList(callbacks),
            )

        except KeyboardInterrupt:
            pass

        self.logger.debug(
            f"Training ended at {sum(self.env.get_attr('episodes'))} " f"episodes"
        )

        # save and evaluate final model, if not done yet
        if len(self.win_rates) < self.num_evals:
            self._training_callback()

        # close all envs
        self.env.close()

        for e in self.evaluators:
            e.close()


class Evaluator:
    def __init__(
        self,
        task,
        env_params,
        episodes,
        seed,
        num_envs,
        seed_list=None,
        panel_name=None,
        battle_shuffle_seed=None,
        fixed_battle_shuffle=False,
    ):
        # log start time
        start_time = time.perf_counter()

        # initialize logger
        self.logger = logging.getLogger("{0}.{1}".format(__name__, type(self).__name__))

        # initialize parallel environments
        self.logger.debug("Initializing envs...")

        env_class = LOCMBattleSingleEnv
        self.seed_list = list(seed_list) if seed_list is not None else None
        self.panel_name = panel_name

        if self.seed_list is not None:
            eval_num_envs = 1 if len(self.seed_list) <= 16 else min(num_envs, len(self.seed_list))
            self._seed_chunks = [
                self.seed_list[i::eval_num_envs] for i in range(eval_num_envs)
            ]
            base_shuffle_seed = (
                None
                if fixed_battle_shuffle
                else (0 if battle_shuffle_seed is None else battle_shuffle_seed)
            )
            self.env = [
                partial(
                    env_class,
                    seed=chunk,
                    paired_seed_schedule=True,
                    shuffle_seed_pairs=False,
                    battle_shuffle_seed=(
                        None if fixed_battle_shuffle else base_shuffle_seed + i
                    ),
                    fixed_battle_shuffle=fixed_battle_shuffle,
                    **env_params,
                )
                for i, chunk in enumerate(self._seed_chunks)
            ]
            vec_cls = SubprocVecEnv3 if eval_num_envs > 1 else DummyVecEnv3
        else:
            self._seed_chunks = None
            self.env = [partial(env_class, **env_params) for _ in range(num_envs)]
            vec_cls = SubprocVecEnv3 if num_envs > 1 else DummyVecEnv3

        self.env: VecEnv3 = vec_cls(self.env)

        # save parameters
        self.episodes = episodes
        self.seed = seed
        agent_name = repr(env_params["battle_agent"])

        # log end time
        end_time = time.perf_counter()

        self.logger.debug(
            f"Finished initializing evaluator ({agent_name}) "
            f"({round(end_time - start_time, ndigits=3)}s)."
        )

    def run(self, agent: Agent, play_first=True, alternate_roles=False):
        """
        Evaluates an agent.
        :param agent: (gym_locm.agents.Agent) Agent to be evaluated.
        :param play_first: Whether the agent will be playing first.
        :param alternate_roles: Whether the agent should be alternating
        between playing first and second
        :return: A tuple containing the `win_rate`, the `mean_reward`,
        the `mean_length` and the `action_histogram` of the evaluation episodes.
        """
        # set appropriate seeds
        if self._seed_chunks is not None:
            for i, chunk in enumerate(self._seed_chunks):
                self.env.env_method("seed", chunk, indices=[i])
            n_envs = len(self._seed_chunks)
            if alternate_roles:
                total_pairs = max(1, self.episodes // 2)
                base_pairs, rem = divmod(total_pairs, n_envs)
                target_per_env = [
                    2 * (base_pairs + (1 if i < rem else 0)) for i in range(n_envs)
                ]
            else:
                base_eps, rem = divmod(self.episodes, n_envs)
                target_per_env = [
                    base_eps + (1 if i < rem else 0) for i in range(n_envs)
                ]
        else:
            target_per_env = None
            if self.seed is not None:
                for i in range(self.env.num_envs):
                    current_seed = self.seed
                    current_seed += (self.episodes // self.env.num_envs) * i
                    current_seed -= 1  # resetting the env increases the seed by one

                    self.env.env_method("seed", current_seed, indices=[i])

        # set agent role
        self.env.set_attr("play_first", play_first)
        self.env.set_attr("alternate_roles", alternate_roles)

        # reset the env and agent recurrent state
        observations = self.env.reset()
        agent.reset()
        dones = None

        # initialize metrics
        reward_fns = self.env.get_attr("reward_functions", indices=[0])[0]
        comp_names = _get_reward_component_names(reward_fns)

        episodes_so_far = 0
        episode_wins = [[] for _ in range(self.env.num_envs)]
        episode_wins_1p = [[] for _ in range(self.env.num_envs)]
        episode_wins_2p = [[] for _ in range(self.env.num_envs)]
        episode_rewards = [[0.0] for _ in range(self.env.num_envs)]
        episode_component_rewards = [
            [[0.0] * len(comp_names)] for _ in range(self.env.num_envs)
        ]
        episode_health_diff = [[] for _ in range(self.env.num_envs)]
        episode_lengths = [[0] for _ in range(self.env.num_envs)]
        episode_turns = [[] for _ in range(self.env.num_envs)]
        action_histogram = [0] * self.env.action_space.n

        episode_turn_mana = [[] for _ in range(self.env.num_envs)]
        episode_turn_hand_size = [[] for _ in range(self.env.num_envs)]
        episode_lane_board_value = [[] for _ in range(self.env.num_envs)]
        episode_lane_balance = [[] for _ in range(self.env.num_envs)]
        
        episode_face_attacks = [[0] for _ in range(self.env.num_envs)]
        episode_creature_attacks = [[0] for _ in range(self.env.num_envs)]
        episode_favorable_trades = [[0] for _ in range(self.env.num_envs)]
        episode_skipped_dominant_actions = [[0] for _ in range(self.env.num_envs)]

        # run the episodes
        roles = [
            0 if pf else 1 for pf in self.env.get_attr("play_first")
        ]
        while True:
            # get the agent's action for all parallel envs
            if isinstance(agent, RLAgent):
                actions = agent.act(observations, episode_start=dones)
            else:
                observations = self.env.get_attr("state")
                actions = [agent.act(observation) for observation in observations]

            # perform the action and get the outcome
            observations, rewards, dones, infos = self.env.step(actions)

            # update metrics
            for i in range(self.env.num_envs):
                if target_per_env is not None and len(episode_wins[i]) >= target_per_env[i]:
                    continue

                action_histogram[actions[i]] += 1
                episode_rewards[i][-1] += rewards[i]
                for k, r in enumerate(infos[i]["raw_rewards"]):
                    episode_component_rewards[i][-1][k] += r
                episode_lengths[i][-1] += 1

                if "turn_mana" in infos[i]:
                    episode_turn_mana[i].append(infos[i]["turn_mana"])
                    episode_turn_hand_size[i].append(infos[i]["turn_hand_size"])
                    episode_lane_board_value[i].append(infos[i]["lane0_value"] + infos[i]["lane1_value"])
                    episode_lane_balance[i].append(abs(infos[i]["lane0_value"] - infos[i]["lane1_value"]))
                
                if infos[i].get("skipped_dominant_action"):
                    episode_skipped_dominant_actions[i][-1] += 1
                
                if infos[i].get("face_attack"):
                    episode_face_attacks[i][-1] += 1
                elif infos[i].get("creature_attack"):
                    episode_creature_attacks[i][-1] += 1
                    if infos[i].get("favorable_trade"):
                        episode_favorable_trades[i][-1] += 1

                if dones[i]:
                    win = 1 if infos[i]["winner"] == roles[i] else 0
                    episode_wins[i].append(win)
                    if roles[i] == 0:
                        episode_wins_1p[i].append(win)
                    else:
                        episode_wins_2p[i].append(win)

                    episode_rewards[i].append(0.0)
                    episode_component_rewards[i].append([0.0] * len(comp_names))
                    episode_lengths[i].append(0)
                    episode_turns[i].append(infos[i]["turn"])
                    episode_health_diff[i].append(infos[i]["health_diff"][roles[i]])
                    
                    episode_face_attacks[i].append(0)
                    episode_creature_attacks[i].append(0)
                    episode_favorable_trades[i].append(0)
                    episode_skipped_dominant_actions[i].append(0)

                    if target_per_env is not None:
                        next_pf = self.env.get_attr("play_first", indices=[i])[0]
                        roles[i] = 0 if next_pf else 1
                    elif alternate_roles:
                        roles[i] = 1 - roles[i]

                    episodes_so_far += 1

            # check exiting condition
            if target_per_env is not None:
                if all(len(episode_wins[i]) >= target_per_env[i] for i in range(self.env.num_envs)):
                    break
            elif episodes_so_far >= self.episodes:
                break

        # join all parallel metrics
        all_rewards = [reward for rewards in episode_rewards for reward in rewards[:-1]]
        all_comp_rewards = [
            comp for comps in episode_component_rewards for comp in comps[:-1]
        ]
        all_lengths = [length for lengths in episode_lengths for length in lengths[:-1]]
        all_turns = [turn for turns in episode_turns for turn in turns]
        all_health_diff = [health for health_diffs in episode_health_diff for health in health_diffs]
        all_wins = [win for wins in episode_wins for win in wins]
        all_wins_1p = [win for wins in episode_wins_1p for win in wins]
        all_wins_2p = [win for wins in episode_wins_2p for win in wins]
        
        all_turn_mana = [m for m_list in episode_turn_mana for m in m_list]
        all_turn_hand_size = [s for s_list in episode_turn_hand_size for s in s_list]
        all_lane_board_value = [v for v_list in episode_lane_board_value for v in v_list]
        all_lane_balance = [b for b_list in episode_lane_balance for b in b_list]
        
        all_face_attacks = [fa for fa_list in episode_face_attacks for fa in fa_list[:-1]]
        all_creature_attacks = [ca for ca_list in episode_creature_attacks for ca in ca_list[:-1]]
        all_favorable_trades = [ft for ft_list in episode_favorable_trades for ft in ft_list[:-1]]
        all_skipped_dominant = [sd for sd_list in episode_skipped_dominant_actions for sd in sd_list[:-1]]

        # transform the action histogram in a probability distribution
        action_histogram = [
            action_freq / sum(action_histogram) for action_freq in action_histogram
        ]

        # cap any unsolicited additional episodes
        all_wins = all_wins[: self.episodes]
        all_rewards = all_rewards[: self.episodes]
        all_comp_rewards = all_comp_rewards[: self.episodes]
        all_lengths = all_lengths[: self.episodes]
        all_turns = all_turns[: self.episodes]
        all_health_diff = all_health_diff[: self.episodes]

        mean_component_rewards = {
            name: (mean([c[k] for c in all_comp_rewards]) if all_comp_rewards else 0.0)
            for k, name in enumerate(comp_names)
        }
        
        # calculate derived means safely
        mean_turn_mana = mean(all_turn_mana) if all_turn_mana else 0.0
        mean_turn_hand_size = mean(all_turn_hand_size) if all_turn_hand_size else 0.0
        mean_lane_board_value = mean(all_lane_board_value) if all_lane_board_value else 0.0
        mean_lane_balance = mean(all_lane_balance) if all_lane_balance else 0.0
        
        mean_face_attacks = mean(all_face_attacks) if all_face_attacks else 0.0
        mean_creature_attacks = mean(all_creature_attacks) if all_creature_attacks else 0.0
        favorable_trades_ratio = sum(all_favorable_trades) / sum(all_creature_attacks) if sum(all_creature_attacks) > 0 else 0.0
        mean_skipped_dominant = mean(all_skipped_dominant) if all_skipped_dominant else 0.0
        
        win_rate_1p = mean(all_wins_1p) if all_wins_1p else 0.0
        win_rate_2p = mean(all_wins_2p) if all_wins_2p else 0.0

        return dict(
            win_rate=mean(all_wins),
            win_rate_1p=win_rate_1p,
            win_rate_2p=win_rate_2p,
            mean_reward=mean(all_rewards),
            mean_component_rewards=mean_component_rewards,
            ep_length=mean(all_lengths),
            battle_length=mean(all_turns),
            health_diff=mean(all_health_diff),
            act_hist=action_histogram,
            mean_turn_mana=mean_turn_mana,
            mean_turn_hand_size=mean_turn_hand_size,
            mean_lane_board_value=mean_lane_board_value,
            mean_lane_balance=mean_lane_balance,
            mean_face_attacks=mean_face_attacks,
            mean_creature_attacks=mean_creature_attacks,
            favorable_trades_ratio=favorable_trades_ratio,
            mean_skipped_dominant_actions=mean_skipped_dominant
        )

    def close(self):
        self.env.close()


class TrainingCallback(BaseCallback):
    def __init__(self, callback_func, verbose=0):
        super(TrainingCallback, self).__init__(verbose)

        self.callback_func = callback_func

    def _on_step(self):
        return self.callback_func(self.locals)


class RolloutEndLogger(BaseCallback):
    def __init__(self, wandb_run = None, log_lr=False, initial_episodes=0, verbose=0):
        # initialize logger
        self.rollout_logger = logging.getLogger("{0}.{1}".format(__name__, type(self).__name__))
        
        super(RolloutEndLogger, self).__init__(verbose)

        self.wandb_run = wandb_run
        self.log_lr = log_lr

        self.episode_counter = initial_episodes

    def _on_step(self) -> bool:
        return super()._on_step()

    def _on_rollout_end(self):
        self.log_rollout_stats()
        
        self.log_training_rewards()
        
    def log_rollout_stats(self):
        # log the number of episodes and steps per episode in the rollout that just ended
        all_episodes = sum(self.training_env.get_attr("episodes"))
        n_rollout_steps = self.locals["n_rollout_steps"] * self.training_env.num_envs
        
        rollout_episodes = all_episodes - self.episode_counter
        self.episode_counter = all_episodes

        lr_msg = ""
        if self.log_lr:
            lr_msg = f" with lr={self.model.lr_schedule(1.0)}"

        self.rollout_logger.debug(
            f"Rollout ended; updating policy ({rollout_episodes} episodes, "
            f"{round(n_rollout_steps / rollout_episodes, 2)} steps/episode)"
            f"{lr_msg}."
        )
        
    def log_training_rewards(self):
        # log avg. training rewards at the end of the rollout
        train_mean_reward = np.mean([
            np.mean(rewards[:-1])
            for rewards in self.training_env.env_method("get_episode_rewards")
        ])

        if self.wandb_run:
            reward_fns = self.training_env.get_attr("reward_functions", indices=[0])[0]
            comp_names = _get_reward_component_names(reward_fns)
            all_comp_rewards = self.training_env.env_method(
                "get_episode_component_rewards"
            )

            log_dict = {"train_mean_reward": train_mean_reward}
            for k, comp_name in enumerate(comp_names):
                log_dict[f"train_rewards/{comp_name}"] = np.mean([
                    np.mean([ep_comp[k] for ep_comp in comp_rewards[:-1]])
                    for comp_rewards in all_comp_rewards
                ])

            self.wandb_run.log(log_dict)

        self.rollout_logger.debug(
            f"Model trained for "
            f"{sum(self.model.env.get_attr('episodes'))} episodes. "
            f"Train reward: {train_mean_reward}"
        )

        # reset training env rewards
        for i in range(self.training_env.num_envs):
            self.training_env.set_attr("rewards_single_player", [], indices=[i])
            self.training_env.set_attr("component_rewards_single_player", [], indices=[i])


def save_model_as_json(model, act_fun, path):
    with open(path + ".json", "w") as json_file:
        params = {}

        # create a parameter dictionary
        for label, weights in model.get_parameters()["policy"].items():
            params[label] = weights.tolist()

        # add activation function to it
        params["act_fun"] = act_fun

        # and save into the new file
        json.dump(params, json_file)

