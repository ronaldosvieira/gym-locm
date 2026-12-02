from gym_locm.agents import Agent


class RLAgent(Agent):
    def __init__(self, model, deterministic=False):
        self.model = model
        self.deterministic = deterministic
        self.hidden_states = None

    def seed(self, seed):
        pass

    def reset(self):
        self.hidden_states = None

    def act(self, state, episode_start=None, action_masks=None):
        kwargs = dict(
            state=self.hidden_states,
            episode_start=episode_start,
            deterministic=self.deterministic,
        )
        if action_masks is not None:
            kwargs["action_masks"] = action_masks

        action, self.hidden_states = self.model.predict(state, **kwargs)
        return action


class RLDraftAgent(RLAgent):
    def __init__(self, model, deterministic=True):
        super().__init__(model, deterministic=deterministic)


class RLBattleAgent(RLAgent):
    pass
