"""
Zone-local attention feature extractor — applies Set Attention Blocks (SABs) independently
within each game zone (hand, deck, lanes) without cross-zone attention.
"""
import torch as th
import torch.nn as nn
from gymnasium.spaces import Space

from gym_locm.toolbox.networks.feature_extractors.base import (
    LOCMFeaturesExtractor,
    is_perfect_info_space,
    non_empty_card_mask,
)
from gym_locm.toolbox.networks.attention import SAB, PMA


class ZoneAttnFeaturesExtractor(LOCMFeaturesExtractor):
    def __init__(
        self,
        observation_space: Space,
        card_dim: int = 17,
        player_dim: int = 5,
        creature_dim: int = 17,
        card_emb_dim: int = 32,
        zone_emb_dim: int = 32,
        player_emb_dim: int = 16,
        creature_emb_dim: int = 32,
        lane_emb_dim: int = 64,
        state_emb_dim: int = 128,
    ):
        super().__init__(
            observation_space,
            features_dim=state_emb_dim
        )  # features_dim is used to calculate LSTM input size
        
        self.perfect_info = is_perfect_info_space(observation_space)
        self._card_emb_dim = card_emb_dim
        self._creature_emb_dim = creature_emb_dim
        self._zone_emb_dim = zone_emb_dim
        self._lane_emb_dim = lane_emb_dim
        self._state_emb_dim = state_emb_dim

        self.player_embedding = nn.Sequential(
            nn.Linear(player_dim, player_emb_dim), nn.ReLU(),
            nn.Linear(player_emb_dim, player_emb_dim), nn.ReLU(),
        )

        self.card_embedding = nn.Sequential(
            nn.Linear(card_dim, card_emb_dim), nn.ReLU(),
            nn.Linear(card_emb_dim, card_emb_dim), nn.ReLU(),
        )

        if self.perfect_info:
            deck_slots = observation_space["player_deck"].shape[0]
            self.deck_pos_emb = nn.Parameter(th.randn(1, deck_slots, card_emb_dim) * 0.02)

        self.card_zone_embedding = nn.Sequential(
            SAB(card_emb_dim, zone_emb_dim, num_heads=4, ln=True),
        )

        self.card_zone_pool = PMA(
            dim=zone_emb_dim,
            num_heads=4,
            num_seeds=1,
            ln=True
        )

        self.creature_embedding = nn.Sequential(
            nn.Linear(creature_dim, creature_emb_dim), nn.ReLU(),
            nn.Linear(creature_emb_dim, creature_emb_dim), nn.ReLU(),
        )
        
        self.lane_embedding = nn.Sequential(
            SAB(creature_emb_dim, lane_emb_dim, num_heads=4, ln=True),
        )

        self.lane_pool = PMA(
            dim=lane_emb_dim,
            num_heads=4,
            num_seeds=1,
            ln=True
        )
        
        num_card_zones = 4 if self.perfect_info else 2
        state_input_dim = 2 * player_emb_dim + num_card_zones * zone_emb_dim + 4 * lane_emb_dim
        self.state_embedding = nn.Sequential(
            nn.Linear(state_input_dim, state_emb_dim), nn.ReLU(),
            nn.Linear(state_emb_dim, state_emb_dim), nn.ReLU(),
        )

    @property
    def hand_cards_dim(self) -> int:
        return self._zone_emb_dim
        
    @property
    def creature_tokens_dim(self) -> int:
        return self._lane_emb_dim
        
    @property
    def lane_dim(self) -> int:
        return self._lane_emb_dim
        
    @property
    def state_dim(self) -> int:
        return self._state_emb_dim

    def forward(self, observations) -> dict[str, th.Tensor]:
        # embedding of both players in one batched call
        both_players = th.cat(
            (observations["player_stats"], observations["opponent_stats"]), dim=0
        )
        p, op = self.player_embedding(both_players).chunk(2, dim=0)
        
        if self.perfect_info:
            raw_decks = th.cat(
                (observations["player_deck"], observations["opponent_deck"]), dim=0
            )
            decks_emb = self.card_embedding(raw_decks) + self.deck_pos_emb * non_empty_card_mask(raw_decks)
            decks_cards = self.card_zone_embedding(decks_emb)
            decks_pooled = self.card_zone_pool(decks_cards).squeeze(1)
            p_deck_cards, _ = decks_cards.chunk(2, dim=0)
            p_deck, op_deck = decks_pooled.chunk(2, dim=0)

            raw_hands = th.cat(
                (observations["player_hand"], observations["opponent_hand"]), dim=0
            )
            hands_cards = self.card_zone_embedding(self.card_embedding(raw_hands))
            hands_pooled = self.card_zone_pool(hands_cards).squeeze(1)
            p_hand_cards, _ = hands_cards.chunk(2, dim=0)
            p_hand, op_hand = hands_pooled.chunk(2, dim=0)
        else:
            p_deck_cards = observations["player_deck"]
            
            # embedding of individual deck cards
            p_deck_cards = self.card_embedding(p_deck_cards)
            p_deck_cards = self.card_zone_embedding(p_deck_cards)
            
            # embedding of the whole deck
            p_deck = self.card_zone_pool(p_deck_cards).squeeze(1)

            p_hand_cards = observations["player_hand"]

            # embedding of individual hand cards
            p_hand_cards = self.card_embedding(p_hand_cards)
            p_hand_cards = self.card_zone_embedding(p_hand_cards)
            
            # embedding of the whole hand
            p_hand = self.card_zone_pool(p_hand_cards).squeeze(1)
        
        # batch all 4 lanes [4 * bs, 3, creature_dim] through creature_embedding, SAB, and PMA at once
        all_lanes_in = th.cat((
            observations["player_lane0"],
            observations["player_lane1"],
            observations["opponent_lane0"],
            observations["opponent_lane1"],
        ), dim=0)
        all_lanes_creatures = self.lane_embedding(self.creature_embedding(all_lanes_in))
        all_lanes_pooled = self.lane_pool(all_lanes_creatures).squeeze(1)

        (
            p_lane0_creatures,
            p_lane1_creatures,
            op_lane0_creatures,
            op_lane1_creatures,
        ) = all_lanes_creatures.chunk(4, dim=0)
        p_lane0, p_lane1, op_lane0, op_lane1 = all_lanes_pooled.chunk(4, dim=0)
        
        # embedding of the whole state
        if self.perfect_info:
            state_input = th.cat((
                p, op,
                p_deck, p_hand,
                op_deck, op_hand,
                p_lane0, p_lane1,
                op_lane0, op_lane1
            ), dim=1)
        else:
            state_input = th.cat((
                p, op, 
                p_deck, p_hand, 
                p_lane0, p_lane1, 
                op_lane0, op_lane1
            ), dim=1)
        state = self.state_embedding(state_input)

        embeddings = dict(
            player=p,
            opponent=op,
            deck_cards=p_deck_cards,
            deck=p_deck,
            hand_cards=p_hand_cards,
            hand=p_hand,
            p_lane0_creatures=p_lane0_creatures,
            p_lane0=p_lane0,
            p_lane1_creatures=p_lane1_creatures,
            p_lane1=p_lane1,
            op_lane0_creatures=op_lane0_creatures,
            op_lane0=op_lane0,
            op_lane1_creatures=op_lane1_creatures,
            op_lane1=op_lane1,
            state=state,
            action_mask=observations["action_mask"],
        )
        
        return embeddings
