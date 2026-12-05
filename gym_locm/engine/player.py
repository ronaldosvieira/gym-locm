from gym_locm.exceptions import EmptyDeckError, FullHandError


class Player:
    __slots__ = (
        'id', 'health', 'base_mana', 'bonus_mana', 'mana', 'next_rune',
        'bonus_draw', 'last_drawn', 'drawn_cards', 'deck', 'hand', 'lanes', 'actions',
    )
    def __init__(self, player_id):
        self.id = player_id

        self.health = 30
        self.base_mana = 0
        self.bonus_mana = 0
        self.mana = 0
        self.next_rune = 25
        self.bonus_draw = 0

        self.last_drawn = 0
        self.drawn_cards = []

        self.deck = []
        self.hand = []
        self.lanes = ([], [])

        self.actions = []

    def clone(self):
        cloned_player = Player.empty_copy()

        cloned_player.id = self.id
        cloned_player.health = self.health
        cloned_player.base_mana = self.base_mana
        cloned_player.bonus_mana = self.bonus_mana
        cloned_player.mana = self.mana
        cloned_player.next_rune = self.next_rune
        cloned_player.bonus_draw = self.bonus_draw

        cloned_player.last_drawn = self.last_drawn
        cloned_player.drawn_cards = [
            card.make_copy(card.instance_id) for card in self.drawn_cards
        ]

        cloned_player.deck = [card.make_copy(card.instance_id) for card in self.deck]
        cloned_player.hand = [card.make_copy(card.instance_id) for card in self.hand]
        cloned_player.lanes = tuple(
            [[card.make_copy(card.instance_id) for card in lane] for lane in self.lanes]
        )

        cloned_player.actions = list(self.actions)

        return cloned_player

    @staticmethod
    def empty_copy():
        class Empty(Player):
            __slots__ = ()
            def __init__(self):
                pass

        new_copy = Empty()
        new_copy.__class__ = Player

        return new_copy
