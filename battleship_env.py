
import random
import numpy as np


class BattleshipEnv:

    BOARD_SIZE = 5
    SHIP_LENGTHS = (3, 4)

    # Observation encoding
    UNKNOWN = 0
    MISS = -1
    HIT = 1
    SINK = 2

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.reset()

    def _random_ship(self, length):
        """Generate a random horizontal or vertical ship."""

        n = self.BOARD_SIZE

        if self.rng.choice([True, False]):
            # Horizontal placement
            row = self.rng.randrange(n)
            col = self.rng.randrange(n - length + 1)

            return {
                (row, col + i)
                for i in range(length)
            }

        # Vertical placement
        row = self.rng.randrange(n - length + 1)
        col = self.rng.randrange(n)

        return {
            (row + i, col)
            for i in range(length)
        }

    def _place_ships(self):
        """Place both ships using rejection sampling."""

        while True:
            first = self._random_ship(self.SHIP_LENGTHS[0])
            second = self._random_ship(self.SHIP_LENGTHS[1])

            # Reject overlapping placements
            if first.isdisjoint(second):
                return [first, second]

    def reset(self):
        """Start a new episode with randomly placed ships."""

        self._ships = self._place_ships()
        self._hits = set()

        self._observation = np.zeros(
            (self.BOARD_SIZE, self.BOARD_SIZE),
            dtype=np.float32
        )

        self.done = False
        self.turns = 0

        return self._observation.copy()

    def legal_actions(self):
        """Return all squares that have not been fired at."""

        return np.flatnonzero(
            self._observation.ravel() == self.UNKNOWN
        ).tolist()

    def step(self, action):
        """Execute an action and return observation, reward, done."""

        if self.done:
            raise ValueError(
                "Episode has ended. Call reset()."
            )

        if (
            not isinstance(action, (int, np.integer))
            or not 0 <= action < self.BOARD_SIZE ** 2
        ):
            raise ValueError(
                "Action must be an integer from 0 to 24."
            )

        row, col = divmod(action, self.BOARD_SIZE)

        if self._observation[row, col] != self.UNKNOWN:
            raise ValueError(
                "This square has already been fired at."
            )

        position = (row, col)

        # Default result: miss
        reward = -1
        self._observation[row, col] = self.MISS

        # Check whether the shot hits a ship
        for ship in self._ships:

            if position in ship:
                self._hits.add(position)
                self._observation[row, col] = self.HIT

                reward = 5

                # Check whether the entire ship is sunk
                if ship.issubset(self._hits):
                    self._observation[row, col] = self.SINK
                    reward += 20

                break

        self.turns += 1

        # The episode ends when both ships are sunk
        self.done = all(
            ship.issubset(self._hits)
            for ship in self._ships
        )

        return self._observation.copy(), reward, self.done


if __name__ == "__main__":

    env = BattleshipEnv()
    observation = env.reset()

    print("Initial observation:")
    print(observation)

    total_reward = 0

    while not env.done:

        action = random.choice(env.legal_actions())

        observation, reward, done = env.step(action)

        total_reward += reward

        print(
            f"Turn: {env.turns}, "
            f"Action: {action}, "
            f"Reward: {reward}"
        )

    print("\nFinal observation:")
    print(observation)

    print("\nBoth ships sunk!")
    print("Total turns:", env.turns)
    print("Total reward:", total_reward)
