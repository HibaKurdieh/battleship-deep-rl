
import unittest
import numpy as np
from battleship_env import BattleshipEnv


class TestBattleshipEnv(unittest.TestCase):

    def setUp(self):
        self.env = BattleshipEnv(seed=11)

    def test_reset(self):
        self.env.step(0)
        observation = self.env.reset()

        self.assertEqual(observation.shape, (5, 5))
        self.assertTrue(np.all(observation == 0))
        self.assertEqual(self.env.turns, 0)
        self.assertFalse(self.env.done)
        self.assertEqual(self.env.legal_actions(), list(range(25)))

    def test_ship_placement(self):
        for _ in range(100):
            self.env.reset()
            first, second = self.env._ships

            self.assertEqual(len(first), 3)
            self.assertEqual(len(second), 4)
            self.assertTrue(first.isdisjoint(second))

            for ship in (first, second):
                rows = {r for r, c in ship}
                cols = {c for r, c in ship}

                self.assertTrue(
                    all(0 <= r < 5 and 0 <= c < 5
                        for r, c in ship)
                )

                self.assertTrue(
                    len(rows) == 1 or len(cols) == 1
                )

                # Check that ship squares are consecutive
                self.assertEqual(
                    max(rows) - min(rows) +
                    max(cols) - min(cols) + 1,
                    len(ship)
                )

    def test_miss(self):
        occupied = set().union(*self.env._ships)

        row, col = next(
            (r, c)
            for r in range(5)
            for c in range(5)
            if (r, c) not in occupied
        )

        action = row * 5 + col
        observation, reward, done = self.env.step(action)

        self.assertEqual(reward, -1)
        self.assertEqual(observation[row, col], self.env.MISS)
        self.assertFalse(done)
        self.assertEqual(self.env.turns, 1)
        self.assertNotIn(action, self.env.legal_actions())

    def test_hit(self):
        row, col = next(iter(self.env._ships[0]))

        observation, reward, done = self.env.step(
            row * 5 + col
        )

        self.assertEqual(reward, 5)
        self.assertEqual(observation[row, col], self.env.HIT)
        self.assertFalse(done)

    def test_sink_and_episode_end(self):
        for ship_index, ship in enumerate(self.env._ships):
            squares = sorted(ship)

            for i, (row, col) in enumerate(squares):
                observation, reward, done = self.env.step(
                    row * 5 + col
                )

                last_hit = i == len(squares) - 1

                self.assertEqual(
                    reward, 25 if last_hit else 5
                )

                self.assertEqual(
                    observation[row, col],
                    self.env.SINK if last_hit else self.env.HIT
                )

                self.assertEqual(
                    done, ship_index == 1 and last_hit
                )

        self.assertTrue(self.env.done)
        self.assertEqual(self.env.turns, 7)

        with self.assertRaises(ValueError):
            self.env.step(self.env.legal_actions()[0])

    def test_repeated_action(self):
        self.env.step(0)

        with self.assertRaises(ValueError):
            self.env.step(0)

        self.assertEqual(self.env.turns, 1)
        self.assertNotIn(0, self.env.legal_actions())

    def test_invalid_actions(self):
        for action in (-1, 25, 2.5, '3'):
            with self.subTest(action=action):
                with self.assertRaises(ValueError):
                    self.env.step(action)

        self.assertEqual(self.env.turns, 0)

    def test_observation_is_independent(self):
        observation = self.env.reset()

        observation[0, 0] = 99
        self.assertIn(0, self.env.legal_actions())

        observation, _, _ = self.env.step(0)

        observation[0, 0] = self.env.UNKNOWN
        self.assertNotIn(0, self.env.legal_actions())


if __name__ == "__main__":
    unittest.main(verbosity=2)
