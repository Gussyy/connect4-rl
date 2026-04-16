"""
Connect 4 game environment.
Board: 6 rows x 7 columns. First to connect 4 in a row/column/diagonal wins.
Coins drop to the lowest empty row in the chosen column.
"""
import numpy as np
from typing import Optional, Tuple, List
from src import config


class Connect4:
    """Connect 4 game state."""

    def __init__(self):
        self.board = np.zeros((config.ROWS, config.COLS), dtype=np.int8)
        self.current_player = 1  # 1 or -1
        self.done = False
        self.winner = 0  # 0=ongoing/draw, 1=player1, -1=player2
        self.move_count = 0

    def reset(self) -> np.ndarray:
        """Reset the game and return initial observation."""
        self.__init__()
        return self._get_obs()

    def valid_actions(self) -> List[int]:
        """Return list of valid column indices (not full)."""
        return [c for c in range(config.COLS) if self.board[0, c] == 0]

    def valid_mask(self) -> np.ndarray:
        """Return binary mask of valid columns."""
        return (self.board[0] == 0).astype(np.float32)

    def step(self, col: int) -> Tuple[np.ndarray, float, bool]:
        """
        Drop a coin in the given column.

        Returns:
            obs: Observation from current player's perspective
            reward: +1 win, -1 loss, 0 ongoing, 0.5 draw
            done: Whether game is over
        """
        if self.done:
            return self._get_obs(), 0.0, True

        if col < 0 or col >= config.COLS or self.board[0, col] != 0:
            # Invalid move — lose immediately
            self.done = True
            self.winner = -self.current_player
            return self._get_obs(), -1.0, True

        # Drop coin to lowest empty row
        for row in range(config.ROWS - 1, -1, -1):
            if self.board[row, col] == 0:
                self.board[row, col] = self.current_player
                break

        self.move_count += 1

        # Check win
        if self._check_win(row, col):
            self.done = True
            self.winner = self.current_player
            reward = 1.0
        elif self.move_count >= config.ROWS * config.COLS:
            # Draw
            self.done = True
            self.winner = 0
            reward = 0.5
        else:
            # Small shaping reward (keeps total shaping << sparse signal)
            reward = self._shaping_reward(row, col)

        # Switch player (MUST happen after every move)
        self.current_player *= -1

        return self._get_obs(), reward, self.done

    def _shaping_reward(self, row: int, col: int) -> float:
        """
        Small reward shaping to guide early learning.
        Total shaping per game is ~0.1-0.3, vs sparse reward of 1.0.
        """
        r = 0.0
        player = self.board[row, col]

        # Center control: prefer center columns (small bonus)
        center_dist = abs(col - config.COLS // 2)
        r += (3 - center_dist) * 0.005  # max 0.015 per move

        # Threat bonus: count how many 3-in-a-row we have (almost winning)
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            for sign in [1, -1]:
                for i in range(1, 4):
                    nr, nc = row + dr * i * sign, col + dc * i * sign
                    if 0 <= nr < config.ROWS and 0 <= nc < config.COLS and self.board[nr, nc] == player:
                        count += 1
                    else:
                        break
            if count == 3:
                r += 0.02  # Small threat bonus

        return r

    def _get_obs(self) -> np.ndarray:
        """
        Get observation from current player's perspective.
        Returns: [42 board cells + 1 turn + 7 valid mask] = 50 dim
        Board cells: +1 = my pieces, -1 = opponent pieces, 0 = empty
        """
        # Board from current player's perspective
        board_flat = (self.board * self.current_player).flatten().astype(np.float32)

        # Turn number normalized to [0, 1]
        turn = np.array([self.move_count / (config.ROWS * config.COLS)], dtype=np.float32)

        # Valid actions mask
        mask = self.valid_mask()

        return np.concatenate([board_flat, turn, mask])

    def _check_win(self, row: int, col: int) -> bool:
        """Check if the last move at (row, col) creates a connect-4."""
        player = self.board[row, col]
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]  # horizontal, vertical, 2 diagonals

        for dr, dc in directions:
            count = 1
            # Check in positive direction
            for i in range(1, config.WIN_LENGTH):
                r, c = row + dr * i, col + dc * i
                if 0 <= r < config.ROWS and 0 <= c < config.COLS and self.board[r, c] == player:
                    count += 1
                else:
                    break
            # Check in negative direction
            for i in range(1, config.WIN_LENGTH):
                r, c = row - dr * i, col - dc * i
                if 0 <= r < config.ROWS and 0 <= c < config.COLS and self.board[r, c] == player:
                    count += 1
                else:
                    break
            if count >= config.WIN_LENGTH:
                return True
        return False

    def clone(self) -> 'Connect4':
        """Deep copy the game state."""
        new = Connect4()
        new.board = self.board.copy()
        new.current_player = self.current_player
        new.done = self.done
        new.winner = self.winner
        new.move_count = self.move_count
        return new

    def render(self) -> str:
        """Render the board as a string."""
        symbols = {0: '.', 1: 'X', -1: 'O'}
        lines = []
        lines.append(' '.join(str(i) for i in range(config.COLS)))
        lines.append('-' * (config.COLS * 2 - 1))
        for row in self.board:
            lines.append(' '.join(symbols[cell] for cell in row))
        lines.append('-' * (config.COLS * 2 - 1))
        return '\n'.join(lines)


def random_midgame_state() -> 'Connect4':
    """
    Generate a random valid mid-game board state by playing random moves.
    Used for curriculum learning: train the model to play from any position.
    Returns a game that is NOT done (still playable).
    """
    game = Connect4()
    # Play 2-20 random moves (creates varied mid-game positions)
    num_moves = np.random.randint(2, 21)
    for _ in range(num_moves):
        valid = game.valid_actions()
        if not valid or game.done:
            break
        action = np.random.choice(valid)
        game.step(action)

    # If the game ended during random play, just return a fresh game
    if game.done:
        return Connect4()

    return game


def random_action(game: Connect4) -> int:
    """Pick a random valid action."""
    valid = game.valid_actions()
    return np.random.choice(valid) if valid else 0


def play_game(player1_fn, player2_fn, record=False) -> Tuple[int, Optional[List]]:
    """
    Play a full game between two policy functions.
    Each function takes (observation, valid_mask) and returns column index.

    Returns: (winner, game_log)
        winner: 1 (player1 wins), -1 (player2 wins), 0 (draw)
        game_log: list of (board_str, action) if record=True
    """
    game = Connect4()
    log = [] if record else None
    players = {1: player1_fn, -1: player2_fn}

    while not game.done:
        obs = game._get_obs()
        mask = game.valid_mask()
        player_fn = players[game.current_player]
        action = player_fn(obs, mask)

        if record:
            log.append((game.render(), game.current_player, action))

        game.step(action)

    if record:
        log.append((game.render(), 0, -1))  # Final board state

    return game.winner, log
