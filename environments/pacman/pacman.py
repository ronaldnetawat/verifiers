"""
Pacman Environment for Verifiers
================================

A multimodal multi-turn environment where the LLM plays Pacman by viewing
screenshots of the game state and outputting actions.

The environment:
1. Captures a screenshot of the current game state
2. Converts it to base64 and sends to the LLM
3. Parses the LLM's action response
4. Executes the action in the game
5. Repeats until game completion

Action Space:
- 0: Nothing (stay in place)
- 1: Up
- 2: Down
- 3: Left
- 4: Right
"""

import base64
import logging
import os
from io import BytesIO

import pygame
from datasets import Dataset
from PIL import Image

import verifiers as vf
from verifiers.types import Messages, State

from game import PacmanGame
from config import (
    ACTION_NOTHING,
    ACTION_UP,
    ACTION_DOWN,
    ACTION_LEFT,
    ACTION_RIGHT,
    REWARD_WIN,
)

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are playing Pacman! Your goal is to eat all the dots while avoiding ghosts.

Game Rules:
- Eat dots to gain points (small dots = 10 points, power pellets = 50 points)
- When you eat a power pellet, you become powered up and can eat ghosts for 200 points
- If a ghost touches you while you're not powered up, you lose
- Eating all dots wins the game

At each turn, you will receive:
1. A screenshot of the current game state
2. Game information (score, position, etc.)

You must respond with an action number inside <action>...</action> tags.

Available Actions:
- 0: Nothing (stay in place)
- 1: Up
- 2: Down
- 3: Left
- 4: Right

Example response format:
Let me analyze the game state. I can see Pacman is near a ghost and there's a power pellet nearby.
I should move up to grab the power pellet.

<action>1</action>
"""


class PacmanVerifiersEnv(vf.MultiTurnEnv):
    """Pacman environment integrated with verifiers for LLM evaluation."""

    def __init__(
        self,
        max_turns: int = 200,
        action_repeat: int = 3,
        screenshot_dir: str = "screenshots",
        **kwargs,
    ):
        """
        Initialize the Pacman verifiers environment.

        Args:
            max_turns: Maximum number of LLM decision turns (default: 200)
            action_repeat: Number of game frames per LLM action (default: 3)
            screenshot_dir: Directory to save screenshots (default: "screenshots")
            **kwargs: Additional arguments passed to MultiTurnEnv
        """
        super().__init__(max_turns=max_turns, **kwargs)
        self.action_repeat = action_repeat
        self.screenshot_dir = screenshot_dir

        # Create screenshots directory if it doesn't exist
        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)

    async def setup_state(self, state: State, **kwargs) -> State:
        """
        Initialize the game state at the start of a rollout.

        This creates a new Pacman game instance and captures the initial screenshot.
        """
        # Initialize Pacman game
        game = PacmanGame()
        game.render()

        # Store game instance in state
        state["game"] = game
        state["game_step"] = 0
        state["screenshots"] = []

        # Capture initial screenshot and convert to base64
        initial_image_b64 = self._capture_and_encode_screenshot(game, state["game_step"])
        state["screenshots"].append(initial_image_b64)

        # Get initial game state text
        game_state_text = self._get_game_state_text(game)
        state["game_state_text"] = game_state_text

        # Add initial game screenshot to the prompt
        initial_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Game started!\n\n{game_state_text}"},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{initial_image_b64}"},
                },
            ],
        }
        state["prompt"].append(initial_message)

        return state

    def _capture_and_encode_screenshot(self, game: PacmanGame, step: int) -> str:
        """
        Capture the current game screen and encode it as base64.

        Args:
            game: The PacmanGame instance
            step: The current game step number

        Returns:
            Base64-encoded PNG image string
        """
        # Get the pygame surface
        pygame_surface = game.screen

        # Convert pygame surface to PIL Image
        # First get the pixel data as a string
        width, height = pygame_surface.get_size()
        pixel_data = pygame.image.tostring(pygame_surface, "RGB")

        # Create PIL Image from the pixel data
        pil_image = Image.frombytes("RGB", (width, height), pixel_data)

        # Convert to base64
        buffer = BytesIO()
        pil_image.save(buffer, format="PNG")
        b64_img = base64.b64encode(buffer.getvalue()).decode("utf-8")

        # Optionally save to file for debugging
        # screenshot_path = os.path.join(
        #     self.screenshot_dir, f"pacman_step_{step:04d}.png"
        # )
        # pil_image.save(screenshot_path)

        return b64_img

    def _get_game_state_text(self, game: PacmanGame) -> str:
        """
        Get a text representation of the current game state.

        Args:
            game: The PacmanGame instance

        Returns:
            Formatted string with game state information
        """
        import numpy as np
        from config import DOT, POWER_PELLET

        dots_remaining = (
            np.sum(game.game_map == DOT) + np.sum(game.game_map == POWER_PELLET)
        )

        state_text = f"""
Game State:
- Score: {game.score}
- Total Reward: {game.total_reward:.2f}
- Steps: {game.steps}
- Dots Remaining: {dots_remaining}
- Powered Up: {game.powered_up}
- Pacman Position: ({game.pacman_x}, {game.pacman_y})
- Ghost Positions: {[(g.x, g.y) for g in game.ghosts]}
"""
        return state_text.strip()

    async def is_completed(self, messages: Messages, state: State, **kwargs) -> bool:
        """
        Check if the game episode is complete.

        The game completes when:
        1. Maximum turns reached
        2. Pacman dies (game_over)
        3. All dots collected (game_won)
        """
        # Check parent class conditions (max turns, prompt too long)
        if await super().is_completed(messages, state, **kwargs):
            return True

        # Check game-specific completion conditions
        game: PacmanGame = state.get("game")
        if game is None:
            return False

        return game.game_over or game.game_won

    async def env_response(
        self, messages: Messages, state: State, **kwargs
    ) -> tuple[Messages, State]:
        """
        Generate environment response after the LLM takes an action.

        This method:
        1. Parses the action from the LLM's response
        2. Executes the action in the game (with action_repeat)
        3. Captures a new screenshot
        4. Returns the updated game state to the LLM

        Args:
            messages: Current conversation messages
            state: Current state including game instance

        Returns:
            Tuple of (new_messages, updated_state)
        """
        game: PacmanGame = state["game"]

        # Parse action from LLM's last response
        action = self._parse_action(messages)

        # Execute action with repeat (multiple game frames per LLM decision)
        total_reward = 0
        done = False
        info = {}

        for _ in range(self.action_repeat):
            if not done:
                observation, reward, done, info = game.step(action)
                total_reward += reward
                game.render()

                if done:
                    break

        # Update state counters
        state["game_step"] += 1

        # Capture new screenshot and encode
        image_b64 = self._capture_and_encode_screenshot(game, state["game_step"])
        state["screenshots"].append(image_b64)

        # Get updated game state text
        game_state_text = self._get_game_state_text(game)
        state["game_state_text"] = game_state_text

        # Create feedback message for the LLM
        feedback = f"""
Action executed: {action} (repeated for {self.action_repeat} frames)
Reward: {total_reward:.2f}

{game_state_text}
"""

        if game.game_over:
            feedback += "\n⚠️ GAME OVER! You were caught by a ghost."
        elif game.game_won:
            feedback += "\n🎉 YOU WIN! All dots collected!"

        # Create message with image and feedback
        env_message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": feedback.strip()},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ]

        return env_message, state

    def _parse_action(self, messages: Messages) -> int:
        """
        Parse the action from the LLM's response.

        Looks for <action>N</action> tags in the last assistant message.
        Defaults to ACTION_NOTHING if parsing fails.

        Args:
            messages: Conversation messages

        Returns:
            Action integer (0-4)
        """
        # Get the last assistant message
        if not messages:
            logger.warning("No messages to parse action from")
            return ACTION_NOTHING

        last_message = messages[-1]
        if last_message["role"] != "assistant":
            logger.warning("Last message is not from assistant")
            return ACTION_NOTHING

        content = last_message.get("content", "")
        if not content:
            logger.warning("Last message has no content")
            return ACTION_NOTHING

        # Parse action using the parser
        parsed_action = self.parser.parse_answer(messages)

        if parsed_action is None:
            logger.warning(
                f"Failed to parse action from response: {content[:100]}. Using ACTION_NOTHING."
            )
            return ACTION_NOTHING

        try:
            action = int(parsed_action)
            if action not in [0, 1, 2, 3, 4]:
                logger.warning(
                    f"Invalid action {action}, must be 0-4. Using ACTION_NOTHING."
                )
                return ACTION_NOTHING
            return action
        except (ValueError, TypeError):
            logger.warning(
                f"Could not convert parsed action to int: {parsed_action}. Using ACTION_NOTHING."
            )
            return ACTION_NOTHING

    async def cleanup_state(self, state: State) -> None:
        """
        Clean up resources when the rollout is complete.

        Closes the pygame window and cleans up game resources.
        """
        game: PacmanGame = state.get("game")
        if game is not None:
            game.close()


def load_environment(
    num_examples: int = 10,
    max_turns: int = 200,
    action_repeat: int = 3,
    screenshot_dir: str = "screenshots",
    **kwargs,
) -> vf.Environment:
    """
    Load the Pacman environment for verifiers evaluation.

    Args:
        num_examples: Number of Pacman games to evaluate (default: 10)
        max_turns: Maximum LLM decision turns per game (default: 200)
        action_repeat: Game frames per LLM action (default: 3)
        screenshot_dir: Directory to save screenshots (default: "screenshots")
        **kwargs: Additional arguments passed to the environment

    Returns:
        PacmanVerifiersEnv instance configured for evaluation
    """
    # Create a simple dataset with multiple game instances
    # Each "example" is a separate Pacman game
    # Note: The actual game prompt with images is added dynamically in setup_state
    dataset = Dataset.from_dict(
        {
            "task_id": [f"pacman_game_{i}" for i in range(num_examples)],
            "prompt": [
                [{"role": "system", "content": SYSTEM_PROMPT}]
                for _ in range(num_examples)
            ],
        }
    )

    # Create parser for extracting actions from <action>...</action> tags
    parser = vf.XMLParser(fields=["action"], answer_field="action")

    # Define reward functions
    def final_score_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward based on final game score (normalized)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Normalize score (typical winning score is ~2000-3000)
        return min(game.score / 3000.0, 1.0)

    def win_reward(parser, completion, answer, state, **kwargs) -> float:
        """Binary reward for winning the game."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        return 1.0 if game.game_won else 0.0

    def survival_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward for surviving longer (normalized by steps)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Normalize by reasonable game length
        return min(game.steps / 500.0, 1.0)

    def efficiency_reward(parser, completion, answer, state, **kwargs) -> float:
        """Reward for winning quickly (lower steps is better)."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        if game.game_won:
            # Reward inversely proportional to steps (max reward at ~100 steps)
            return max(0.0, 1.0 - (game.steps / 500.0))
        return 0.0

    def total_reward_normalized(parser, completion, answer, state, **kwargs) -> float:
        """Normalized total reward from the game."""
        game: PacmanGame = state.get("game")
        if game is None:
            return 0.0
        # Winning reward is 1.0, so normalize by that
        return max(0.0, min(game.total_reward, 1.0))

    # Create rubric with reward functions
    rubric = vf.Rubric(parser=parser)
    rubric.add_reward_func(win_reward, weight=1.0)
    rubric.add_reward_func(final_score_reward, weight=0.3)
    rubric.add_reward_func(survival_reward, weight=0.1)
    rubric.add_reward_func(efficiency_reward, weight=0.2)
    rubric.add_reward_func(total_reward_normalized, weight=0.5)

    # Add format checking reward
    rubric.add_reward_func(parser.get_format_reward_func(), weight=0.1)

    # Create initial prompt with game instructions
    def create_initial_prompt(example: dict) -> Messages:
        """Create the initial prompt with game instructions."""
        return [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]

    # Create environment
    vf_env = PacmanVerifiersEnv(
        dataset=dataset,
        system_prompt=SYSTEM_PROMPT,
        parser=parser,
        rubric=rubric,
        max_turns=max_turns,
        action_repeat=action_repeat,
        screenshot_dir=screenshot_dir,
        **kwargs,
    )

    return vf_env

