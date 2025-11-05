# Pacman Environment for Verifiers

A multimodal multi-turn environment where LLMs play Pacman by viewing screenshots and outputting actions.

## Overview

This environment integrates a classic Pacman game with the verifiers library, allowing you to evaluate multimodal LLMs on their ability to play Pacman by:
1. Viewing screenshots of the game state
2. Understanding game mechanics (dots, ghosts, power pellets)
3. Making strategic decisions
4. Outputting valid actions

## Installation

```bash
# From the environments/pacman directory
vf-install pacman

# Or manually
cd environments/pacman
uv pip install -e .
```

## Quick Start

### Run Evaluation

```bash
# Run 5 games with GPT-4 Vision
vf-eval pacman -n 5 -m gpt-4o

# Run with specific parameters
vf-eval pacman -n 10 -m gpt-4o --max_turns 200 --action_repeat 3
```

### Manual Testing

You can test the base Pacman game (without verifiers) by running:

```bash
python llm_game.py
```

This allows you to manually enter actions and see how the game behaves.

## Environment Details

### Action Space

The LLM must output actions in `<action>...</action>` XML tags:
- `0`: Nothing (stay in place)
- `1`: Up
- `2`: Down
- `3`: Left
- `4`: Right

### Game Rules

- **Dots**: Small white dots give +10 points each
- **Power Pellets**: Large white dots give +50 points and enable eating ghosts
- **Ghosts**: 4 ghosts that move randomly. Collision results in death unless powered up
- **Powered Up**: After eating a power pellet, Pacman can eat ghosts for +200 points
- **Win Condition**: Collect all dots
- **Lose Condition**: Collision with ghost while not powered up

### Rewards

The environment tracks multiple reward components:

1. **Win Reward** (weight: 1.0): Binary reward for completing the game
2. **Score Reward** (weight: 0.3): Normalized game score (max ~3000)
3. **Survival Reward** (weight: 0.1): Reward for lasting longer
4. **Efficiency Reward** (weight: 0.2): Bonus for winning quickly
5. **Game Reward** (weight: 0.5): Normalized in-game reward
6. **Format Reward** (weight: 0.1): Reward for proper action formatting

### Configuration

Key parameters in `load_environment()`:

- `num_examples`: Number of games to evaluate (default: 10)
- `max_turns`: Maximum LLM decision turns per game (default: 200)
- `action_repeat`: Game frames per LLM action (default: 3)
  - Higher values = LLM makes decisions less frequently
  - `action_repeat=1`: Action every frame (very frequent)
  - `action_repeat=3`: Action every 3 frames (default, good balance)
  - `action_repeat=5`: Action every 5 frames (slower, more challenging)
- `screenshot_dir`: Directory for saving screenshots (default: "screenshots")

## Game Configuration

Core game settings are in `config.py`:

```python
GRID_SIZE = 21          # 21x21 game grid
CELL_SIZE = 24          # 24x24 pixels per cell
FPS = 5                 # 5 frames per second

# Rewards
REWARD_DOT = 0.01
REWARD_POWER_PELLET = 0.05
REWARD_GHOST = 0.2
REWARD_DEATH = -1.0
REWARD_WIN = 1.0
REWARD_ILLEGAL_MOVE = -0.1
REWARD_STEP = 0
```

## Architecture

### Files

- `pacman.py`: Verifiers environment integration (MultiTurnEnv)
- `game.py`: Core Pacman game logic (PacmanGame class)
- `llm_game.py`: Extended game with screenshot capture (LLMPacmanGame)
- `config.py`: Game configuration and constants
- `pyproject.toml`: Package dependencies
- `README.md`: This file

### Class Hierarchy

```
MultiTurnEnv (verifiers)
    └── PacmanVerifiersEnv (pacman.py)
            ├── Uses PacmanGame (game.py)
            └── Handles LLM interaction
```

## How It Works

1. **Initialization** (`setup_state`):
   - Creates a new PacmanGame instance
   - Captures initial screenshot
   - Converts to base64-encoded PNG
   - Sends to LLM with instructions

2. **Each Turn**:
   - LLM receives: Current screenshot + game state text
   - LLM outputs: Action in `<action>N</action>` format
   - Environment: Parses action, executes in game
   - Game: Runs for `action_repeat` frames
   - Environment: Captures new screenshot, sends feedback

3. **Completion**:
   - Game ends when: max_turns reached, Pacman dies, or all dots collected
   - Final rewards calculated based on performance

## Image Encoding

Screenshots are captured using pygame and converted to base64:

```python
pygame_surface → PIL Image → PNG bytes → base64 string → LLM
```

This follows the same pattern as the MMMU environment for multimodal input.

## Example Evaluation Output

```bash
$ vf-eval pacman -n 3 -m gpt-4o

Running evaluation on pacman environment
Model: gpt-4o
Number of examples: 3
Max turns: 200

Game 1: Score=850, Steps=142, Result=Lost
Game 2: Score=2340, Steps=287, Result=Won  🎉
Game 3: Score=1120, Steps=198, Result=Lost

Average Rewards:
  win: 0.333
  score: 0.447
  survival: 0.418
  efficiency: 0.112
  game_reward: 0.389
  Total: 0.623
```

## Troubleshooting

### Pygame Display Issues

If running on a headless server:
```bash
# Use virtual display
export SDL_VIDEODRIVER=dummy
```

### Screenshots Not Saving

The environment captures screenshots but doesn't save them by default (to save API costs). To save screenshots for debugging, uncomment lines in `_capture_and_encode_screenshot()`.

### Action Parsing Fails

The environment expects actions in `<action>N</action>` format. If the LLM doesn't follow this format, it defaults to ACTION_NOTHING (0). Check the format reward to see how often this happens.

## Development

### Running Tests

```bash
# Test the base game
python game.py

# Test with manual actions
python llm_game.py

# Test with verifiers
pytest tests/test_pacman.py  # (if you add tests)
```

### Extending

To modify game mechanics:
- Edit `config.py` for rewards and parameters
- Edit `game.py` for core game logic
- Edit `pacman.py` for LLM interaction

To add new reward functions:
- Add function in `load_environment()` in `pacman.py`
- Register with `rubric.add_reward_func()`

## Performance Tips

1. **action_repeat**: Higher values reduce API calls but make control harder
2. **max_turns**: Set based on your LLM's context window and game complexity
3. **num_examples**: Start with 5-10 games for quick evaluation
4. **Screenshots**: Not saved by default to reduce storage

## Citation

This environment is built on:
- Classic Pacman game mechanics
- pygame for rendering
- verifiers library for LLM evaluation
- Base64 image encoding for multimodal input (following MMMU pattern)

