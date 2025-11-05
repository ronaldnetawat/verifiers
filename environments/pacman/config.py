# Configuration file for Pacman game

# Screen dimensions
GRID_SIZE = 21  # 21x21 grid (smaller, more focused)
CELL_SIZE = 24  # Each cell is 24x24 pixels
SCREEN_WIDTH = GRID_SIZE * CELL_SIZE
SCREEN_HEIGHT = GRID_SIZE * CELL_SIZE + 60  # Extra space for score

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
BLUE = (0, 0, 255)
RED = (255, 0, 0)
PINK = (255, 184, 255)
CYAN = (0, 255, 255)
ORANGE = (255, 165, 0)
GREEN = (0, 255, 0)

# Game settings
FPS = 5  # Frames per second (slower for better visualization)

# Action space (discrete)
ACTION_NOTHING = 0
ACTION_UP = 1
ACTION_DOWN = 2
ACTION_LEFT = 3
ACTION_RIGHT = 4
NUM_ACTIONS = 5

# Rewards
REWARD_DOT = 0.01
REWARD_POWER_PELLET = 0.05
REWARD_GHOST = 0.2
REWARD_DEATH = -1.0
REWARD_STEP = 0
REWARD_WIN = 1.0
REWARD_ILLEGAL_MOVE = -0.1  # Penalty for trying to move into a wall

# Game elements
WALL = 1
DOT = 2
POWER_PELLET = 3
EMPTY = 0
PACMAN = 4
GHOST = 5

# Ghost settings
NUM_GHOSTS = 4
GHOST_COLORS = [RED, PINK, CYAN, ORANGE]
POWER_TIME = 50  # Number of frames Pacman is powered up