import pygame
import numpy as np
import random
from config import *

class Ghost:
    """Ghost enemy class"""
    def __init__(self, x, y, color):
        self.start_x = x
        self.start_y = y
        self.x = x
        self.y = y
        self.color = color
        self.direction = random.choice([ACTION_UP, ACTION_DOWN, ACTION_LEFT, ACTION_RIGHT])
        
    def move(self, game_map):
        """Move ghost randomly, avoiding walls"""
        possible_moves = []
        
        # Check all directions
        if game_map[self.y - 1][self.x] != WALL:
            possible_moves.append(ACTION_UP)
        if game_map[self.y + 1][self.x] != WALL:
            possible_moves.append(ACTION_DOWN)
        if game_map[self.y][self.x - 1] != WALL:
            possible_moves.append(ACTION_LEFT)
        if game_map[self.y][self.x + 1] != WALL:
            possible_moves.append(ACTION_RIGHT)
        
        if possible_moves:
            self.direction = random.choice(possible_moves)
            
        # Apply movement
        if self.direction == ACTION_UP:
            self.y -= 1
        elif self.direction == ACTION_DOWN:
            self.y += 1
        elif self.direction == ACTION_LEFT:
            self.x -= 1
        elif self.direction == ACTION_RIGHT:
            self.x += 1
            
    def reset(self):
        """Reset ghost to starting position"""
        self.x = self.start_x
        self.y = self.start_y


class PacmanGame:
    """Main Pacman game class"""
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Pacman Game - RL Environment")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        
        # Initialize game state
        self.reset()
        
    def create_map(self):
        """Create the game map with walls, dots, and power pellets"""
        # Create a more challenging maze (21x21 grid)
        game_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        
        # Add walls around the border
        game_map[0, :] = WALL
        game_map[GRID_SIZE-1, :] = WALL
        game_map[:, 0] = WALL
        game_map[:, GRID_SIZE-1] = WALL
        
        # Create a more complex maze with multiple corridors and dead ends
        # Outer walls
        for i in range(3, 18):
            if i not in [9, 10, 11]:
                game_map[3, i] = WALL
                game_map[17, i] = WALL
        
        for i in range(3, 18):
            if i not in [9, 10, 11]:
                game_map[i, 3] = WALL
                game_map[i, 17] = WALL
        
        # Create central ghost house (smaller)
        for i in range(9, 13):
            for j in range(9, 13):
                game_map[i, j] = WALL
        
        # Add T-shaped corridors
        for i in range(6, 10):
            game_map[6, i] = WALL
            game_map[14, i] = WALL
            game_map[6, GRID_SIZE-1-i] = WALL
            game_map[14, GRID_SIZE-1-i] = WALL
        
        # Vertical walls creating channels
        for i in range(8, 13):
            if i != 10:
                game_map[i, 6] = WALL
                game_map[i, 14] = WALL
        
        # Create L-shaped obstacles
        for i in range(2):
            game_map[5, 5+i] = WALL
            game_map[5+i, 5] = WALL
            game_map[15, 5+i] = WALL
            game_map[15+i, 5] = WALL
            game_map[5, 14+i] = WALL
            game_map[5+i, 15] = WALL
            game_map[15, 14+i] = WALL
            game_map[15+i, 15] = WALL
        
        # Add more challenging wall patterns
        game_map[8, 8] = WALL
        game_map[8, 12] = WALL
        game_map[12, 8] = WALL
        game_map[12, 12] = WALL
        
        # Create dead ends
        game_map[2, 10] = WALL
        game_map[18, 10] = WALL
        game_map[10, 2] = WALL
        game_map[10, 18] = WALL
        
        # Fill with dots (except walls)
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                if game_map[i, j] == EMPTY:
                    game_map[i, j] = DOT
        
        # Add power pellets at corners
        game_map[1, 1] = POWER_PELLET
        game_map[1, GRID_SIZE-2] = POWER_PELLET
        game_map[GRID_SIZE-2, 1] = POWER_PELLET
        game_map[GRID_SIZE-2, GRID_SIZE-2] = POWER_PELLET
        
        return game_map
    
    def reset(self):
        """Reset the game to initial state"""
        self.game_map = self.create_map()
        self.original_map = self.game_map.copy()
        
        # Pacman starting position (bottom center)
        self.pacman_x = GRID_SIZE // 2
        self.pacman_y = GRID_SIZE - 3
        self.pacman_direction = ACTION_RIGHT  # Track direction for mouth orientation
        
        # Create ghosts (in the center)
        self.ghosts = [
            Ghost(9, 10, RED),
            Ghost(11, 10, PINK),
            Ghost(9, 11, CYAN),
            Ghost(11, 11, ORANGE)
        ]
        
        # Game state
        self.score = 0
        self.total_reward = 0
        self.game_over = False
        self.game_won = False
        self.powered_up = False
        self.power_timer = 0
        self.steps = 0
        self.total_dots = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
        
        return self.get_observation()
    
    def get_observation(self):
        """
        Get the current state as an observation.
        Returns a grid representation of the game state.
        """
        # Create observation: combine map with entity positions
        obs = self.game_map.copy()
        
        # Mark Pacman position
        obs_visual = obs.copy()
        obs_visual[self.pacman_y, self.pacman_x] = PACMAN
        
        # Mark ghost positions
        for ghost in self.ghosts:
            obs_visual[ghost.y, ghost.x] = GHOST
        
        return obs_visual
    
    def step(self, action):
        """
        Execute one step in the game.
        
        Args:
            action: Integer representing the action (0-4)
            
        Returns:
            observation: Current game state
            reward: Reward for this step
            done: Whether the game is over
            info: Additional information
        """
        if self.game_over or self.game_won:
            # Return proper info even when game is already over
            dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
            info = {
                'score': self.score,
                'total_reward': self.total_reward,
                'steps': self.steps,
                'dots_remaining': dots_remaining
            }
            return self.get_observation(), 0, True, info
        
        reward = REWARD_STEP  # Small negative reward for each step
        self.steps += 1
        
        # Store previous position
        prev_x, prev_y = self.pacman_x, self.pacman_y
        
        # Move Pacman based on action
        new_x, new_y = self.pacman_x, self.pacman_y
        
        if action == ACTION_UP:
            new_y -= 1
            self.pacman_direction = ACTION_UP
        elif action == ACTION_DOWN:
            new_y += 1
            self.pacman_direction = ACTION_DOWN
        elif action == ACTION_LEFT:
            new_x -= 1
            self.pacman_direction = ACTION_LEFT
        elif action == ACTION_RIGHT:
            new_x += 1
            self.pacman_direction = ACTION_RIGHT
        # ACTION_NOTHING: don't move
        
        # Check if move is valid (not into a wall)
        if self.game_map[new_y, new_x] != WALL:
            self.pacman_x = new_x
            self.pacman_y = new_y
        else:
            # Illegal move - tried to move into a wall
            if action != ACTION_NOTHING:  # Only penalize if actually tried to move
                reward += REWARD_ILLEGAL_MOVE
        
        # Check what Pacman is on
        cell_value = self.game_map[self.pacman_y, self.pacman_x]
        
        if cell_value == DOT:
            reward += REWARD_DOT
            self.score += 10
            self.game_map[self.pacman_y, self.pacman_x] = EMPTY
            
        elif cell_value == POWER_PELLET:
            reward += REWARD_POWER_PELLET
            self.score += 50
            self.game_map[self.pacman_y, self.pacman_x] = EMPTY
            self.powered_up = True
            self.power_timer = POWER_TIME
        
        # Update power-up timer
        if self.powered_up:
            self.power_timer -= 1
            if self.power_timer <= 0:
                self.powered_up = False
        
        # Move ghosts
        for ghost in self.ghosts:
            ghost.move(self.game_map)
        
        # Check collision with ghosts
        for ghost in self.ghosts:
            if self.pacman_x == ghost.x and self.pacman_y == ghost.y:
                if self.powered_up:
                    # Eat ghost
                    reward += REWARD_GHOST
                    self.score += 200
                    ghost.reset()
                else:
                    # Game over
                    reward += REWARD_DEATH
                    self.game_over = True
        
        # Check if all dots are collected
        dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
        if dots_remaining == 0:
            reward += REWARD_WIN
            self.game_won = True
        
        self.total_reward += reward
        
        done = self.game_over or self.game_won
        info = {
            'score': self.score,
            'total_reward': self.total_reward,
            'steps': self.steps,
            'dots_remaining': dots_remaining
        }
        
        return self.get_observation(), reward, done, info
    
    def draw_pacman(self, x, y, color):
        """Draw Pacman with characteristic pie shape"""
        center_x = x * CELL_SIZE + CELL_SIZE // 2
        center_y = y * CELL_SIZE + CELL_SIZE // 2 + 60
        radius = CELL_SIZE // 2 - 2
        
        # Determine mouth angle based on direction
        if self.pacman_direction == ACTION_RIGHT:
            start_angle = 30
            end_angle = 330
        elif self.pacman_direction == ACTION_LEFT:
            start_angle = 210
            end_angle = 510
        elif self.pacman_direction == ACTION_UP:
            start_angle = 120
            end_angle = 420
        elif self.pacman_direction == ACTION_DOWN:
            start_angle = 300
            end_angle = 600
        else:
            start_angle = 30
            end_angle = 330
        
        # Draw Pacman as a pie (circle with a wedge cut out)
        pygame.draw.circle(self.screen, color, (center_x, center_y), radius)
        
        # Draw the mouth (black triangle)
        angle_rad_1 = np.radians(start_angle)
        angle_rad_2 = np.radians(end_angle)
        point1 = (center_x + radius * np.cos(angle_rad_1), 
                  center_y - radius * np.sin(angle_rad_1))
        point2 = (center_x + radius * np.cos(angle_rad_2), 
                  center_y - radius * np.sin(angle_rad_2))
        pygame.draw.polygon(self.screen, BLACK, 
                          [(center_x, center_y), point1, point2])
    
    def draw_ghost(self, x, y, color):
        """Draw ghost with characteristic rounded top and wavy bottom"""
        center_x = x * CELL_SIZE + CELL_SIZE // 2
        top_y = y * CELL_SIZE + 60 + 4
        radius = CELL_SIZE // 2 - 2
        
        # Draw rounded top (semi-circle)
        pygame.draw.circle(self.screen, color, 
                         (center_x, top_y + radius // 2), radius)
        
        # Draw body (rectangle)
        body_rect = pygame.Rect(center_x - radius, top_y + radius // 2,
                               radius * 2, radius)
        pygame.draw.rect(self.screen, color, body_rect)
        
        # Draw wavy bottom (small semi-circles)
        bottom_y = top_y + radius + radius // 2
        wave_width = radius // 2
        for i in range(4):
            wave_x = center_x - radius + wave_width * i + wave_width // 2
            pygame.draw.circle(self.screen, color, (wave_x, bottom_y), wave_width // 2)
        
        # Draw eyes
        eye_radius = 3
        eye_y = top_y + radius // 2
        if self.powered_up:
            # Scared ghost - draw different eyes
            pygame.draw.circle(self.screen, WHITE, (center_x - 4, eye_y), eye_radius)
            pygame.draw.circle(self.screen, WHITE, (center_x + 4, eye_y), eye_radius)
            pygame.draw.circle(self.screen, BLACK, (center_x - 4, eye_y + 2), 1)
            pygame.draw.circle(self.screen, BLACK, (center_x + 4, eye_y + 2), 1)
        else:
            # Normal ghost eyes
            pygame.draw.circle(self.screen, WHITE, (center_x - 4, eye_y), eye_radius)
            pygame.draw.circle(self.screen, WHITE, (center_x + 4, eye_y), eye_radius)
            pygame.draw.circle(self.screen, BLUE, (center_x - 4, eye_y), 2)
            pygame.draw.circle(self.screen, BLUE, (center_x + 4, eye_y), 2)
    
    def render(self):
        """Render the game using pygame"""
        self.screen.fill(BLACK)
        
        # Draw the map
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                x = j * CELL_SIZE
                y = i * CELL_SIZE + 60  # Offset for score display
                
                cell = self.game_map[i, j]
                
                if cell == WALL:
                    pygame.draw.rect(self.screen, BLUE, (x, y, CELL_SIZE, CELL_SIZE))
                elif cell == DOT:
                    pygame.draw.circle(self.screen, WHITE, 
                                     (x + CELL_SIZE // 2, y + CELL_SIZE // 2), 2)
                elif cell == POWER_PELLET:
                    pygame.draw.circle(self.screen, WHITE, 
                                     (x + CELL_SIZE // 2, y + CELL_SIZE // 2), 5)
        
        # Draw Pacman with characteristic shape
        pacman_color = GREEN if self.powered_up else YELLOW
        self.draw_pacman(self.pacman_x, self.pacman_y, pacman_color)
        
        # Draw ghosts with characteristic shapes
        for ghost in self.ghosts:
            ghost_color = BLUE if self.powered_up else ghost.color
            self.draw_ghost(ghost.x, ghost.y, ghost_color)
        
        # Draw score and info
        score_text = self.font.render(f'Score: {self.score}', True, WHITE)
        self.screen.blit(score_text, (10, 10))
        
        reward_text = self.font.render(f'Reward: {self.total_reward}', True, WHITE)
        self.screen.blit(reward_text, (250, 10))
        
        # Draw game over or won message
        if self.game_over:
            game_over_text = self.font.render('GAME OVER!', True, RED)
            self.screen.blit(game_over_text, (SCREEN_WIDTH // 2 - 100, SCREEN_HEIGHT // 2))
        elif self.game_won:
            win_text = self.font.render('YOU WIN!', True, GREEN)
            self.screen.blit(win_text, (SCREEN_WIDTH // 2 - 80, SCREEN_HEIGHT // 2))
        
        pygame.display.flip()
        self.clock.tick(FPS)
    
    def get_random_action(self):
        """Return a random action"""
        return random.randint(0, NUM_ACTIONS - 1)
    
    def close(self):
        """Close the game"""
        pygame.quit()

