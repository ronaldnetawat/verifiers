"""
Pacman Game for LLM Agent Control
===================================

This is a version of the Pacman game designed to be controlled by an LLM agent.

Key features:
- Captures a screenshot at each game step
- Accepts action input instead of random actions
- Provides game state information for the LLM to make decisions
- Screenshots are saved to a 'screenshots' directory

How to integrate with an LLM:
1. The game captures a screenshot and saves it
2. Send the screenshot to your LLM agent
3. The LLM returns an action (0-4)
4. Pass that action to the game
5. Repeat

Action Space:
- 0: Nothing (stay in place)
- 1: Up
- 2: Down
- 3: Left
- 4: Right

Controls:
- The game accepts actions via the get_next_action() method
- Press ESC to quit at any time
"""

import pygame
import sys
import os
import numpy as np
from datetime import datetime
from game import PacmanGame
from config import *


class LLMPacmanGame(PacmanGame):
    """Extended Pacman game class for LLM control"""
    
    def __init__(self, screenshot_dir="screenshots", action_repeat=3):
        """
        Initialize the LLM Pacman game.
        
        Args:
            screenshot_dir: Directory to save screenshots
            action_repeat: Number of frames to repeat each action (default: 3)
        """
        super().__init__()
        self.screenshot_dir = screenshot_dir
        self.screenshot_count = 0
        self.action_repeat = action_repeat
        
        # Create screenshots directory if it doesn't exist
        if not os.path.exists(self.screenshot_dir):
            os.makedirs(self.screenshot_dir)
            
    def capture_screenshot(self, step_number=None):
        """
        Capture and save the current game screen as an image.
        
        Args:
            step_number: Optional step number to include in filename
            
        Returns:
            str: Path to the saved screenshot
        """
        if step_number is None:
            step_number = self.screenshot_count
            self.screenshot_count += 1
        
        # Create filename with timestamp and step number
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pacman_step_{step_number:04d}_{timestamp}.png"
        filepath = os.path.join(self.screenshot_dir, filename)
        
        # Save the current screen
        pygame.image.save(self.screen, filepath)
        
        return filepath
    
    def get_game_state_text(self):
        """
        Get a text representation of the current game state.
        This can be sent to the LLM along with the screenshot.
        
        Returns:
            str: Game state information
        """
        dots_remaining = np.sum(self.game_map == DOT) + np.sum(self.game_map == POWER_PELLET)
        
        state_text = f"""
=== Game State ===
Score: {self.score}
Total Reward: {self.total_reward}
Steps: {self.steps}
Dots Remaining: {dots_remaining}
Powered Up: {self.powered_up}
Power Timer: {self.power_timer if self.powered_up else 0}
Pacman Position: ({self.pacman_x}, {self.pacman_y})
Ghost Positions: {[(g.x, g.y) for g in self.ghosts]}
Game Over: {self.game_over}
Game Won: {self.game_won}

Available Actions:
0 - Nothing (stay in place)
1 - Up
2 - Down  
3 - Left
4 - Right
==================
"""
        return state_text
    
    def step_with_screenshot(self, action):
        """
        Execute a step and capture a screenshot.
        
        Args:
            action: Integer representing the action (0-4)
            
        Returns:
            tuple: (observation, reward, done, info, screenshot_path)
        """
        # Execute the step
        observation, reward, done, info = self.step(action)
        
        # Render the game
        self.render()
        
        # Capture screenshot
        screenshot_path = self.capture_screenshot(self.steps)
        
        return observation, reward, done, info, screenshot_path
    
    def step_with_repeat(self, action):
        """
        Execute an action multiple times (action_repeat frames) and capture a screenshot.
        This allows the LLM to make decisions less frequently while the action repeats.
        
        Args:
            action: Integer representing the action (0-4)
            
        Returns:
            tuple: (observation, reward, done, info, screenshot_path)
        """
        total_reward = 0
        done = False
        info = {}
        
        # Repeat the action for the specified number of frames
        for i in range(self.action_repeat):
            if not done:  # Only continue if game is not over
                observation, reward, done, info = self.step(action)
                total_reward += reward
                
                # Render each frame for smooth animation
                self.render()
                
                # If game ends mid-repeat, break out
                if done:
                    break
        
        # Capture screenshot after all repeated actions
        screenshot_path = self.capture_screenshot(self.steps)
        
        return observation, total_reward, done, info, screenshot_path


def run_llm_game(action_repeat=3):
    """
    Main game loop for LLM control.
    This version accepts actions from function calls rather than user input.
    
    Args:
        action_repeat: Number of frames to repeat each action (default: 3)
    """
    game = LLMPacmanGame(action_repeat=action_repeat)
    
    print("=" * 60)
    print("Pacman Game - LLM Agent Control")
    print("=" * 60)
    print("\nThis game is designed to be controlled by an LLM agent.")
    print("\nHow it works:")
    print("1. Game captures a screenshot at each step")
    print("2. You (or your LLM) provide an action (0-4)")
    print(f"3. Game executes the action for {action_repeat} frames")
    print("4. You get to choose the next action")
    print("\nAction Space:")
    print("  0 - Nothing (stay in place)")
    print("  1 - Up")
    print("  2 - Down")
    print("  3 - Left")
    print("  4 - Right")
    print("\nReward Scheme:")
    print(f"  Eat dot: +{REWARD_DOT}")
    print(f"  Eat power pellet: +{REWARD_POWER_PELLET}")
    print(f"  Eat ghost: +{REWARD_GHOST}")
    print(f"  Death: {REWARD_DEATH}")
    print(f"  Step penalty: {REWARD_STEP}")
    print(f"  Win game: +{REWARD_WIN}")
    print(f"  Illegal move: {REWARD_ILLEGAL_MOVE}")
    print(f"\nAction Repeat: Each action repeats for {action_repeat} frames")
    print("=" * 60)
    
    # Capture initial state
    game.render()
    initial_screenshot = game.capture_screenshot(0)
    print(f"\nInitial screenshot saved: {initial_screenshot}")
    print(game.get_game_state_text())
    
    return game


def get_action_from_input():
    """
    Get action from user input (stdin).
    In production, replace this with your LLM API call.
    
    Returns:
        int: Action (0-4) or -1 to quit
    """
    while True:
        try:
            action_input = input("\nEnter action (0-4) or 'q' to quit: ").strip().lower()
            
            if action_input == 'q':
                return -1
            
            action = int(action_input)
            if 0 <= action <= 4:
                return action
            else:
                print("Invalid action! Please enter 0-4.")
        except ValueError:
            print("Invalid input! Please enter a number 0-4 or 'q' to quit.")
        except EOFError:
            return -1


def play_with_manual_actions(action_repeat=3):
    """
    Play the game by manually entering actions.
    This simulates what would happen with an LLM agent.
    
    Args:
        action_repeat: Number of frames to repeat each action (default: 3)
    """
    game = run_llm_game(action_repeat=action_repeat)
    running = True
    done = False
    
    print("\n" + "=" * 60)
    print("Starting game! Enter actions to control Pacman.")
    print(f"Each action will repeat for {action_repeat} frames.")
    print("=" * 60)
    
    while running:
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        if not done:
            # Get action (in production, this would come from your LLM)
            action = get_action_from_input()
            
            if action == -1:
                running = False
                break
            
            # Execute action with repeat and screenshot
            observation, reward, done, info, screenshot_path = game.step_with_repeat(action)
            
            # Print results
            print(f"\n{'='*60}")
            print(f"Action taken: {action}")
            print(f"Reward: {reward}")
            print(f"Screenshot saved: {screenshot_path}")
            print(game.get_game_state_text())
            
            if done:
                print("\n" + "="*60)
                print("GAME OVER!")
                print(f"Final Score: {info['score']}")
                print(f"Total Reward: {info['total_reward']}")
                print(f"Steps: {info['steps']}")
                print(f"Dots Remaining: {info['dots_remaining']}")
                
                if game.game_won:
                    print("Result: YOU WON! 🎉")
                else:
                    print("Result: Game Over")
                print("="*60)
                
                # Ask if want to play again
                play_again = input("\nPlay again? (y/n): ").strip().lower()
                if play_again == 'y':
                    game.reset()
                    game.screenshot_count = 0
                    done = False
                    print("\n" + "="*60)
                    print("New game started!")
                    print("="*60)
                    game.render()
                    initial_screenshot = game.capture_screenshot(0)
                    print(f"Initial screenshot saved: {initial_screenshot}")
                    print(game.get_game_state_text())
                else:
                    running = False
        else:
            # Keep rendering while waiting
            game.render()
    
    game.close()
    print("\nGame closed. Goodbye!")


def play_with_llm_function(get_llm_action_func, action_repeat=3):
    """
    Play the game using a custom function that returns actions.
    This is the function you'll use when integrating with an actual LLM.
    
    Args:
        get_llm_action_func: A function that takes (screenshot_path, game_state_text)
                            and returns an action (0-4)
        action_repeat: Number of frames to repeat each action (default: 3)
    
    Example usage:
        def my_llm_agent(screenshot_path, game_state_text):
            # Send screenshot to LLM API
            # Get response
            # Parse action from response
            return action
        
        play_with_llm_function(my_llm_agent, action_repeat=3)
    """
    game = run_llm_game(action_repeat=action_repeat)
    running = True
    done = False
    
    print("\n" + "=" * 60)
    print("Starting game with LLM agent!")
    print(f"Each action will repeat for {action_repeat} frames.")
    print("=" * 60)
    
    while running:
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        if not done:
            # Get current game state
            game_state = game.get_game_state_text()
            
            # Get last screenshot path (or capture a new one if needed)
            screenshot_path = os.path.join(game.screenshot_dir, 
                                          f"pacman_step_{game.steps:04d}_*.png")
            
            try:
                # Get action from LLM function
                action = get_llm_action_func(screenshot_path, game_state)
                
                # Validate action
                if not isinstance(action, int) or not (0 <= action <= 4):
                    print(f"Invalid action from LLM: {action}. Using ACTION_NOTHING.")
                    action = ACTION_NOTHING
                
                # Execute action with repeat and screenshot
                observation, reward, done, info, screenshot_path = game.step_with_repeat(action)
                
                # Print results
                print(f"\n{'='*60}")
                print(f"Action taken: {action}")
                print(f"Reward: {reward}")
                print(f"Screenshot saved: {screenshot_path}")
                print(game.get_game_state_text())
                
                if done:
                    print("\n" + "="*60)
                    print("GAME OVER!")
                    print(f"Final Score: {info['score']}")
                    print(f"Total Reward: {info['total_reward']}")
                    print(f"Steps: {info['steps']}")
                    
                    if game.game_won:
                        print("Result: YOU WON! 🎉")
                    else:
                        print("Result: Game Over")
                    print("="*60)
                    running = False
                    
            except Exception as e:
                print(f"Error getting action from LLM: {e}")
                running = False
        else:
            # Keep rendering while waiting
            game.render()
    
    game.close()
    print("\nGame closed. Goodbye!")


if __name__ == "__main__":
    """
    Run the game in manual mode.
    To integrate with an LLM, use the play_with_llm_function() instead.
    """
    try:
        # Configure action repeat (how many frames each action repeats)
        # Default is 3 - you can change this to 1, 2, 3, or more
        # - action_repeat=1: Choose action every frame (most frequent)
        # - action_repeat=2: Action repeats for 2 frames
        # - action_repeat=3: Action repeats for 3 frames (default, good balance)
        # - action_repeat=5: Action repeats for 5 frames (less frequent control)
        ACTION_REPEAT = 3
        
        # For manual testing
        play_with_manual_actions(action_repeat=ACTION_REPEAT)
        
        # For LLM integration, uncomment and use:
        # def my_llm_agent(screenshot_path, game_state_text):
        #     # TODO: Send screenshot to your LLM API
        #     # TODO: Parse LLM response to get action (0-4)
        #     # Example: return 1  # Up
        #     pass
        # 
        # play_with_llm_function(my_llm_agent, action_repeat=ACTION_REPEAT)
        
    except KeyboardInterrupt:
        print("\n\nGame interrupted by user. Goodbye!")
        pygame.quit()
        sys.exit(0)

