import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import gymnasium as gym
from typing import Dict, List, Tuple
from collections import deque
from lovheim_cube import LovheimCube
import matplotlib.pyplot as plt

class PolicyNetwork(nn.Module):
    """Neural network for PPO policy with emotion integration"""
    
    def __init__(self, state_dim: int, action_dim: int, emotion_dim: int = 3, hidden_dim: int = 128):
        super(PolicyNetwork, self).__init__()
        
        # State processing layers
        self.state_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Emotion processing layers  
        self.emotion_layers = nn.Sequential(
            nn.Linear(emotion_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        
        combined_dim = hidden_dim // 2 + 16
        
        self.attention = nn.MultiheadAttention(
            embed_dim=combined_dim, 
            num_heads=4,  
            batch_first=True
        )
        
        self.policy_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        self.value_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim // 2),  
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, state, emotion_state):
        batch_size = state.shape[0]
        
        state_features = self.state_layers(state)
        emotion_features = self.emotion_layers(emotion_state)
        
        # Combine features
        combined = torch.cat([state_features, emotion_features], dim=-1)
        
        # Self-attention for better integration
        combined_unsqueezed = combined.unsqueeze(1)  
        attended, _ = self.attention(combined_unsqueezed, combined_unsqueezed, combined_unsqueezed)
        attended = attended.squeeze(1)  
        
        # Residual connection
        combined = combined + attended
        
        policy_logits = self.policy_head(combined)
        value = self.value_head(combined)
        
        return policy_logits, value.squeeze()

class EmotionalPPOAgent:
    """PPO Agent with Lovheim Cube emotional system - Focused Implementation"""
    
    def __init__(self, env, learning_rate: float = 3e-4, gamma: float = 0.99, 
                 eps_clip: float = 0.2, k_epochs: int = 4, emotion_weight: float = 0.1):
        self.env = env
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.emotion_weight = emotion_weight
        
        # Get dimensions
        self.state_dim = env.observation_space.shape[0] if hasattr(env.observation_space, 'shape') else env.observation_space.n
        self.action_dim = env.action_space.n if hasattr(env.action_space, 'n') else env.action_space.shape[0]
        
        # Initialize Lovheim Cube
        self.lovheim = LovheimCube()
        
        # Initialize networks
        self.policy_net = PolicyNetwork(self.state_dim, self.action_dim)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Training tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.emotion_rewards = []
        self.explained_variances = []
        self.policy_losses = []
        self.value_losses = []
        
        # PPO memory
        self.memory = {
            'states': [],
            'actions': [],  
            'rewards': [],
            'emotion_states': [],
            'emotion_rewards': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        # Action diversity tracking
        self.action_counts = np.zeros(self.action_dim)
        self.recent_actions = []
        self.diversity_bonus_weight = 0.1  # Increased from 0.02
        
    def get_emotion_reward(self) -> float:
        """ENHANCED emotion reward with action-emotion alignment scoring"""
        emotion = self.lovheim.get_emotion()
        valence = self.lovheim.get_emotion_valence()
        continuous_valence = self.lovheim.get_continuous_valence()
        
        # Small base reward from emotional state
        base_emotion_reward = 0.05 * (0.5 * valence + 0.5 * continuous_valence)
        
        alignment_reward = 0.0
        if len(self.recent_actions) > 0:
            last_action = self.recent_actions[-1]
            
            # Strong emotion-action alignment scoring
            emotion_action_scores = {
                'joy': {0: 1.0, 1: 1.0, 2: 0.8, 4: 0.8},        # celebrate, thank, express_interest, collaborate
                'anger': {8: 1.0, 6: 0.9, 14: 0.8, 12: 0.7},    # express_anger, public_confrontation, defend, report_authorities
                'disgust': {11: 1.0, 9: 0.8, 12: 0.7},          # express_disgust, withdraw, report_authorities
                'fear': {13: 1.0, 7: 1.0, 9: 0.8},              # escape, seek_help, withdraw
                'surprise': {10: 1.0, 3: 0.9, 2: 0.7},          # show_surprise, investigate, express_interest
                'interest': {3: 1.0, 2: 1.0, 4: 0.9},           # investigate, express_interest, collaborate
                'distress': {7: 1.0, 9: 0.8, 8: 0.7},           # seek_help, withdraw, express_anger
                'shame': {9: 1.0, 13: 0.8, 7: 0.8}              # withdraw, escape, seek_help
            }
            
            if emotion in emotion_action_scores:
                alignment_score = emotion_action_scores[emotion].get(last_action, 0.0)
                alignment_reward = alignment_score * 0.08  # Meaningful reward for appropriate actions
                
                # Penalty for completely inappropriate actions
                if alignment_score == 0.0:
                    alignment_reward = -0.03
        
        # Diversity tracking with smaller impact
        if not hasattr(self, 'emotion_count_tracker'):
            self.emotion_count_tracker = {}
        
        self.emotion_count_tracker[emotion] = self.emotion_count_tracker.get(emotion, 0) + 1
        total_emotions = sum(self.emotion_count_tracker.values())
        
        # Small diversity bonus
        diversity_bonus = 0.0
        if total_emotions > 100:
            emotion_freq = self.emotion_count_tracker[emotion] / total_emotions
            if emotion_freq < 0.05:  # Rare emotion bonus
                diversity_bonus = 0.02
            elif emotion_freq > 0.50:  # Overuse penalty
                diversity_bonus = -0.02
        
        total_reward = base_emotion_reward + alignment_reward + diversity_bonus
        
        # Reasonable bounds - emotions provide meaningful but not overwhelming guidance
        return float(np.clip(total_reward, -0.1, 0.12))
    
    def get_diversity_reward(self) -> float:
        """Reward for using diverse actions"""
        if len(self.recent_actions) < 50:
            return 0.0
            
        # Calculate entropy of recent action distribution
        recent_counts = np.bincount(self.recent_actions[-50:], minlength=self.action_dim)
        probs = recent_counts / np.sum(recent_counts)
        entropy = -np.sum(probs * np.log(probs + 1e-8))
        
        # Max entropy would be log(action_dim)
        max_entropy = np.log(self.action_dim)
        diversity_score = entropy / max_entropy
        
        return diversity_score * 0.5  # Small bonus for diversity

    def select_action(self, state, explore: bool = True):
        """Enhanced action selection with emotion-appropriate action selection"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        emotion_tensor = torch.FloatTensor(self.lovheim.get_state_vector()).unsqueeze(0)
        
        with torch.no_grad():
            policy_logits, value = self.policy_net(state_tensor, emotion_tensor)
        
        # BREAKTHROUGH: EMOTIONAL OVERRIDE SYSTEM
        emotion = self.lovheim.get_emotion()
        
        # Map emotions to appropriate action indices (CORRECTED based on emotion_social_env2.py actions)
        # Actions: [0=celebrate, 1=thank, 2=express_interest, 3=investigate, 4=collaborate, 
        #          5=show_surprise, 6=negotiate, 7=public_confrontation, 8=express_anger,
        #          9=express_disgust, 10=report_authorities, 11=withdraw, 12=seek_help, 13=escape, 14=defend]
        emotion_action_preferences = {
            'joy': [0, 1, 2, 4],           # celebrate, thank, express_interest, collaborate
            'interest': [2, 3, 4],         # express_interest, investigate, collaborate  
            'surprise': [5, 3, 2],         # show_surprise, investigate, express_interest
            'anger': [8, 7, 14],           # express_anger, public_confrontation, defend
            'disgust': [9, 10, 11],        # express_disgust, report_authorities, withdraw
            'fear': [13, 12, 11],          # escape, seek_help, withdraw
            'distress': [12, 11, 8],       # seek_help, withdraw, express_anger
            'shame': [11, 13, 12]          # withdraw, escape, seek_help
        }
        
        # 70% chance to use pure emotional decision, 30% for policy network
        if np.random.random() < 0.7 and emotion in emotion_action_preferences:
            # PURE EMOTIONAL DECISION 
            preferred_actions = emotion_action_preferences[emotion]
            
            # Randomly select from emotionally appropriate actions
            chosen_action = np.random.choice(preferred_actions)
            
            # Return directly without going through policy network
            if explore:
                return chosen_action, 0.0, value.item()  # log_prob=0 since we're overriding
            else:
                return chosen_action, 0.0, value.item()
        
        # Map emotions to appropriate action indices (CORRECTED based on emotion_social_env2.py actions)
        # Actions: [0=celebrate, 1=thank, 2=express_interest, 3=investigate, 4=collaborate, 
        #          5=show_surprise, 6=negotiate, 7=public_confrontation, 8=express_anger,
        #          9=express_disgust, 10=report_authorities, 11=withdraw, 12=seek_help, 13=escape, 14=defend]
        emotion_action_preferences = {
            'joy': [0, 1, 2, 4],           # celebrate, thank, express_interest, collaborate
            'interest': [2, 3, 4],         # express_interest, investigate, collaborate  
            'surprise': [5, 3, 2],         # show_surprise, investigate, express_interest
            'anger': [8, 7, 14],           # express_anger, public_confrontation, defend
            'disgust': [9, 10, 11],        # express_disgust, report_authorities, withdraw
            'fear': [13, 12, 11],          # escape, seek_help, withdraw
            'distress': [12, 11, 8],       # seek_help, withdraw, express_anger
            'shame': [11, 13, 12]          # withdraw, escape, seek_help
        }
        
        # Apply EXTREMELY STRONG emotion-appropriate biasing
        if emotion in emotion_action_preferences:
            preferred_actions = emotion_action_preferences[emotion]
            bias_strength = 15.0  # Massive boost for preferred actions
            
            for action_idx in preferred_actions:
                if action_idx < len(policy_logits[0]):
                    policy_logits[0][action_idx] += bias_strength
        
        # NEW: AGGRESSIVE action masking for extremely inappropriate actions
        # Actions: [0=celebrate, 1=thank, 2=express_interest, 3=investigate, 4=collaborate, 
        #          5=show_surprise, 6=negotiate, 7=public_confrontation, 8=express_anger,
        #          9=express_disgust, 10=report_authorities, 11=withdraw, 12=seek_help, 13=escape, 14=defend]
        inappropriate_actions = {
            'anger': [0, 1, 2, 4],         # Don't celebrate/thank/express_interest/collaborate when angry!
            'fear': [0, 1, 7, 8],          # Don't celebrate/thank/public_confrontation/express_anger when afraid!
            'shame': [0, 1, 7, 8, 2],      # Don't celebrate/thank/confront/express_anger/express_interest when ashamed!
            'joy': [8, 9, 11, 13],         # Don't express anger/disgust/withdraw/escape when joyful!
            'disgust': [0, 1, 2, 4],       # Don't celebrate/thank/express_interest/collaborate when disgusted!
            'distress': [0, 1, 4],         # Don't celebrate/thank/collaborate when distressed!
            'surprise': [0, 8, 11],        # Don't celebrate/express_anger/withdraw for surprise!
            'interest': [8, 9, 11, 13]     # Don't express anger/disgust/withdraw/escape when interested!
        }
        
        if emotion in inappropriate_actions:
            forbidden_actions = inappropriate_actions[emotion]
            for action_idx in forbidden_actions:
                if action_idx < len(policy_logits[0]):
                    policy_logits[0][action_idx] = -float('inf')  # COMPLETELY BLOCK inappropriate actions
                    
            # NEW: Strong penalties for clearly inappropriate actions
            inappropriate_actions = {
                'anger': [0, 1, 2],      # Don't celebrate/thank when angry
                'fear': [0, 1, 8],       # Don't celebrate/thank/express_anger when afraid  
                'shame': [0, 1, 8, 6],   # Don't celebrate/thank/express_anger/confront when ashamed
                'joy': [8, 9, 13],       # Don't be angry/withdraw/escape when joyful
                'disgust': [0, 1, 2],    # Don't celebrate/thank/show_interest when disgusted
                'distress': [0, 1],      # Don't celebrate/thank when distressed
                'surprise': [8, 9],      # Don't be angry/withdraw when surprised
                'interest': [8, 9, 13]   # Don't be angry/withdraw/escape when interested
            }
            
            if emotion in inappropriate_actions:
                for action_idx in inappropriate_actions[emotion]:
                    if action_idx < len(policy_logits[0]):
                        policy_logits[0][action_idx] -= 6.0  # Strong penalty for inappropriate actions
        
        # NEW: Context-aware situation biasing
        # Analyze recent rewards to understand situation type
        recent_reward_avg = np.mean(self.episode_rewards[-5:]) if len(self.episode_rewards) >= 5 else 0
        
        # If in negative situation, strongly boost defensive/help-seeking actions
        if recent_reward_avg < -0.2:
            defensive_actions = [7, 9, 12, 13]  # seek_help, withdraw, report_authorities, escape
            for action_idx in defensive_actions:
                if action_idx < len(policy_logits[0]):
                    policy_logits[0][action_idx] += 6.0  # Doubled from 3.0
        
        # If in positive situation, boost collaborative/positive actions
        elif recent_reward_avg > 0.2:
            positive_actions = [0, 1, 2, 4]  # celebrate, thank, express_interest, collaborate
            for action_idx in positive_actions:
                if action_idx < len(policy_logits[0]):
                    policy_logits[0][action_idx] += 4.0  # Doubled from 2.0
        
        # ENHANCED Anti-stagnation: much stronger penalties for overused actions
        if len(self.recent_actions) > 10:
            action_counts = {}
            for action in self.recent_actions[-20:]:  # Look at last 20 actions
                action_counts[action] = action_counts.get(action, 0) + 1
            
            for action_idx, count in action_counts.items():
                if count > 3:  # Reduced threshold - penalize after 3 uses
                    penalty = -3.0 * (count - 2)  # Much stronger penalty
                    if action_idx < len(policy_logits[0]):
                        policy_logits[0][action_idx] += penalty
        
        # NEW: Adaptive emotion strength based on recent success
        if not hasattr(self, 'recent_appropriateness'):
            self.recent_appropriateness = deque(maxlen=50)
        
        # If we've been making poor choices, increase emotional guidance
        if len(self.recent_appropriateness) > 10:
            recent_success_rate = np.mean(self.recent_appropriateness)
            if recent_success_rate < 0.4:  # If less than 40% appropriate actions
                # Apply even stronger emotional biasing
                if emotion in emotion_action_preferences:
                    for action_idx in emotion_action_preferences[emotion]:
                        if action_idx < len(policy_logits[0]):
                            policy_logits[0][action_idx] += 5.0  # Additional boost
        
        # Enhanced diversity incentive
        if explore and len(self.recent_actions) > 5:
            action_frequencies = np.bincount(self.recent_actions[-15:], minlength=self.action_dim)
            # Boost rare actions more aggressively  
            diversity_boost = torch.FloatTensor(5.0 / (action_frequencies + 0.1))
            policy_logits = policy_logits + 0.5 * diversity_boost.unsqueeze(0)
            
        if explore:
            # Temperature-based exploration
            episode_progress = len(self.episode_rewards) / 10000.0
            temperature = max(0.8, 1.5 - episode_progress)
            policy_logits = policy_logits / temperature
            
            dist = Categorical(F.softmax(policy_logits, dim=-1))
            action = dist.sample()
            log_prob = dist.log_prob(action)
        else:
            # Deterministic action selection
            action = torch.argmax(policy_logits)
            dist = Categorical(F.softmax(policy_logits, dim=-1))
            log_prob = dist.log_prob(action)
        
        # Track action for diversity
        action_int = action.item()
        self.action_counts[action_int] += 1
        self.recent_actions.append(action_int)
        if len(self.recent_actions) > 100:  # Keep last 100 actions
            self.recent_actions.pop(0)
        
        return action_int, log_prob.item(), value.item()
    
    def store_transition(self, state, action, reward, emotion_state, emotion_reward, log_prob, value, done):
        """Store transition in PPO memory"""
        self.memory['states'].append(state)
        self.memory['actions'].append(action)
        self.memory['rewards'].append(reward)
        self.memory['emotion_states'].append(emotion_state)
        self.memory['emotion_rewards'].append(emotion_reward)
        self.memory['log_probs'].append(log_prob)
        self.memory['values'].append(value)
        self.memory['dones'].append(done)
    
    def compute_gae_returns(self, next_value: float, lam: float = 0.95):
        """Compute Generalized Advantage Estimation returns"""
        rewards = np.array(self.memory['rewards'])
        emotion_rewards = np.array(self.memory['emotion_rewards'])
        values = np.array(self.memory['values'])
        dones = np.array(self.memory['dones'])
        
        # Combine environment and emotional rewards
        combined_rewards = rewards + self.emotion_weight * emotion_rewards
        
        # Compute returns and advantages
        returns = np.zeros_like(combined_rewards)
        advantages = np.zeros_like(combined_rewards)
        
        next_val = next_value
        next_advantage = 0
        
        for t in reversed(range(len(combined_rewards))):
            if dones[t]:
                next_val = 0
                next_advantage = 0
                
            delta = combined_rewards[t] + self.gamma * next_val - values[t]
            advantages[t] = delta + self.gamma * lam * next_advantage
            returns[t] = advantages[t] + values[t]
            
            next_val = values[t]
            next_advantage = advantages[t]
        
        return returns, advantages
    
    def update_policy(self, next_value: float = 0.0):
        """Update policy using PPO algorithm with proper bootstrap value.

        Args:
            next_value: Value function estimate for the state following the last
                        transition in memory (0 if the trajectory ended).
        """
        if len(self.memory['states']) < 32:  # Minimum batch size
            return
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(self.memory['states']))
        emotion_states = torch.FloatTensor(np.array(self.memory['emotion_states']))
        actions = torch.LongTensor(self.memory['actions'])
        old_log_probs = torch.FloatTensor(self.memory['log_probs'])
        
        # Compute returns and advantages
        # Use provided bootstrap value for truncated rollouts
        returns, advantages = self.compute_gae_returns(next_value)
        returns = torch.FloatTensor(returns)
        advantages = torch.FloatTensor(advantages)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Calculate explained variance using current value predictions on the batch
        with torch.no_grad():
            _, values_now = self.policy_net(states, emotion_states)
            denom = torch.var(returns)
            if denom.item() > 1e-8:
                explained_var = 1 - torch.var(returns - values_now) / denom
            else:
                explained_var = torch.tensor(0.0)
        self.explained_variances.append(float(explained_var.item()))
        
        # PPO updates
        policy_losses = []
        value_losses = []
        
        for epoch in range(self.k_epochs):
            # Forward pass
            policy_logits, values = self.policy_net(states, emotion_states)
            dist = Categorical(F.softmax(policy_logits, dim=-1))
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy()
            
            # Compute ratio and clipped surrogate
            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Policy loss
            policy_loss = -torch.min(surr1, surr2).mean()
            policy_losses.append(policy_loss.item())
            
            # Value loss
            value_loss = F.mse_loss(values, returns)
            value_losses.append(value_loss.item())
            
            # Entropy bonus for exploration
            entropy_loss = -0.01 * entropy.mean()
            
            # Total loss
            total_loss = policy_loss + 0.5 * value_loss + entropy_loss
            
            # Update
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
            self.optimizer.step()
        
        # Store losses for analysis
        self.policy_losses.append(np.mean(policy_losses))
        self.value_losses.append(np.mean(value_losses))
    
    def clear_memory(self):
        """Clear PPO memory after update"""
        for key in self.memory.keys():
            self.memory[key].clear()
    
    def evaluate(self, num_episodes: int = 10, render: bool = False):
        """Evaluate trained policy deterministically and update an eval Lovheim."""
        eval_rewards = []
        eval_emotions = []

        for _ in range(num_episodes):
            state, info = self.env.reset()
            episode_reward = 0.0
            episode_emotions = []
            eval_lovheim = LovheimCube() # Use a dedicated cube for evaluation

            while True:
                if render:
                    self.env.render()

                # Use the eval_lovheim's state for action selection
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                emotion_tensor = torch.FloatTensor(eval_lovheim.get_state_vector()).unsqueeze(0)
                with torch.no_grad():
                    policy_logits, _ = self.policy_net(state_tensor, emotion_tensor)
                    action = torch.argmax(policy_logits, dim=-1).item()

                state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                base_compat = info.get("base_compatibility", None)
                if base_compat is not None:
                    action_success = base_compat >= 0.5
                else:
                    action_success = reward > 0

                eval_lovheim.update_from_rl_event(
                    reward=reward,
                    value_change=0.0,
                    action_success=action_success,
                    exploration_rate=0.0
                )
                episode_emotions.append(eval_lovheim.get_emotion())

                episode_reward += float(reward)
                if done:
                    break

            eval_rewards.append(episode_reward)
            eval_emotions.extend(episode_emotions)

        return float(np.mean(eval_rewards)), float(np.std(eval_rewards)), eval_emotions
    
    def get_training_metrics(self):
        """Get comprehensive training metrics"""
        if not self.episode_rewards:
            return {}
            
        return {
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'mean_length': np.mean(self.episode_lengths),
            'mean_explained_variance': np.mean(self.explained_variances) if self.explained_variances else 0,
            'mean_policy_loss': np.mean(self.policy_losses) if self.policy_losses else 0,
            'mean_value_loss': np.mean(self.value_losses) if self.value_losses else 0,
            'total_episodes': len(self.episode_rewards),
            'current_emotion': self.lovheim.get_emotion(),
            'current_valence': self.lovheim.get_emotion_valence()
        }
    
    def plot_training_progress(self, save_path: str = None):
        """Plot comprehensive training metrics"""
        if not self.episode_rewards:
            print("No training data to plot")
            return
            
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Emotional PPO Training Progress', fontsize=16, fontweight='bold')
        
        episodes = range(len(self.episode_rewards))
        
        # 1. Episode rewards
        ax = axes[0, 0]
        ax.plot(episodes, self.episode_rewards, alpha=0.6, label='Episode Rewards')
        
        # Moving average
        if len(self.episode_rewards) > 20:
            window = min(50, len(self.episode_rewards) // 4)
            ma = np.convolve(self.episode_rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(self.episode_rewards)), ma, 'r-', linewidth=2, label='Moving Average')
        
        ax.set_title('Training Rewards')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Explained Variance
        ax = axes[0, 1]
        if self.explained_variances:
            ax.plot(self.explained_variances, color='green', linewidth=2)
            ax.axhline(y=0.8, color='red', linestyle='--', alpha=0.7, label='Target (0.8)')
            ax.set_title('Explained Variance')
            ax.set_xlabel('Update')
            ax.set_ylabel('Explained Variance')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 3. Policy and Value Losses
        ax = axes[0, 2]
        if self.policy_losses and self.value_losses:
            updates = range(len(self.policy_losses))
            ax.plot(updates, self.policy_losses, label='Policy Loss', alpha=0.8)
            ax.plot(updates, self.value_losses, label='Value Loss', alpha=0.8)
            ax.set_title('Training Losses')
            ax.set_xlabel('Update')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 4. Episode Lengths
        ax = axes[1, 0]
        ax.plot(episodes, self.episode_lengths, alpha=0.6, color='orange')
        if len(self.episode_lengths) > 20:
            window = min(50, len(self.episode_lengths) // 4)
            ma = np.convolve(self.episode_lengths, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(self.episode_lengths)), ma, 'r-', linewidth=2, label='Moving Average')
        ax.set_title('Episode Lengths')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.grid(True, alpha=0.3)
        
        # 5. Emotional Rewards
        ax = axes[1, 1]
        ax.plot(episodes, self.emotion_rewards, alpha=0.7, color='purple', label='Emotional Reward')
        if len(self.emotion_rewards) > 20:
            window = min(50, len(self.emotion_rewards) // 4)
            ma = np.convolve(self.emotion_rewards, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(self.emotion_rewards)), ma, 'r-', linewidth=2, label='Moving Average')
        ax.set_title('Emotional Rewards')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Emotional Reward')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 6. Performance Distribution
        ax = axes[1, 2]
        ax.hist(self.episode_rewards, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax.axvline(np.mean(self.episode_rewards), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(self.episode_rewards):.2f}')
        ax.set_title('Reward Distribution')
        ax.set_xlabel('Episode Reward')
        ax.set_ylabel('Frequency')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath: str):
        """Save trained model"""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'episode_rewards': self.episode_rewards,
            'explained_variances': self.explained_variances,
            'training_metrics': self.get_training_metrics()
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        checkpoint = torch.load(filepath, weights_only=False, map_location="cpu")
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Model loaded from {filepath}")
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        self.explained_variances = checkpoint.get('explained_variances', [])
        print(f"Model loaded from {filepath}")
