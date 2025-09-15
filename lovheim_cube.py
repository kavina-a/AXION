# fixed_lovheim_cube.py
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
import json
from collections import deque, Counter


class LovheimCube:
    def __init__(self, serotonin: float = 0.5, dopamine: float = 0.5, noradrenaline: float = 0.5):
        # Core neurotransmitter state with better initialization
        self.serotonin = np.clip(serotonin, 0.0, 1.0)
        self.dopamine = np.clip(dopamine, 0.0, 1.0)
        self.noradrenaline = np.clip(noradrenaline, 0.0, 1.0)
        
        # Emotion mapping
        self._emotion_map = {
            (1, 1, 1): "joy", (1, 1, 0): "interest", (0, 1, 1): "surprise", (0, 1, 0): "anger",
            (1, 0, 1): "disgust", (1, 0, 0): "fear", (0, 0, 1): "distress", (0, 0, 0): "shame"
        }
        
        self._emotion_valence = {
            "joy": 1.0, "interest": 0.7, "surprise": 0.3, "anger": -0.4,
            "disgust": -0.6, "fear": -0.8, "distress": -0.9, "shame": -1.0
        }
        
        # ENHANCED TRACKING
        self.history = []
        self.emotion_counts = Counter()
        self.recent_emotions = deque(maxlen=200)  
        self.recent_rewards = deque(maxlen=100)
        self.emotional_transitions = deque(maxlen=1000)  
        
        # BETTER ADAPTIVE PARAMETERS
        self.base_update_rate = 0.08  
        self.homeostasis_rate = 0.001 
        self.reward_scale = 50.0  
        
        # DIVERSITY MECHANISMS - enhanced emotional transitions
        self.diversity_bonus_scale = 0.15  
        self.stagnation_penalty = 0.03    
        self.emotional_momentum = 0.2   
        
        self.stagnation_counters = Counter()
        self.last_emotion = None
        self.emotion_visit_history = Counter()
        
        self._eps = 0.02 
        self._last_bits = {'S': None, 'D': None, 'N': None}
        
        # Performance tracking
        self.adjustment_history = []
        self.diversity_scores = deque(maxlen=100)
        
        self.target_serotonin = 0.55 
        self.target_dopamine = 0.50  
        self.target_noradrenaline = 0.35  

    def get_emotion(self) -> str:
        """Get current emotion with enhanced hysteresis"""
        s_prev, d_prev, n_prev = self._last_bits['S'], self._last_bits['D'], self._last_bits['N']
        
        # More stable bit conversion
        s_bit = self._enhanced_hysteresis_bit(self.serotonin, s_prev, self._eps, 'S')
        d_bit = self._enhanced_hysteresis_bit(self.dopamine, d_prev, self._eps, 'D')
        n_bit = self._enhanced_hysteresis_bit(self.noradrenaline, n_prev, self._eps, 'N')
        
        self._last_bits['S'], self._last_bits['D'], self._last_bits['N'] = s_bit, d_bit, n_bit
        emotion = self._emotion_map[(s_bit, d_bit, n_bit)]
        
        # Track emotional transitions
        if self.last_emotion and self.last_emotion != emotion:
            self.emotional_transitions.append((self.last_emotion, emotion))
        
        self.last_emotion = emotion
        return emotion

    def _enhanced_hysteresis_bit(self, x: float, last: int, eps: float, neurotransmitter: str) -> int:
        """Enhanced hysteresis with adaptive thresholds"""
        if last is None:
            return 1 if x > 0.5 else 0
        
        # Adaptive thresholds based on recent activity
        if neurotransmitter == 'N': 
            upper_thresh = 0.5 + eps * 0.7
            lower_thresh = 0.5 - eps * 1.3
        else:
            upper_thresh = 0.5 + eps
            lower_thresh = 0.5 - eps
        
        if last == 1:
            return 0 if x < lower_thresh else 1
        else:
            return 1 if x > upper_thresh else 0

    def calculate_diversity_bonus(self) -> float:
        """Calculate bonus for emotional diversity"""
        if len(self.recent_emotions) < 20:
            return 0.0
        
        # Count unique emotions in recent history
        unique_recent = len(set(self.recent_emotions))
        max_possible = min(8, len(self.recent_emotions))
        
        # Base diversity score
        diversity_ratio = unique_recent / max_possible
        
        # Bonus for transitions
        transition_bonus = min(len(self.emotional_transitions) / 100.0, 0.5)
        
        # Penalty for stagnation
        current_emotion = self.get_emotion()
        stagnation = self.stagnation_counters.get(current_emotion, 0)
        stagnation_penalty = min(stagnation / 50.0, 0.8)
        
        diversity_bonus = (diversity_ratio + transition_bonus - stagnation_penalty) * self.diversity_bonus_scale
        return np.clip(diversity_bonus, -0.2, 0.3)

    def diagnose_emotional_health(self) -> Dict:
        """Enhanced emotional health diagnosis"""
        if len(self.recent_emotions) < 30:
            return {"status": "insufficient_data", "diversity_score": 0.0}
        
        recent_counts = Counter(self.recent_emotions)
        total_recent = len(self.recent_emotions)
        unique_emotions = len(recent_counts)
        
        # More sophisticated metrics
        max_single_emotion = max(recent_counts.values()) / total_recent * 100
        entropy = -sum((count/total_recent) * np.log2(count/total_recent) for count in recent_counts.values())
        max_entropy = np.log2(min(8, total_recent))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        # Transition diversity
        transition_diversity = len(set(self.emotional_transitions)) if self.emotional_transitions else 0
        
        # Calculate ranges with fixed bug
        if len(self.history) >= 15:
            recent_history = self.history[-15:]
            s_values = [h['serotonin'] for h in recent_history]
            d_values = [h['dopamine'] for h in recent_history]
            n_values = [h['noradrenaline'] for h in recent_history]
            
            s_range = max(s_values) - min(s_values)
            d_range = max(d_values) - min(d_values)
            n_range = max(n_values) - min(n_values)  # BUG FIX: was using d_range
            
            avg_range = (s_range + d_range + n_range) / 3
        else:
            avg_range = 0.0
        
        # Overall health score
        diversity_score = (normalized_entropy + (transition_diversity / 20)) / 2
        
        diagnosis = {
            "status": self._determine_status(normalized_entropy, max_single_emotion, avg_range),
            "diversity_score": diversity_score,
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "unique_emotions": unique_emotions,
            "transition_diversity": transition_diversity,
            "dominant_emotion": max(recent_counts, key=recent_counts.get),
            "dominant_percentage": max_single_emotion,
            "neurotransmitter_range": avg_range,
            "recent_emotion_distribution": dict(recent_counts),
            "needs_intervention": self._needs_intervention(normalized_entropy, max_single_emotion, avg_range)
        }
        
        return diagnosis

    def _determine_status(self, entropy: float, max_percent: float, avg_range: float) -> str:
        """Determine emotional health status"""
        if entropy > 0.8 and max_percent < 60 and avg_range > 0.15:
            return "healthy"
        elif entropy > 0.6 and max_percent < 75:
            return "moderate"
        elif max_percent > 90 or avg_range < 0.05:
            return "stuck"
        else:
            return "developing"

    def _needs_intervention(self, entropy: float, max_percent: float, avg_range: float) -> bool:
        """Determine if intervention is needed"""
        return (entropy < 0.4 or max_percent > 85 or avg_range < 0.08)

    def adaptive_update_parameters(self, diagnosis: Dict):
        if not diagnosis.get("needs_intervention", False):
            # Gradual return to baseline if healthy
            self.base_update_rate = self.base_update_rate * 0.95 + 0.03 * 0.05
            self.homeostasis_rate = self.homeostasis_rate * 0.95 + 0.008 * 0.05
            return
        
        intervention_type = "none"
        dominant = diagnosis["dominant_emotion"]
        entropy = diagnosis["normalized_entropy"]
        
        if dominant in ["shame", "fear", "distress"] and diagnosis["dominant_percentage"] > 80:
            # Escape negative spiral
            self.base_update_rate = min(0.06, self.base_update_rate * 1.3)
            self.homeostasis_rate = min(0.015, self.homeostasis_rate * 1.5)
            self.diversity_bonus_scale = min(0.25, self.diversity_bonus_scale * 1.2)
            intervention_type = "escape_negative"
            
        elif entropy < 0.3:  # Very low diversity
            # Increase exploration
            self.base_update_rate = min(0.08, self.base_update_rate * 1.5)
            self.diversity_bonus_scale = min(0.3, self.diversity_bonus_scale * 1.4)
            self.stagnation_penalty = min(0.05, self.stagnation_penalty * 1.3)
            intervention_type = "increase_exploration"
            
        elif diagnosis["dominant_percentage"] > 85:
            # Break stagnation
            self.homeostasis_rate = min(0.02, self.homeostasis_rate * 1.8)
            self.emotional_momentum = max(0.05, self.emotional_momentum * 0.8)
            intervention_type = "break_stagnation"
        
        self.adjustment_history.append({
            "step": len(self.history),
            "intervention": intervention_type,
            "new_update_rate": self.base_update_rate,
            "new_homeostasis": self.homeostasis_rate,
            "new_diversity_bonus": self.diversity_bonus_scale,
            "diagnosis": diagnosis
        })

    def update_from_rl_event(self, reward: float, value_change: float,
                            action_success: bool, exploration_rate: float = 0.1,
                            event_emotion: str = None, event_intensity: float = None):
        
        prev_emotion = self.get_emotion()
        
        diversity_bonus = self.calculate_diversity_bonus()
        
        self.recent_rewards.append(reward)
        if len(self.recent_rewards) >= 20:
            recent_std = max(np.std(list(self.recent_rewards)), 5.0)  # Minimum scale
            self.reward_scale = np.clip(15.0 + recent_std * 1.5, 10.0, 40.0)
        
        r_norm = np.tanh(reward / self.reward_scale)
        
        update_multiplier = 1.0
        current_emotion = self.get_emotion()
        stagnation_level = self.stagnation_counters.get(current_emotion, 0)
        
        if stagnation_level > 50:  
            update_multiplier = min(1.2 + (stagnation_level - 50) * 0.02, 2.0)  
        
        if r_norm > 0.1:  
            dopamine_delta = self.base_update_rate * r_norm * 0.5 * update_multiplier  
        elif r_norm < -0.1:  
            dopamine_delta = self.base_update_rate * r_norm * 0.3 * update_multiplier  
        else:
            dopamine_delta = 0.0
        
        self.dopamine = self.dopamine * (1 - self.emotional_momentum) + \
                       (self.dopamine + dopamine_delta) * self.emotional_momentum
        
        if action_success and reward > 0:
            serotonin_delta = self.base_update_rate * 0.5 * (1 + max(r_norm, 0) * 0.3) * update_multiplier  # Much more conservative
        elif not action_success:
            serotonin_delta = -self.base_update_rate * 0.3 * (1 + max(-r_norm, 0) * 0.2) * update_multiplier  # Much more conservative
        else:
            serotonin_delta = 0.0
        
        self.serotonin = self.serotonin * (1 - self.emotional_momentum) + \
                        (self.serotonin + serotonin_delta) * self.emotional_momentum
        
        if not action_success or r_norm < -0.2:  
            noradrenaline_delta = self.base_update_rate * 0.3 * (1 + abs(r_norm) * 0.2) * update_multiplier  # Much more conservative
        elif action_success and r_norm > 0.2: 
            noradrenaline_delta = -self.base_update_rate * 0.4 * (1 + r_norm * 0.3) * update_multiplier  # Much more conservative
        else:
            noradrenaline_delta = -self.base_update_rate * 0.05 * update_multiplier  # Gentle relaxation
        
        self.noradrenaline = self.noradrenaline * (1 - self.emotional_momentum) + \
                            (self.noradrenaline + noradrenaline_delta) * self.emotional_momentum
        
        if event_emotion and event_intensity:
            if event_emotion == "surprise" and event_intensity > 0.8:  # Higher threshold
                self.noradrenaline += 0.03 * event_intensity * update_multiplier  # Much smaller
            elif event_emotion in ["fear", "distress"] and event_intensity > 0.7:  # Higher threshold
                self.noradrenaline += 0.04 * event_intensity * update_multiplier  # Much smaller
                self.serotonin -= 0.02 * event_intensity * update_multiplier  # Much smaller
            elif event_emotion == "joy" and event_intensity > 0.7:  # Higher threshold
                self.serotonin += 0.03 * event_intensity * update_multiplier  # Much smaller
                self.dopamine += 0.02 * event_intensity * update_multiplier  # Much smaller
        
        # Enhanced homeostasis with stronger anti-stagnation
        current_emotion = self.get_emotion()
        
        # Update stagnation counters
        self.stagnation_counters[current_emotion] += 1
        # Decay other counters
        for emotion in self.stagnation_counters:
            if emotion != current_emotion:
                self.stagnation_counters[emotion] = max(0, self.stagnation_counters[emotion] - 0.2)
        
        # Calculate dynamic homeostasis rate
        stagnation_level = self.stagnation_counters[current_emotion]
        dynamic_homeostasis = self.homeostasis_rate
        
        # MUCH MORE CONSERVATIVE anti-stagnation for problematic emotions
        if current_emotion in ['fear', 'interest', 'shame', 'distress'] and stagnation_level > 15:  # Higher threshold
            stagnation_multiplier = min(1 + (stagnation_level - 15) * 0.05, 2.5)  # Much more conservative
            dynamic_homeostasis *= stagnation_multiplier
            
            # MUCH WEAKER exploration noise when stuck
            if stagnation_level > 30:  # Higher threshold
                exploration_noise = np.random.normal(0, 0.03, 3)  # Much weaker push
                self.serotonin += exploration_noise[0]
                self.dopamine += exploration_noise[1] 
                self.noradrenaline += exploration_noise[2]
                
        elif stagnation_level > 40:  # Higher threshold for other emotions
            stagnation_multiplier = min(1 + (stagnation_level - 40) * 0.03, 2.0)  # Much more conservative
            dynamic_homeostasis *= stagnation_multiplier
            
            if stagnation_level > 80:  # Much higher threshold
                exploration_noise = np.random.normal(0, 0.02, 3)  # Much weaker noise
                self.serotonin += exploration_noise[0]
                self.dopamine += exploration_noise[1] 
                self.noradrenaline += exploration_noise[2]
        
        # Apply homeostasis toward healthy targets
        self.serotonin = self.serotonin * (1 - dynamic_homeostasis) + \
                        self.target_serotonin * dynamic_homeostasis
        self.dopamine = self.dopamine * (1 - dynamic_homeostasis) + \
                       self.target_dopamine * dynamic_homeostasis
        self.noradrenaline = self.noradrenaline * (1 - dynamic_homeostasis) + \
                            self.target_noradrenaline * dynamic_homeostasis
        
        # MUCH more conservative emotion-specific interventions
        if current_emotion == 'fear' and stagnation_level > 20:  # Higher threshold
            # Force out of fear by boosting serotonin and reducing noradrenaline
            self.serotonin = min(0.9, self.serotonin + 0.05)  # Much smaller boost
            self.noradrenaline = max(0.1, self.noradrenaline - 0.05)  # Much smaller reduction
            
        elif current_emotion == 'interest' and stagnation_level > 25:  # Higher threshold
            # Vary from interest by boosting other neurotransmitters randomly
            if np.random.random() < 0.3:  # 30% chance instead of 70%
                self.serotonin = min(0.9, self.serotonin + 0.03)
                self.noradrenaline = min(0.9, self.noradrenaline + 0.03)
        
        elif current_emotion == 'shame' and stagnation_level > 15:  # Higher threshold
            # Force out of shame by boosting confidence (serotonin/dopamine)
            self.serotonin = min(0.9, self.serotonin + 0.04)
            self.dopamine = min(0.9, self.dopamine + 0.03)
            self.noradrenaline = max(0.1, self.noradrenaline - 0.02)
            
        elif current_emotion == 'distress' and stagnation_level > 20:  # Higher threshold
            # Force out of distress by reducing stress and boosting positivity
            self.noradrenaline = max(0.1, self.noradrenaline - 0.04)
            self.serotonin = min(0.9, self.serotonin + 0.03)
        
        # Additional interventions for other problematic emotions
        elif current_emotion == 'disgust' and stagnation_level > 30:  # Higher threshold
            self.dopamine = min(0.9, self.dopamine + 0.03)  # Much smaller
            self.serotonin = min(0.9, self.serotonin + 0.02)  # Much smaller
        
        # Remove diversity rewards from here - they were causing problems
        
        # STRONGER clamping to prevent extreme values that cause emotional instability
        self.serotonin = np.clip(self.serotonin, 0.1, 0.9)      # Prevent extremes
        self.dopamine = np.clip(self.dopamine, 0.1, 0.9)        # Prevent extremes  
        self.noradrenaline = np.clip(self.noradrenaline, 0.1, 0.9)  # Prevent extremes
        
        # Update tracking
        new_emotion = self.get_emotion()
        self.emotion_counts[new_emotion] += 1
        self.recent_emotions.append(new_emotion)
        
        # Store history
        self.history.append({
            'step': len(self.history),
            'reward': reward,
            'value_change': value_change,
            'action_success': action_success,
            'prev_emotion': prev_emotion,
            'new_emotion': new_emotion,
            'serotonin': self.serotonin,
            'dopamine': self.dopamine,
            'noradrenaline': self.noradrenaline,
            'valence': self.get_emotion_valence(),
            'diversity_bonus': diversity_bonus,
            'stagnation_level': stagnation_level,
            'update_rate': self.base_update_rate,
            'homeostasis_rate': dynamic_homeostasis
        })
        
        # Store diversity score
        if len(self.history) % 10 == 0:  # Every 10 steps
            diagnosis = self.diagnose_emotional_health()
            self.diversity_scores.append(diagnosis['diversity_score'])
        
        # Periodic parameter adjustment
        if len(self.history) % 100 == 0:  # More frequent checks
            diagnosis = self.diagnose_emotional_health()
            self.adaptive_update_parameters(diagnosis)

    # Keep all your existing methods unchanged
    def get_emotion_valence(self) -> float:
        return self._emotion_valence[self.get_emotion()]

    def get_continuous_valence(self) -> float:
        positive = (self.serotonin + self.dopamine) / 2
        negative = self.noradrenaline
        return positive - negative

    def get_state_vector(self) -> np.ndarray:
        return np.array([self.serotonin, self.dopamine, self.noradrenaline])
    
    def get_diversity_reward(self) -> float:
        """Get reward for emotional diversity - MAIN ADDITION"""
        return self.calculate_diversity_bonus()

    def reset(self):
        """Reset with better initialization"""
        # More diverse initialization
        self.serotonin = np.random.uniform(0.35, 0.75)
        self.dopamine = np.random.uniform(0.25, 0.75)
        self.noradrenaline = np.random.uniform(0.2, 0.6)
        
        # Clear tracking
        self.history = []
        self.emotion_counts.clear()
        self.recent_emotions.clear()
        self.recent_rewards.clear()
        self.emotional_transitions.clear()
        self._last_bits = {'S': None, 'D': None, 'N': None}
        self.stagnation_counters.clear()
        self.last_emotion = None
        
        # Reset parameters
        self.base_update_rate = 0.03
        self.homeostasis_rate = 0.008
        self.reward_scale = 25.0
        self.diversity_bonus_scale = 0.15

    def get_diversity_report(self) -> Dict:
        """Enhanced diversity report"""
        diagnosis = self.diagnose_emotional_health()
        
        # Calculate additional metrics
        avg_diversity = np.mean(self.diversity_scores) if self.diversity_scores else 0.0
        recent_diversity = np.mean(list(self.diversity_scores)[-20:]) if len(self.diversity_scores) >= 20 else avg_diversity
        
        return {
            "emotional_health": diagnosis,
            "total_emotions_experienced": len([e for e in self.emotion_counts.values() if e > 0]),
            "emotion_distribution": dict(self.emotion_counts),
            "average_diversity_score": avg_diversity,
            "recent_diversity_score": recent_diversity,
            "total_transitions": len(self.emotional_transitions),
            "unique_transitions": len(set(self.emotional_transitions)),
            "current_parameters": {
                "update_rate": self.base_update_rate,
                "homeostasis_rate": self.homeostasis_rate,
                "reward_scale": self.reward_scale,
                "diversity_bonus": self.diversity_bonus_scale
            },
            "interventions_made": len(self.adjustment_history),
            "last_intervention": self.adjustment_history[-1] if self.adjustment_history else None
        }

    # Keep the rest of your methods unchanged...
    def plot_history(self, save_path: str = None):
        """Plot enhanced history with diversity metrics"""
        if not self.history:
            print("No history to plot")
            return
            
        steps = [h['step'] for h in self.history]
        serotonin_levels = [h['serotonin'] for h in self.history]
        dopamine_levels = [h['dopamine'] for h in self.history]  
        noradrenaline_levels = [h['noradrenaline'] for h in self.history]
        rewards = [h['reward'] for h in self.history]
        emotions = [h['new_emotion'] for h in self.history]
        diversity_bonuses = [h.get('diversity_bonus', 0) for h in self.history]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Neurotransmitter levels
        ax1 = axes[0, 0]
        ax1.plot(steps, serotonin_levels, label='Serotonin', color='blue', alpha=0.8)
        ax1.plot(steps, dopamine_levels, label='Dopamine', color='red', alpha=0.8)
        ax1.plot(steps, noradrenaline_levels, label='Noradrenaline', color='green', alpha=0.8)
        ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.3)
        ax1.set_title('Neurotransmitter Levels Over Time')
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Level (0-1)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Emotions over time
        ax2 = axes[0, 1]
        emotion_codes = {emotion: i for i, emotion in enumerate(self._emotion_map.values())}
        emotion_numeric = [emotion_codes[e] for e in emotions]
        ax2.plot(steps, emotion_numeric, marker='o', markersize=2, alpha=0.7)
        ax2.set_title('Emotional States Over Time')
        ax2.set_xlabel('Step')
        ax2.set_ylabel('Emotion')
        ax2.set_yticks(list(emotion_codes.values()))
        ax2.set_yticklabels(list(emotion_codes.keys()), rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Rewards and diversity bonus
        ax3 = axes[0, 2]
        ax3.plot(steps, rewards, color='orange', alpha=0.7, label='Env Reward')
        ax3.plot(steps, diversity_bonuses, color='purple', alpha=0.7, label='Diversity Bonus')
        ax3.set_title('Rewards Over Time')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('Reward')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Emotion frequency
        ax4 = axes[1, 0]
        emotion_counts = Counter(emotions)
        ax4.bar(emotion_counts.keys(), emotion_counts.values())
        ax4.set_title('Emotion Frequency Distribution')
        ax4.set_xlabel('Emotion')
        ax4.set_ylabel('Count')
        plt.setp(ax4.get_xticklabels(), rotation=45)
        
        # Diversity over time
        ax5 = axes[1, 1]
        if self.diversity_scores:
            diversity_steps = range(10, len(self.history), 10)[:len(self.diversity_scores)]
            ax5.plot(diversity_steps, self.diversity_scores, color='teal', alpha=0.8)
            ax5.set_title('Diversity Score Over Time')
            ax5.set_xlabel('Step')
            ax5.set_ylabel('Diversity Score')
            ax5.grid(True, alpha=0.3)
        
        # Stagnation levels
        ax6 = axes[1, 2]
        if len(self.history) > 50:
            stagnation_data = [h.get('stagnation_level', 0) for h in self.history[-200:]]
            recent_steps = steps[-len(stagnation_data):]
            ax6.plot(recent_steps, stagnation_data, color='red', alpha=0.7)
            ax6.set_title('Recent Stagnation Levels')
            ax6.set_xlabel('Step')
            ax6.set_ylabel('Stagnation Count')
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_history(self, filepath: str):
        with open(filepath, 'w') as f:
            json.dump(self.history, f, indent=2, default=str)
    
    def __str__(self) -> str:
        emotion = self.get_emotion()
        diversity_score = self.diversity_scores[-1] if self.diversity_scores else 0.0
        return f"LovheimCube(emotion={emotion}, S={self.serotonin:.3f}, D={self.dopamine:.3f}, N={self.noradrenaline:.3f}, diversity={diversity_score:.3f})"
    
    def set_emotion_context(self, target_emotion: str, intensity: float = 0.8):
        """Set neurotransmitters to approximately target a specific emotion"""
        # Emotion to neurotransmitter mapping (reverse of _emotion_map)
        emotion_targets = {
            "joy": (0.8, 0.8, 0.8),      # High S, D, N
            "interest": (0.8, 0.8, 0.2), # High S, D, Low N  
            "surprise": (0.2, 0.8, 0.8), # Low S, High D, N
            "anger": (0.2, 0.8, 0.2),    # Low S, High D, Low N
            "disgust": (0.8, 0.2, 0.8),  # High S, Low D, High N
            "fear": (0.8, 0.2, 0.2),     # High S, Low D, N
            "distress": (0.2, 0.2, 0.8), # Low S, D, High N
            "shame": (0.2, 0.2, 0.2)     # Low S, D, N
        }
        
        if target_emotion in emotion_targets:
            target_s, target_d, target_n = emotion_targets[target_emotion]
            
            # Apply intensity scaling (0.5 = neutral, intensity affects how far from neutral)
            neutral = 0.5
            self.serotonin = neutral + intensity * (target_s - neutral)
            self.dopamine = neutral + intensity * (target_d - neutral)  
            self.noradrenaline = neutral + intensity * (target_n - neutral)
            
            # Clip to valid range
            self.serotonin = np.clip(self.serotonin, 0.0, 1.0)
            self.dopamine = np.clip(self.dopamine, 0.0, 1.0)
            self.noradrenaline = np.clip(self.noradrenaline, 0.0, 1.0)