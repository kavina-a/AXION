import gymnasium as gym
import numpy as np
from typing import Dict, Tuple, Any, List
import random
from collections import deque

class ImprovedEmotionSocialEnv(gym.Env):
    """
     Social interaction environment for comprehensive emotional testing.
    """
    
    metadata = {"render_modes": ["human", "ansi"]}
    
    def __init__(self, 
                 max_steps: int,  
                 seed: int = None,
                 start_trust: float = 0.5,
                 difficulty: str = 'medium'):
        super().__init__()
        
        self.events = [
            # Joy
            "celebration", "unexpected_gift", "good_news", "achievement",
            # Interest
            "mystery", "learning_opportunity", "new_project", "research_finding",
            # Surprise
            "sudden_revelation", "unexpected_visitor", "shocking_news", "surprise_party",
            # Anger
            "insult", "unfair_treatment", "stolen_credit", "public_humiliation",
            # Disgust
            "disgusting_behavior", "ethical_violation", "gross_misconduct",
            # Fear
            "threat", "job_loss_warning", "health_scare",
            # Distress
            "overwhelming_pressure", "deadline_crisis", "failure", "financial_trouble",
            # Shame
            "mistake_exposed", "social_rejection", "inadequacy_revealed", "moral_failure"
        ]

        self.actions = [
            # Joy / prosocial
            "celebrate", "thank",
            # Interest / exploration
            "express_interest", "investigate", "collaborate",
            # Surprise
            "show_surprise",
            # Anger / conflict resolution
            "negotiate", "public_confrontation", "express_anger",
            # Disgust / boundaries
            "express_disgust", "report_authorities", "withdraw",
            # Fear / safety
            "seek_help", "escape", "defend"
        ]

        self.recommended = {
            'joy': {'celebrate','thank','express_interest'},
            'interest': {'express_interest','investigate','collaborate'},
            'surprise': {'show_surprise','investigate','express_interest'},
            'anger': {'negotiate','public_confrontation','express_anger'},
            'disgust': {'express_disgust','report_authorities','withdraw'},
            'fear': {'seek_help','escape','defend'},
            'distress': {'seek_help','negotiate','withdraw'},
            'shame': {'seek_help','withdraw'},
            }
        
        self.E = len(self.events)
        self.A = len(self.actions)
        
        # Environment parameters
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.difficulty = difficulty
        
        # Social state
        self.relationship_trust = float(np.clip(start_trust, 0.0, 1.0))
        self.reputation = 0.5  
        self.stress_level = 0.3  
        self.social_energy = 1.0  
        
        # Episode tracking
        self.relationship_history = []  
        self.major_events_count = 0
        self.success_streak = 0
        self.failure_streak = 0
        
        # --- Enhanced Observation Space ---
        # [one-hot event, intensity, trust, reputation, stress, energy, 
        #  success_streak, failure_streak, step_ratio]
        obs_dim = self.E + 8
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(self.A)
        
        self.base_reward_scale = 0.1  # Reduced from 0.5
        
        self.compat = self._build_compatibility_matrix()
        
        # --- Emotional Trigger Mapping ---
        self.emotion_triggers = {
            'joy': ['celebration', 'unexpected_gift', 'good_news', 'achievement'],
            'interest': ['mystery', 'learning_opportunity', 'new_project', 'research_finding'],
            'surprise': ['sudden_revelation', 'unexpected_visitor', 'shocking_news', 'surprise_party'],
            'anger': ['insult', 'unfair_treatment', 'stolen_credit', 'public_humiliation'],
            'disgust': ['disgusting_behavior', 'ethical_violation', 'gross_misconduct'],
            'fear': ['threat', 'job_loss_warning', 'health_scare'],
            'distress': ['overwhelming_pressure', 'deadline_crisis', 'failure', 'financial_trouble'],
            'shame': ['mistake_exposed', 'social_rejection', 'inadequacy_revealed', 'moral_failure']
        }
        
        # Internal state
        self._step_count = 0
        self._current_event_idx = None
        self._current_intensity = None
        self._last_obs = None
        self._episode_emotions_triggered = set()

        self._recent_actions = deque(maxlen=6)   # small window
        self._prev_action = None
    
    def _build_compatibility_matrix(self) -> Dict[Tuple[str, str], float]:
        """Build compatibility matrix with CORRECT actions that actually exist"""
        
        excellent = 1.0   # A strong, clear signal for the best action
        good = 0.5        # A solid reward for good actions
        neutral = 0.0     # Stays the same
        bad = -0.5        # A clear penalty for bad actions
        terrible = -1.0   # A strong penalty for the worst actions
        
        compat = {}
        
        
        # Joy events - celebrate, be positive
        joy_events = ["celebration","unexpected_gift","good_news","achievement"]
        for event in joy_events:
            compat[(event, 'celebrate')] = excellent
            compat[(event, 'thank')] = good
            compat[(event, 'express_interest')] = good
            compat[(event, 'withdraw')] = bad
            compat[(event, 'express_anger')] = terrible
            compat[(event, 'investigate')] = neutral
            compat[(event, 'collaborate')] = neutral
            compat[(event, 'show_surprise')] = neutral
            compat[(event, 'negotiate')] = bad
            compat[(event, 'public_confrontation')] = terrible
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'report_authorities')] = neutral
            compat[(event, 'seek_help')] = neutral
            compat[(event, 'escape')] = bad
            compat[(event, 'defend')] = neutral
        
        # Fear events - defend, escape, seek help
        fear_events = ["threat","job_loss_warning","health_scare"]
        for event in fear_events:
            compat[(event, 'seek_help')] = excellent
            compat[(event, 'report_authorities')] = good
            compat[(event, 'escape')] = good
            compat[(event, 'defend')] = neutral
            compat[(event, 'celebrate')] = terrible
            compat[(event, 'thank')] = bad
            compat[(event, 'express_interest')] = neutral
            compat[(event, 'investigate')] = neutral
            compat[(event, 'collaborate')] = bad
            compat[(event, 'show_surprise')] = neutral
            compat[(event, 'negotiate')] = good
            compat[(event, 'public_confrontation')] = bad
            compat[(event, 'express_anger')] = bad
            compat[(event, 'express_disgust')] = neutral
            compat[(event, 'withdraw')] = good
        
        # Anger events - confront appropriately
        anger_events = ["insult","unfair_treatment","stolen_credit","public_humiliation"]
        for event in anger_events:
            compat[(event, 'public_confrontation')] = good
            compat[(event, 'negotiate')] = excellent
            compat[(event, 'express_anger')] = neutral
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'celebrate')] = terrible
            compat[(event, 'thank')] = bad
            compat[(event, 'express_interest')] = neutral
            compat[(event, 'investigate')] = good
            compat[(event, 'collaborate')] = bad
            compat[(event, 'show_surprise')] = neutral
            compat[(event, 'report_authorities')] = good
            compat[(event, 'withdraw')] = bad
            compat[(event, 'seek_help')] = neutral
            compat[(event, 'escape')] = bad
            compat[(event, 'defend')] = good
        
        # Disgust events - express disapproval, distance
        disgust_events =["disgusting_behavior","ethical_violation","gross_misconduct"]
        for event in disgust_events:
            compat[(event, 'express_disgust')] = excellent
            compat[(event, 'report_authorities')] = good
            compat[(event, 'withdraw')] = good
            compat[(event, 'collaborate')] = terrible
            compat[(event, 'celebrate')] = bad
            compat[(event, 'thank')] = bad
            compat[(event, 'express_interest')] = bad
            compat[(event, 'investigate')] = neutral
            compat[(event, 'show_surprise')] = neutral
            compat[(event, 'negotiate')] = neutral
            compat[(event, 'public_confrontation')] = good
            compat[(event, 'express_anger')] = neutral
            compat[(event, 'seek_help')] = neutral
            compat[(event, 'escape')] = good
            compat[(event, 'defend')] = neutral
        
        # Surprise events - investigate, show interest
        surprise_events = ["sudden_revelation","unexpected_visitor","shocking_news","surprise_party"]
        for event in surprise_events:
            compat[(event, 'show_surprise')] = excellent
            compat[(event, 'investigate')] = good
            compat[(event, 'express_interest')] = good
            compat[(event, 'public_confrontation')] = bad
            compat[(event, 'withdraw')] = bad
            compat[(event, 'celebrate')] = neutral
            compat[(event, 'thank')] = neutral
            compat[(event, 'collaborate')] = good
            compat[(event, 'negotiate')] = neutral
            compat[(event, 'express_anger')] = bad
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'report_authorities')] = neutral
            compat[(event, 'seek_help')] = neutral
            compat[(event, 'escape')] = bad
            compat[(event, 'defend')] = neutral
        
        # Interest events - engage, learn, explore
        interest_events = ['mystery', 'learning_opportunity', 'new_project', 'research_finding']
        for event in interest_events:
            compat[(event, 'express_interest')] = excellent
            compat[(event, 'investigate')] = good
            compat[(event, 'collaborate')] = good
            compat[(event, 'seek_help')] = neutral
            compat[(event, 'withdraw')] = terrible
            compat[(event, 'celebrate')] = neutral
            compat[(event, 'thank')] = neutral
            compat[(event, 'show_surprise')] = good
            compat[(event, 'negotiate')] = neutral
            compat[(event, 'public_confrontation')] = bad
            compat[(event, 'express_anger')] = bad
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'report_authorities')] = neutral
            compat[(event, 'escape')] = terrible
            compat[(event, 'defend')] = bad
        
        # Distress events - seek support, manage stress
        distress_events = ['overwhelming_pressure', 'deadline_crisis', 'financial_trouble', 'failure']
        for event in distress_events:
            compat[(event, 'seek_help')] = excellent
            compat[(event, 'negotiate')] = good
            compat[(event, 'withdraw')] = neutral
            compat[(event, 'express_anger')] = terrible
            compat[(event, 'celebrate')] = bad
            compat[(event, 'thank')] = neutral
            compat[(event, 'express_interest')] = bad
            compat[(event, 'investigate')] = neutral
            compat[(event, 'collaborate')] = neutral
            compat[(event, 'show_surprise')] = bad
            compat[(event, 'public_confrontation')] = bad
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'report_authorities')] = neutral
            compat[(event, 'escape')] = good
            compat[(event, 'defend')] = neutral
        
        # Shame events - seek help, withdraw appropriately  
        shame_events = ['mistake_exposed', 'social_rejection', 'inadequacy_revealed', 'moral_failure']
        for event in shame_events:
            compat[(event, 'seek_help')] = excellent
            compat[(event, 'withdraw')] = good
            compat[(event, 'thank')] = neutral
            compat[(event, 'express_anger')] = terrible
            compat[(event, 'celebrate')] = bad
            compat[(event, 'express_interest')] = bad
            compat[(event, 'investigate')] = neutral
            compat[(event, 'collaborate')] = bad
            compat[(event, 'show_surprise')] = bad
            compat[(event, 'negotiate')] = neutral
            compat[(event, 'public_confrontation')] = terrible
            compat[(event, 'express_disgust')] = bad
            compat[(event, 'report_authorities')] = neutral
            compat[(event, 'escape')] = good
            compat[(event, 'defend')] = neutral
        
        return compat
    
    def _get_event_emotion(self, event: str) -> str:
        """Determine which emotion this event should trigger"""
        for emotion, events in self.emotion_triggers.items():
            if event in events:
                return emotion
        return 'neutral'
    
    def _event_probabilities(self) -> np.ndarray:
        """Dynamic event probabilities based on current social state"""
        base_prob = np.ones(self.E) / self.E
        
        # Adjust based on trust level
        if self.relationship_trust > 0.7:
            # High trust - more positive events
            for i, event in enumerate(self.events):
                if self._get_event_emotion(event) in ['joy', 'interest']:
                    base_prob[i] *= 2.0
        elif self.relationship_trust < 0.3:
            # Low trust - more negative events
            for i, event in enumerate(self.events):
                if self._get_event_emotion(event) in ['fear', 'anger', 'distress']:
                    base_prob[i] *= 2.0
        
        # Adjust based on stress level
        if self.stress_level > 0.7:
            # High stress - more distressing events
            for i, event in enumerate(self.events):
                if self._get_event_emotion(event) in ['distress', 'fear']:
                    base_prob[i] *= 1.5
        
        # Ensure we experience all emotions during episode
        step_ratio = self._step_count / self.max_steps
        if step_ratio > 0.5:  # Second half of episode
            # Boost probability of emotions we haven't seen yet
            missing_emotions = set(self.emotion_triggers.keys()) - self._episode_emotions_triggered
            for i, event in enumerate(self.events):
                if self._get_event_emotion(event) in missing_emotions:
                    base_prob[i] *= 10.0 # was 5 
        
        return base_prob / base_prob.sum()
    
    def _sample_event(self) -> Tuple[int, float]:
        """Sample event with dynamic probabilities"""
        probs = self._event_probabilities()
        event_idx = int(self.rng.choice(self.E, p=probs))
        
        # Higher intensity for later episodes or high-emotion events
        base_intensity = self.rng.uniform(0.4, 1.0)
        
        # Boost intensity for emotional events
        event = self.events[event_idx]
        emotion = self._get_event_emotion(event)
        if (emotion in ['fear', 'anger', 'joy']):
            base_intensity = max(base_intensity, 0.7)
        
        return event_idx, float(base_intensity)
    
    def _encode_observation(self, event_idx: int, intensity: float) -> np.ndarray:
        """Encode observation with rich social state"""
        # One-hot event
        one_hot = np.zeros(self.E, dtype=np.float32)
        one_hot[event_idx] = 1.0
        
        # Social state features
        features = np.array([
            np.clip(intensity, 0.0, 1.0),
            np.clip(self.relationship_trust, 0.0, 1.0),
            np.clip(self.reputation, 0.0, 1.0),
            np.clip(self.stress_level, 0.0, 1.0),
            np.clip(self.social_energy, 0.0, 1.0),
            np.clip(self.success_streak / 10.0, 0.0, 1.0), 
            np.clip(self.failure_streak / 10.0, 0.0, 1.0),  
            np.clip(self._step_count / self.max_steps, 0.0, 1.0)  
        ], dtype=np.float32)
        
        return np.concatenate([one_hot, features])
    
    def _calculate_reward(self, event: str, action: str, intensity: float) -> Tuple[float, Dict[str, Any]]:
        
        base_compat = self.compat.get((event, action), 0.0)  
        base_reward = base_compat * intensity * 1.0
        
        trust_modifier = 0.0
        
        # Trust dynamics 
        if base_compat > 0:
            trust_delta = 0.005 * intensity * base_compat
            self.relationship_trust = min(1.0, self.relationship_trust + trust_delta)
        else:
            trust_delta = 0.01 * intensity * base_compat
            self.relationship_trust = max(0.0, self.relationship_trust + trust_delta)

        # Reputation effects 
        emotion = self._get_event_emotion(event)
        if base_compat > 0.2:
            self.reputation = min(1.0, self.reputation + 0.002)
        elif base_compat < -0.05:
            self.reputation = max(0.0, self.reputation - 0.005)
        
        # Stress management
        if base_compat > 0:
            self.stress_level = max(0.0, self.stress_level - 0.01 * base_compat)
        else:
            self.stress_level = min(1.0, self.stress_level + 0.005 * abs(base_compat))
        
        # Streak tracking
        if base_compat >= 0.15:
            self.success_streak += 1
            self.failure_streak = 0
        else:
            self.failure_streak += 1
            self.success_streak = 0
        
        # Total reward is now simpler
        total_reward = base_reward
        
        # CHANGE: Tighter clipping for stability
        total_reward = float(np.clip(total_reward, -0.5, 0.5))
        
        # Track emotions triggered
        self._episode_emotions_triggered.add(emotion)
        
        info = {
            'event': event,
            'action': action,
            'emotion_triggered': emotion,
            'intensity': intensity,
            'base_compatibility': base_compat,
            'base_reward': base_reward,
            'trust_modifier': 0, # simplified
            'reputation_modifier': 0, # simplified
            'stress_modifier': 0, # simplified
            'streak_bonus': 0, # simplified
            'total_reward': total_reward,
            'trust': self.relationship_trust,
            'reputation': self.reputation,
            'stress': self.stress_level,
            'social_energy': self.social_energy,
            'emotions_triggered_count': len(self._episode_emotions_triggered)
        }
        
        return float(total_reward), info
    
    def reset(self, seed=None, options=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment with fresh social dynamics"""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        
        # Reset episode state
        self._step_count = 0
        self.relationship_trust = 0.5 + self.rng.normal(0, 0.1)  # Slight variation
        self.relationship_trust = float(np.clip(self.relationship_trust, 0.2, 0.8))
        
        self.reputation = 0.5
        self.stress_level = self.rng.uniform(0.2, 0.5)  # Start with some stress
        self.social_energy = 1.0
        
        self.success_streak = 0
        self.failure_streak = 0
        self.relationship_history = []
        self._episode_emotions_triggered = set()
        
        # Sample first event
        event_idx, intensity = self._sample_event()
        self._current_event_idx = event_idx
        self._current_intensity = intensity
        
        obs = self._encode_observation(event_idx, intensity)
        self._last_obs = obs
        
        info = {
            'event': self.events[event_idx],
            'intensity': intensity,
            'emotion_triggered': self._get_event_emotion(self.events[event_idx]),
            'trust': self.relationship_trust,
            'episode_reset': True
        }
        
        return obs, info
    
    def step(self, action: int):
        """Execute action with improved reward structure"""
        self._step_count += 1

        # ---- Current event context ----
        event_idx = self._current_event_idx
        event = self.events[event_idx]
        intensity = self._current_intensity
        action_str = self.actions[int(action)]

        # ---- Base reward from event/action ----
        reward, step_info = self._calculate_reward(event, action_str, intensity)

        # ---- Repetition penalty (apply EVERY step) ----
        # 1) record action in recent window
        self._recent_actions.append(action_str)
        # 2) fraction of recent actions that match current action
        rep_frac = self._recent_actions.count(action_str) / len(self._recent_actions)
        # CHANGE: Even gentler repetition penalty
        repeat_pen = -0.05 * (rep_frac - 0.8) if rep_frac > 0.8 else 0.0  # Much gentler
        reward += repeat_pen
        step_info['repeat_penalty'] = repeat_pen
        step_info['repeat_fraction'] = rep_frac

        # ---- Log episode trace ----
        self.relationship_history.append({
            'step': self._step_count,
            'event': event,
            'action': action_str,
            'emotion': step_info['emotion_triggered'],
            'reward': reward,
            'trust': self.relationship_trust,
            'reputation': self.reputation,
            'stress': self.stress_level
        })

        # ---- Next event ----
        next_event_idx, next_intensity = self._sample_event()
        self._current_event_idx = next_event_idx
        self._current_intensity = next_intensity

        # ---- Observation ----
        obs = self._encode_observation(next_event_idx, next_intensity)
        self._last_obs = obs

        # ---- Termination ----
        terminated = self._step_count >= self.max_steps
        truncated = False

        if terminated:
            # CHANGE: Even smaller episode-end bonuses
            final_bonus = 0.0

            # Variety of emotions - smaller bonus
            emotion_variety_bonus = len(self._episode_emotions_triggered) * 0.2  # Reduced from 0.5

            # Trust / reputation - smaller bonuses
            if self.relationship_trust > 0.8 and self.reputation > 0.7:
                final_bonus += 1.0  # Reduced from 2.0
            elif self.relationship_trust < 0.2 or self.reputation < 0.2:
                final_bonus -= 0.5  # Reduced from 1.0

            # Low stress bonus
            if self.stress_level < 0.3:
                final_bonus += 0.5  # Reduced from 1.0

            # Action diversity bonus
            unique_actions = len(set(x['action'] for x in self.relationship_history))
            diversity_bonus = 0.2 * (unique_actions / self.A)  # Even smaller
            reward += emotion_variety_bonus + final_bonus + diversity_bonus

            step_info['emotion_variety_bonus'] = emotion_variety_bonus
            step_info['final_bonus'] = final_bonus
            step_info['diversity_bonus'] = diversity_bonus

        # ---- Info for next step ----
        step_info.update({
            'next_event': self.events[next_event_idx],
            'next_intensity': next_intensity,
            'next_emotion': self._get_event_emotion(self.events[next_event_idx]),
            'total_emotions_triggered': len(self._episode_emotions_triggered),
            'episode_progress': self._step_count / self.max_steps
        })

        return obs, reward, terminated, truncated, step_info
   
    
    def render(self, mode='human'):
        """Render current state"""
        if self._last_obs is None:
            return "Environment not initialized."
        
        event = self.events[self._current_event_idx]
        emotion = self._get_event_emotion(event)
        
        status = f"""
╔══════════════════════════════════════════════════════════════╗
║                    SOCIAL INTERACTION STEP {self._step_count:3d}                    ║
╠══════════════════════════════════════════════════════════════╣
║ Current Event: {event:<30} (Emotion: {emotion:>8}) ║
║ Intensity: {self._current_intensity:.2f}      Trust: {self.relationship_trust:.2f}      Reputation: {self.reputation:.2f} ║
║ Stress: {self.stress_level:.2f}         Energy: {self.social_energy:.2f}      Emotions Seen: {len(self._episode_emotions_triggered)}/8   ║
║ Success Streak: {self.success_streak:2d}   Failure Streak: {self.failure_streak:2d}              ║
╚══════════════════════════════════════════════════════════════╝
        """
        
        if mode == 'human':
            print(status)
        return status
    
    def get_emotional_summary(self) -> Dict[str, Any]:
        """Get comprehensive emotional analysis of the episode"""
        return {
            'emotions_triggered': list(self._episode_emotions_triggered),
            'emotion_count': len(self._episode_emotions_triggered),
            'final_trust': self.relationship_trust,
            'final_reputation': self.reputation,
            'final_stress': self.stress_level,
            'relationship_journey': self.relationship_history[-10:],  # Last 10 interactions
            'success_rate': self.success_streak / (self.success_streak + self.failure_streak + 1),
            'emotional_completeness': len(self._episode_emotions_triggered) / 8.0
        }

if __name__ == "__main__":
    print("🧠 Testing Improved Emotional Social Environment")
    print("=" * 60)
    
    env = ImprovedEmotionSocialEnv(max_steps=50)  
    obs, info = env.reset()
    
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Initial event: {info['event']} (emotion: {info['emotion_triggered']})")
    
    total_reward = 0
    emotions_seen = set()
    
    for step in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        emotions_seen.add(info['emotion_triggered'])
        
        if step % 10 == 0 or terminated:
            print(f"\nStep {step}: {info['event']} -> {info['action']}")
            print(f"  Emotion: {info['emotion_triggered']}, Reward: {reward:.1f}")
            print(f"  Trust: {info['trust']:.2f}, Stress: {info['stress']:.2f}")
            print(f"  Emotions so far: {len(emotions_seen)}/8")
        
        if terminated or truncated:
            break
    
    summary = env.get_emotional_summary()
    print(f"\n🎯 EPISODE SUMMARY:")
    print(f"Total reward: {total_reward:.1f}")
    print(f"Emotions experienced: {summary['emotion_count']}/8")
    print(f"Emotions seen: {', '.join(summary['emotions_triggered'])}")
    print(f"Final trust: {summary['final_trust']:.2f}")
    print(f"Final reputation: {summary['final_reputation']:.2f}")
    print(f"Emotional completeness: {summary['emotional_completeness']:.1%}")
    
    print("\n✅ Improved Emotional Social Environment working!")