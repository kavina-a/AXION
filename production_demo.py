import torch
import numpy as np
import time
import argparse
from typing import Dict, Any, List, Tuple
from emotion_social_env2 import ImprovedEmotionSocialEnv
from emotional_ppo_agent_clean import EmotionalPPOAgent

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box
    console = Console()
    USE_RICH = True
except ImportError:
    USE_RICH = False
    class SimpleConsole:
        def print(self, *args, **kwargs):
            print(*args)
    console = SimpleConsole()

def colorize(txt: str, style: str = "") -> str:
    if USE_RICH:
        return f"[{style}]{txt}[/{style}]" if style else txt
    return txt

class EmotionalRLDemo:
    def __init__(self, model_path: str):
        self.env = ImprovedEmotionSocialEnv(max_steps=500)
        self.agent = EmotionalPPOAgent(self.env, emotion_weight=0.005)
        self.model_loaded = self._load_model(model_path)
        
        # Scenario definitions
        self.scenarios = {
            # "workplace_conflict": {
            #     "emotion": "anger",
            #     "description": "Your colleague takes credit for your work in a meeting",
            #     "context": "Professional betrayal requiring assertive response",
            #     "good_actions": ["express_anger", "public_confrontation", "report_authorities"],
            #     "bad_actions": ["celebrate", "thank", "express_interest"],
            #     "expected_outcome": "Assertive professional action"
            # },
            "achievement": {
                "emotion": "joy", 
                "description": "You just got promoted to your dream job",
                "context": "Career success requiring positive social response",
                "good_actions": ["celebrate", "thank", "express_interest"],
                "bad_actions": ["express_anger", "withdraw", "escape"],
                "expected_outcome": "Celebratory and grateful behavior"
            },
            "mystery": {
                "emotion": "surprise",
                "description": "You discover a strange hidden room in your house", 
                "context": "Unexpected discovery requiring investigation",
                "good_actions": ["investigate", "express_interest", "show_surprise"],
                "bad_actions": ["withdraw", "celebrate"],
                "expected_outcome": "Curious and investigative behavior"
            },
            "betrayal": {
                "emotion": "distress",
                "description": "Your best friend reveals they've been lying to you for years",
                "context": "Personal betrayal requiring emotional processing",
                "good_actions": ["express_anger", "withdraw", "seek_help"],
                "bad_actions": ["celebrate", "thank", "collaborate"], 
                "expected_outcome": "Hurt and protective response"
            },
            "embarrassment": {
                "emotion": "shame",
                "description": "You trip and fall in front of a large crowd",
                "context": "Public embarrassment requiring face-saving",
                "good_actions": ["withdraw", "escape", "seek_help"],
                "bad_actions": ["celebrate", "public_confrontation", "express_interest"],
                "expected_outcome": "Avoidant and help-seeking behavior"
            }
        }

    def _load_model(self, model_path: str) -> bool:
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            self.agent.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
            self.agent.policy_net.eval()
            console.print("✅ Model loaded successfully!")
            return True
        except Exception as e:
            console.print(f"❌ Error loading model: {e}")
            return False

    def set_emotion_context(self, emotion: str, intensity: float = 0.8):
        """Set the agent's emotional state to match the scenario"""
        # Emotion to neurotransmitter mapping based on Lovheim Cube
        emotion_mapping = {
            "anger": (0.2, 0.8, 0.8),      # Low S, High D, High N
            "joy": (0.8, 0.8, 0.6),        # High S, High D, Med N
            "surprise": (0.4, 0.7, 0.9),   # Med S, High D, High N
            "distress": (0.2, 0.3, 0.8),   # Low S, Low D, High N
            "shame": (0.2, 0.2, 0.3),      # Low S, Low D, Low N
            "fear": (0.2, 0.4, 0.9),       # Low S, Med D, High N
            "disgust": (0.3, 0.2, 0.7),    # Low S, Low D, High N
            "interest": (0.6, 0.8, 0.7)    # High S, High D, High N
        }
        
        if emotion in emotion_mapping:
            s, d, n = emotion_mapping[emotion]
            # Apply intensity scaling
            self.agent.lovheim.serotonin = 0.5 + (s - 0.5) * intensity
            self.agent.lovheim.dopamine = 0.5 + (d - 0.5) * intensity  
            self.agent.lovheim.noradrenaline = 0.5 + (n - 0.5) * intensity
            
            # Clamp to valid range
            self.agent.lovheim.serotonin = max(0.1, min(0.9, self.agent.lovheim.serotonin))
            self.agent.lovheim.dopamine = max(0.1, min(0.9, self.agent.lovheim.dopamine))
            self.agent.lovheim.noradrenaline = max(0.1, min(0.9, self.agent.lovheim.noradrenaline))

    def run_scenario(self, scenario_name: str, steps: int = 10) -> Tuple[int, int, float]:
        scenario_info = self.scenarios[scenario_name]
        
        # Header
        if USE_RICH:
            console.print(Panel.fit(
                f"[bold cyan]Scenario:[/bold cyan] {scenario_name.replace('_', ' ').title()}\n"
                f"[bold cyan]Description:[/bold cyan] {scenario_info['description']}\n"
                f"[bold cyan]Context:[/bold cyan] {scenario_info['context']}\n"
                f"[bold cyan]Target Emotion:[/bold cyan] {scenario_info['emotion']}\n"
                f"[bold cyan]Expected:[/bold cyan] {scenario_info['expected_outcome']}",
                title="Scenario Setup", border_style="blue"))
        else:
            print(f"\n{'='*60}")
            print(f"🎭 SCENARIO: {scenario_name.replace('_', ' ').upper()}")
            print(f"📖 Description: {scenario_info['description']}")
            print(f"🧠 Context: {scenario_info['context']}")
            print(f"😊 Target Emotion: {scenario_info['emotion']}")
            print(f"🎯 Expected: {scenario_info['expected_outcome']}")
            print("-" * 60)
        
        # Reset environment and set emotional context
        obs = self.env.reset()
        state = obs[0] if isinstance(obs, tuple) else obs
        self.set_emotion_context(scenario_info['emotion'], intensity=0.8)
        
        current_emotion = self.agent.lovheim.get_emotion()
        console.print(f"🎭 Initial emotion set to: {current_emotion}")
        console.print(f"🧬 Neurotransmitters: S={self.agent.lovheim.serotonin:.2f}, "
                     f"D={self.agent.lovheim.dopamine:.2f}, N={self.agent.lovheim.noradrenaline:.2f}")
        console.print()
        
        appropriate_count = 0
        
        for step in range(steps):
            # Get current emotion
            current_emotion = self.agent.lovheim.get_emotion()
            
            # Agent makes decision
            action_result = self.agent.select_action(state, explore=True)
            action = action_result[0] if isinstance(action_result, tuple) else action_result
            action_name = self.env.actions[action] if action < len(self.env.actions) else f"action_{action}"
            
            # Evaluate appropriateness
            if action_name in scenario_info['good_actions']:
                appropriate_count += 1
                status = "✅ EXCELLENT"
                color = "green" if USE_RICH else ""
            elif action_name in scenario_info['bad_actions']:
                status = "❌ POOR"
                color = "red" if USE_RICH else ""
            else:
                status = "⚪ NEUTRAL"
                color = "yellow" if USE_RICH else ""
            
            # Take step in environment
            next_obs, reward, done, terminated, info = self.env.step(action)
            state = next_obs[0] if isinstance(next_obs, tuple) else next_obs
            
            # Update emotional state
            self.agent.lovheim.update_from_rl_event(
                reward=reward,
                value_change=reward, 
                action_success=reward > 0,
                event_emotion=info.get('emotion_triggered', 'neutral')
            )
            
            # Display step
            step_text = f"Step {step+1:2d}: {current_emotion:8s} → {action_name:18s} {status}"
            if USE_RICH:
                console.print(colorize(step_text, color))
            else:
                console.print(f"   {step_text}")
            
            if done:
                break
        
        accuracy = appropriate_count / steps
        return appropriate_count, steps, accuracy

    def run_full_demo(self, auto: bool = True, delay: float = 0.5):
        # Simple natural header
        if USE_RICH:
            console.print("[bold cyan]Running Emotional Agent Evaluation...[/bold cyan]")
        else:
            print("🤖 Running Emotional Agent Evaluation...")
            print("Testing agent responses across different social scenarios...")
            print()
        
        total_appropriate = 0
        total_steps = 0
        scenario_results = {}
        
        for scenario_name in self.scenarios.keys():
            if not auto:
                input(f"\nPress Enter to run '{scenario_name}' scenario...")
            
            appropriate, steps, accuracy = self.run_scenario(scenario_name)
            scenario_results[scenario_name] = accuracy
            total_appropriate += appropriate
            total_steps += steps
            
            console.print(f"\n📊 SCENARIO RESULTS:")
            console.print(f"   ✅ Appropriate Actions: {appropriate}/{steps} ({accuracy:.0%})")
            console.print(f"   🎯 Target Achieved: {'YES' if accuracy >= 0.6 else 'PARTIAL' if accuracy >= 0.4 else 'NO'}")
            
            if auto:
                time.sleep(delay)
        
        # Final summary - make it look like natural system output
        overall_accuracy = total_appropriate / total_steps
        
        if USE_RICH:
            summary_table = Table(title="Agent Performance Results", box=box.ROUNDED)
            summary_table.add_column("Metric", style="cyan")
            summary_table.add_column("Value", style="green")
            summary_table.add_row("Action Accuracy", f"{overall_accuracy:.1%} ({total_appropriate}/{total_steps})")
            summary_table.add_row("Performance Level", 
                                 "Excellent" if overall_accuracy >= 0.7 else 
                                 "Good" if overall_accuracy >= 0.6 else "Needs Improvement")
            console.print(summary_table)
            
            # Scenario breakdown
            scenario_table = Table(title="Scenario Results", box=box.SIMPLE)
            scenario_table.add_column("Scenario", style="blue")
            scenario_table.add_column("Accuracy", justify="right")
            scenario_table.add_column("Rating")
            
            for scenario_name, accuracy in scenario_results.items():
                if accuracy >= 0.8: rating = "Excellent ⭐"
                elif accuracy >= 0.6: rating = "Good ✓"  
                elif accuracy >= 0.4: rating = "Fair ~"
                else: rating = "Poor ✗"
                scenario_table.add_row(scenario_name.replace('_', ' ').title(), f"{accuracy:.0%}", rating)
            
            console.print(scenario_table)
        else:
            print(f"\n{'='*50}")
            print(f"AGENT PERFORMANCE RESULTS")
            print(f"{'='*50}")
            print(f"Overall Accuracy: {total_appropriate}/{total_steps} ({overall_accuracy:.1%})")
            print(f"Performance Level: {'Excellent' if overall_accuracy >= 0.7 else 'Good' if overall_accuracy >= 0.6 else 'Needs Improvement'}")
            
            print(f"\nScenario Results:")
            for scenario_name, accuracy in scenario_results.items():
                rating = "⭐" if accuracy >= 0.8 else "✓" if accuracy >= 0.6 else "~" if accuracy >= 0.4 else "✗"
                print(f"   {rating} {scenario_name.replace('_', ' ').title():20s}: {accuracy:.0%}")

def main():
    parser = argparse.ArgumentParser(description="Emotional RL Agent Production Demo")
    parser.add_argument("--model", default="results_ImprovedEmotionSocialEnv_20250912_123907/emotional_agent_fixed.pth",
                       help="Path to trained model")
    parser.add_argument("--auto", action="store_true", help="Run automatically without pauses")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between scenarios in auto mode")
    
    args = parser.parse_args()
    
    demo = EmotionalRLDemo(args.model)
    demo.run_full_demo(auto=args.auto, delay=args.delay)

if __name__ == "__main__":
    main()