# eval_emotional_agent.py
import os
import numpy as np
import torch
from emotional_ppo_agent_clean import EmotionalPPOAgent
from emotion_social_env2 import ImprovedEmotionSocialEnv
from lovheim_cube import LovheimCube
import torch.nn.functional as F

def act_greedy_no_modulation(agent: EmotionalPPOAgent, state):
    """
    Deterministic action from the trained policy while feeding a neutral
    emotion vector so logits aren't modulated by the agent's current mood.
    """
    neu = np.array([0.5, 0.5, 0.3], dtype=np.float32)
    state_tensor = torch.FloatTensor(state).unsqueeze(0)
    emotion_tensor = torch.FloatTensor(neu).unsqueeze(0)
    with torch.no_grad():
        policy_logits, _ = agent.policy_net(state_tensor, emotion_tensor)
        probs = F.softmax(policy_logits, dim=-1)
        action = torch.argmax(probs, dim=-1).item()
    return action

def force_event(env: ImprovedEmotionSocialEnv, event_name: str, intensity=0.85):
    """Optional: force a specific event to probe behavior."""
    if event_name not in env.events:
        raise ValueError(f"Event '{event_name}' not found. Options: {env.events}")
    idx = env.events.index(event_name)
    env._current_event_idx = idx
    env._current_intensity = float(intensity)

# --- Compact eval: print only N steps in a small table ---
def run_episode(agent, env, deterministic=True, render_every=1, max_steps=8, show_cube=False):
    obs, info = env.reset()
    ep_reward = 0.0

    # Header
    hdr = ["#","Event","Emotion","Action","Int","R","Trust","Rep","Stress"]
    if show_cube:
        hdr += ["CubeEmo","S","D","N","Val"]
    widths = [3, 24, 9, 18, 5, 6, 6, 5, 6] + ([9,5,5,5,6] if show_cube else [])
    row_fmt = " ".join([f"{{:{w}}}" for w in widths])
    print("\n" + row_fmt.format(*hdr))
    print("-" * (sum(widths) + len(widths)-1))

    # separate eval cube if you want to see internal mood (optional)
    from lovheim_cube import LovheimCube
    eval_cube = LovheimCube()

    for step in range(1, max_steps+1):
        # deterministic action without emotion modulation
        neu = np.array([0.5,0.5,0.3], dtype=np.float32)
        state_tensor = torch.FloatTensor(obs).unsqueeze(0)
        emo_tensor = torch.FloatTensor(neu).unsqueeze(0)
        with torch.no_grad():
            logits, _ = agent.policy_net(state_tensor, emo_tensor)
            probs = F.softmax(logits, dim=-1)
            action = torch.argmax(probs, dim=-1).item()

        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += float(reward)

        # tiny internal-cube update (optional, only if show_cube)
        if show_cube:
            base_compat = info.get("base_compatibility", None)
            action_success = (base_compat is not None and base_compat >= 0.5) or (reward > 0)
            eval_cube.update_from_rl_event(
                reward=float(reward),
                value_change=0.0,
                action_success=bool(action_success),
                exploration_rate=0.0
            )

        # one small row
        cols = [
            f"{step}",
            info['event'][:24],
            info['emotion_triggered'][:9],
            info['action'][:18],
            f"{float(info['intensity']):.2f}",
            f"{float(reward):+.2f}",
            f"{float(info['trust']):.2f}",
            f"{float(info['reputation']):.2f}",
            f"{float(info['stress']):.2f}",
        ]
        if show_cube:
            cols += [
                eval_cube.get_emotion()[:9],
                f"{eval_cube.serotonin:.2f}",
                f"{eval_cube.dopamine:.2f}",
                f"{eval_cube.noradrenaline:.2f}",
                f"{eval_cube.get_continuous_valence():+.2f}",
            ]
        print(row_fmt.format(*cols))

        if terminated or truncated:
            break

    print(f"\nEpisode return (first {step} steps): {ep_reward:.2f}")
    return ep_reward

# def run_episode(agent: EmotionalPPOAgent, env: ImprovedEmotionSocialEnv,
#                 render_every=1, forced_event: str | None = None):
#     """
#     Runs a single episode and prints:
#       - Event + event emotion tag (situation)
#       - Action chosen by the policy
#       - Reward and updated social state (trust/rep/stress)
#       - Lovheim cube state (S/D/N) and internal emotion + continuous valence
#     """
#     obs, info = env.reset()
#     ep_reward = 0.0
#     step = 0

#     # Separate eval cube so we don't mutate the agent's training cube
#     eval_cube = LovheimCube()

#     print("\n=== NEW EPISODE ===")
#     print(f"Initial event: {info['event']}  (situation emotion: {info['emotion_triggered']})")

#     while True:
#         # Optionally force a scenario (e.g., always "insult")
#         if forced_event is not None:
#             force_event(env, forced_event, intensity=0.85)
#             # refresh obs to reflect forced event
#             obs = env._encode_observation(env._current_event_idx, env._current_intensity)

#         # Deterministic action from trained policy
#         action = act_greedy_no_modulation(agent, obs)

#         # Step the env
#         obs, reward, terminated, truncated, info = env.step(action)
#         ep_reward += float(reward)
#         step += 1

#         # Update eval cube with per-step outcome for internal emotion tracing
#         base_compat = info.get("base_compatibility", None)
#         if base_compat is not None:
#             action_success = base_compat >= 0.5
#         else:
#             action_success = reward > 0

#         eval_cube.update_from_rl_event(
#             reward=float(reward),
#             value_change=0.0,
#             action_success=bool(action_success),
#             exploration_rate=0.0
#         )

#         # Pretty log
#         if step % render_every == 0:
#             print(
#             f"[{step:03d}] "
#             f"Event: {info['event']:<25}  "
#             f"Action: {info['action']:<20}  "
#             f"SitEmo: {info['emotion_triggered']:<10}  "
#             f"Int:{float(info['intensity']):.2f}  "
#             f"R:{float(reward):+.3f}  "
#             f"Trust:{float(info['trust']):.2f}  Rep:{float(info['reputation']):.2f}  Stress:{float(info['stress']):.2f}  ||  "
#             f"CubeEmo:{eval_cube.get_emotion():>9}  "
#             f"S:{eval_cube.serotonin:.2f} D:{eval_cube.dopamine:.2f} N:{eval_cube.noradrenaline:.2f}  "
#             f"Val:{eval_cube.get_continuous_valence():+.2f}"
#         )

#         if terminated or truncated:
#             break

#     print(f"Episode return: {ep_reward:.3f}")
#     return ep_reward

if __name__ == "__main__":
    # --- Point to your saved run folder ---
    # Example: results_ImprovedEmotionSocialEnv_20250825_203210/emotional_agent.pth

    # results_improved_ImprovedEmotionSocialEnv_20250908_114950
    
    ckpt_path = "results_ImprovedEmotionSocialEnv_20250911_004055/emotional_agent_improved.pth"
    # results_ImprovedEmotionSocialEnv_20250829_171845
    # results_ImprovedEmotionSocialEnv_20250825_114752
    # results_ImprovedEmotionSocialEnv_20250825_113337
    # /Users/kavina/Documents/npctest1/results_ImprovedEmotionSocialEnv_20250827_094014

    # Build env & agent and load weights
    env = ImprovedEmotionSocialEnv(max_steps=50, seed=42)
    agent = EmotionalPPOAgent(env, emotion_weight=0.05)
    agent.load_model(ckpt_path)

    # Free play: see what the NPC does naturally
    scores = [run_episode(agent, env, render_every=1) for _ in range(2)]
    print(f"\nAvg return (free play): {np.mean(scores):.3f} ± {np.std(scores):.3f}")

