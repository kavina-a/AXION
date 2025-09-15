import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from emotional_ppo_agent_clean import EmotionalPPOAgent
from lovheim_cube import LovheimCube  
import time
import os
from datetime import datetime
import json
import zipfile
from emotion_social_env2 import ImprovedEmotionSocialEnv


def train_emotional_agent(env_name: str,
                          num_episodes: int,
                          update_timestep: int = 2048, 
                          save_results: bool = True,
                          show_plots: bool = True,
                          env_obj=None,                   
                          emotion_weight: float = 0.01):   

    if env_obj is not None:
        env = env_obj
        env_desc = env.__class__.__name__
    else:
        env = gym.make(env_name)        
        env_desc = env_name

    print(f"🧠 Training FIXED Emotional RL Agent on {env_desc}")
    print("=" * 60)
    print(f"Episodes: {num_episodes}")
    print(f"Environment: {env_desc}")
    print(f"Emotion Weight: {emotion_weight}")
    print(f"Update Frequency: Every {update_timestep} steps")
    print("=" * 60)
    
    agent = EmotionalPPOAgent(
        env, 
        learning_rate=3e-4,       
        gamma=0.99,              
        eps_clip=0.15,           
        k_epochs=6,              
        emotion_weight=0.005      
    )
    
    agent.lovheim = LovheimCube(serotonin=0.5, dopamine=0.5, noradrenaline=0.5)
    
    print("\n Starting training...")
    print(f" Agent Config: LR={agent.optimizer.param_groups[0]['lr']}, "
          f"γ={agent.gamma}, ε={agent.eps_clip}, epochs={agent.k_epochs}")
    start_time = time.time()
    
    # Training metrics
    best_performance = -float('inf')
    best_episode = 0
    diversity_scores = []
    emotion_transition_count = 0
    last_emotion = None
    
    # -------- TRAINING LOOP --------
    state, _ = agent.env.reset()
    current_episode_reward = 0
    current_episode_emotion_reward = 0
    current_episode_length = 0
    
    total_timesteps = 0

    for episode in range(num_episodes):
        state, _ = agent.env.reset()
        current_episode_reward = 0
        current_episode_emotion_reward = 0
        current_episode_length = 0
        
        # Episode loop
        for step in range(env.max_steps):
            total_timesteps += 1
            
            # Select action
            action, log_prob, value = agent.select_action(state, explore=True)
            
            # Take action in environment
            next_state, reward, terminated, truncated, info = agent.env.step(action)
            done = terminated or truncated

            base_compat = info.get("base_compatibility", 0.0)
            action_success = base_compat > 0.0 
            
            agent.lovheim.update_from_rl_event(
                reward=reward,  
                value_change=0.0,
                action_success=action_success,
                exploration_rate=max(0.1, 1.0 - (episode / num_episodes)),
                event_emotion=info.get("emotion_triggered"),
                event_intensity=info.get("intensity", 0.5)
            )
            
            emotion_reward = agent.get_emotion_reward()
            
            # Track emotion transitions with properly scaled rewards
            current_emotion = agent.lovheim.get_emotion()
            if last_emotion and current_emotion != last_emotion:
                emotion_transition_count += 1
                emotion_reward += 0.1  
            last_emotion = current_emotion

            agent.store_transition(
                state, action, reward, 
                agent.lovheim.get_state_vector(),
                emotion_reward, 
                log_prob, value, done
            )
            
            state = next_state
            current_episode_reward += reward
            current_episode_emotion_reward += emotion_reward
            current_episode_length += 1

            if total_timesteps % update_timestep == 0:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    emo_tensor = torch.FloatTensor(agent.lovheim.get_state_vector()).unsqueeze(0)
                    _, nv = agent.policy_net(state_tensor, emo_tensor)
                    next_value = float(nv.item())

                agent.update_policy(next_value=next_value)
                agent.clear_memory()

            if done:
                break

        # Episode finished, record stats
        agent.episode_rewards.append(current_episode_reward)
        agent.emotion_rewards.append(current_episode_emotion_reward)
        agent.episode_lengths.append(current_episode_length)

        if current_episode_reward > best_performance:
            best_performance = current_episode_reward
            best_episode = episode + 1
        
        # Calculate diversity score
        diversity_report = agent.lovheim.get_diversity_report()
        diversity_scores.append(diversity_report["emotional_health"]["diversity_score"])
        
        # Progress logging
        if (episode + 1) % 10 == 0:
            metrics = agent.get_training_metrics()
            recent_diversity = np.mean(diversity_scores[-10:]) if len(diversity_scores) >= 10 else 0
            
            # Check for stagnation
            emotion_counts = dict(agent.lovheim.emotion_counts)
            if emotion_counts:
                dominant_emotion = max(emotion_counts, key=emotion_counts.get)
                dominant_percentage = emotion_counts[dominant_emotion] / sum(emotion_counts.values()) * 100
                stagnation_warning = ""
                if dominant_percentage > 80:
                    stagnation_warning = f" ⚠️ STAGNATION ALERT ({dominant_percentage:.1f}%)"
                elif dominant_percentage > 60:
                    stagnation_warning = f" ⚠️ Low diversity ({dominant_percentage:.1f}%)"
            else:
                stagnation_warning = ""
            
            print(f"\n📊 Episode {episode+1:4d} Progress:")
            print(f"  Environment Reward: {current_episode_reward:8.2f}")
            print(f"  Emotional Reward:   {current_episode_emotion_reward:8.4f}")  # Show smaller scale
            print(f"  Episode Length:     {current_episode_length:6d}")
            print(f"  Current Emotion:    {agent.lovheim.get_emotion():>8}{stagnation_warning}")
            print(f"  Diversity Score:    {recent_diversity:.3f}")
            print(f"  Emotion Transitions:{emotion_transition_count:6d}")
            print(f"  Explained Variance: {metrics.get('mean_explained_variance', 0):.3f}")
            print(f"  Mean Reward (50):   {np.mean(agent.episode_rewards[-50:]) if len(agent.episode_rewards) >= 50 else 0:.2f}")
            print(f"  Neurotransmitters:  S={agent.lovheim.serotonin:.3f}, "
                  f"D={agent.lovheim.dopamine:.3f}, N={agent.lovheim.noradrenaline:.3f}")
    
    training_time = time.time() - start_time
    print(f"\n✅ FIXED training completed in {training_time:.2f} seconds")

    save_dir = None
    if save_results:
        pre_eval_metrics = agent.get_training_metrics()
        save_dir = save_training_results(agent, env_desc, pre_eval_metrics, training_time, 
                                       diversity_scores, emotion_transition_count)

    model_path = f"{save_dir}/emotional_agent_fixed.pth" if save_dir else "emotional_agent_fixed.pth"
    try:
        agent.save_model(model_path)
        print(f"💾 Saved fixed checkpoint: {model_path}")
    except Exception as e:
        print(f"⚠️ Failed to write checkpoint: {e}")
    
    # Final evaluation
    print("\n📈 Final Evaluation...")
    eval_reward, eval_std, eval_emotions = agent.evaluate(num_episodes=100)
    
    # Get final metrics
    final_metrics = agent.get_training_metrics()
    final_diversity_report = agent.lovheim.get_diversity_report()
    
    print(f"\n🎯 FINAL FIXED RESULTS:")
    print("=" * 60)
    print(f"Best Episode:           {best_episode}")
    print(f"Best Performance:       {best_performance:.2f}")
    print(f"Final Evaluation:       {eval_reward:.2f} ± {eval_std:.2f}")
    print(f"Mean Training Reward:   {final_metrics['mean_reward']:.2f}")
    print(f"Mean Explained Var:     {final_metrics['mean_explained_variance']:.3f}")
    print(f"Training Stability:     {1/max(final_metrics['std_reward'], 1e-8):.3f}")
    print(f"Final Emotion:          {final_metrics['current_emotion']}")
    print(f"Final Diversity Score:  {final_diversity_report['emotional_health']['diversity_score']:.3f}")
    print(f"Emotion Transitions:    {emotion_transition_count}")
    
    # Emotional analysis
    print(f"\n😊 Emotional Analysis:")
    emotion_counts = {}
    for emotion in eval_emotions:
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    print(f"  Emotions experienced: {len(emotion_counts)}/8 possible")
    for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
        percentage = count / len(eval_emotions) * 100
        valence_indicator = "😊" if agent.lovheim._emotion_valence[emotion] > 0 else "😔"
        print(f"  {emotion:>8}: {percentage:5.1f}% ({count:3d} times) {valence_indicator}")
    
    # Performance improvement
    if len(agent.episode_rewards) >= 200:
        early_performance = np.mean(agent.episode_rewards[:100])
        recent_performance = np.mean(agent.episode_rewards[-100:])
        improvement = recent_performance - early_performance
        
        print(f"\n📈 Learning Analysis:")
        print(f"  Early Performance (first 100):  {early_performance:.2f}")
        print(f"  Recent Performance (last 100):  {recent_performance:.2f}")
        print(f"  Total Improvement:               {improvement:+.2f}")
        print(f"  Learning Efficiency:             {improvement/num_episodes:.4f} per episode")
    
    # Generate plots in the proper save directory
    if show_plots:
        if save_dir:
            # Create plots in the plots subdirectory
            plots_dir = f"{save_dir}/plots"
            os.makedirs(plots_dir, exist_ok=True)  # FIX: Create the plots directory!
            training_plot_path = f"{plots_dir}/training_progress.png"
            emotional_plot_path = f"{plots_dir}/emotional_journey.png"
            summary_plot_path = f"{plots_dir}/training_summary.png"
        else:
            training_plot_path = 'training_progress_fixed.png'
            emotional_plot_path = 'emotional_journey_fixed.png'
            summary_plot_path = 'training_summary.png'
        
        # Generate and save plots
        print(f"\n📊 Generating plots...")
        agent.plot_training_progress(save_path=training_plot_path)
        agent.lovheim.plot_history(save_path=emotional_plot_path)
        
        # Create comprehensive summary dashboard
        create_summary_dashboard(agent, summary_plot_path, diversity_scores, emotion_transition_count)
        
        if save_dir:
            print(f"📊 All plots saved to: {plots_dir}/")
        else:
            print(f"📊 Plots saved to current directory")
    
    # Create downloadable package for Colab
    if save_results and save_dir:
        zip_file = create_downloadable_package(save_dir)
        if zip_file:
            print(f"\n📦 GOOGLE COLAB USERS:")
            print(f"   Run this to download all results:")
            print(f"   from google.colab import files")
            print(f"   files.download('{zip_file}')")
    
    env.close()
    return agent, final_metrics

def save_training_results(agent, env_desc, metrics, training_time, diversity_scores, emotion_transitions):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"results_{env_desc}_{timestamp}"   
    os.makedirs(save_dir, exist_ok=True)
    
    # Create subdirectories for organization
    plots_dir = f"{save_dir}/plots"
    os.makedirs(plots_dir, exist_ok=True)

    # Save model in the results directory
    agent.save_model(f"{save_dir}/emotional_agent_improved.pth")

    # Enhanced data saving
    agent.lovheim.save_history(f"{save_dir}/emotional_history_enhanced.json")

    # Extended DataFrame with diversity metrics
    df = pd.DataFrame({
        'episode': range(len(agent.episode_rewards)),
        'env_reward': agent.episode_rewards,
        'emotion_reward': agent.emotion_rewards,
        'episode_length': agent.episode_lengths,
        'diversity_score': diversity_scores[:len(agent.episode_rewards)]  # Match lengths
    })
    df.to_csv(f"{save_dir}/training_metrics_enhanced.csv", index=False)

    # Enhanced summary report
    summary_report = {
        'environment': env_desc,
        'training_time_seconds': training_time,
        'total_episodes': len(agent.episode_rewards),
        'final_metrics': metrics,
        'diversity_metrics': {
            'emotion_transitions': emotion_transitions,
            'mean_diversity_score': float(np.mean(diversity_scores)) if diversity_scores else 0,
            'final_diversity_score': diversity_scores[-1] if diversity_scores else 0
        },
        'hyperparameters': {
            'emotion_weight': agent.emotion_weight,
            'learning_rate': agent.optimizer.param_groups[0]['lr'],
            'gamma': agent.gamma,
            'eps_clip': agent.eps_clip,
            'k_epochs': agent.k_epochs,
            'lovheim_base_update_rate': agent.lovheim.base_update_rate,
            'lovheim_homeostasis_rate': agent.lovheim.homeostasis_rate
        },
        'performance_summary': {
            'best_reward': max(agent.episode_rewards) if agent.episode_rewards else None,
            'mean_reward': float(np.mean(agent.episode_rewards)) if agent.episode_rewards else None,
            'final_100_mean': float(np.mean(agent.episode_rewards[-100:])) if len(agent.episode_rewards) >= 100 else None,
            'convergence_episode': find_convergence_point(agent.episode_rewards)
        }
    }

    with open(f"{save_dir}/summary_report_enhanced.json", 'w') as f:
        json.dump(summary_report, f, indent=2)

    print(f"\n💾 Enhanced results saved to: {save_dir}/")
    print(f"📁 Directory structure:")
    print(f"  📊 Plots: {plots_dir}/")
    print(f"    • training_progress.png - Episode rewards and metrics")
    print(f"    • emotional_journey.png - Neurotransmitter evolution")  
    print(f"    • training_summary.png - Comprehensive dashboard")
    print(f"  🤖 Models: {save_dir}/emotional_agent_improved.pth")
    print(f"  📈 Data: {save_dir}/training_metrics_enhanced.csv")
    print(f"  🧠 History: {save_dir}/emotional_history_enhanced.json")
    print(f"  📊 Summary: {save_dir}/summary_report_enhanced.json")
    return save_dir

def create_summary_dashboard(agent, save_path, diversity_scores, emotion_transitions):
    """Create a comprehensive summary dashboard"""
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
    
    # 1. Training Progress (Top row, spans 2 columns)
    ax1 = fig.add_subplot(gs[0, :2])
    episodes = range(len(agent.episode_rewards))
    ax1.plot(episodes, agent.episode_rewards, alpha=0.7, color='blue', label='Episode Rewards')
    if len(agent.episode_rewards) > 20:
        window = min(50, len(agent.episode_rewards) // 10)
        rolling_avg = pd.Series(agent.episode_rewards).rolling(window=window).mean()
        ax1.plot(episodes, rolling_avg, color='red', linewidth=2, label=f'Moving Average ({window})')
    ax1.set_title('Training Progress - Episode Rewards', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Emotional Journey (Top row, right)
    ax2 = fig.add_subplot(gs[0, 2:])
    if agent.lovheim.history:
        steps = [h['step'] for h in agent.lovheim.history[-1000:]]  # Last 1000 steps
        emotions = [h['new_emotion'] for h in agent.lovheim.history[-1000:]]
        emotion_codes = {emotion: i for i, emotion in enumerate(agent.lovheim._emotion_map.values())}
        emotion_numeric = [emotion_codes[e] for e in emotions]
        
        # Create a colormap for emotions
        colors = plt.cm.Set3(np.linspace(0, 1, 8))
        for i, (emotion, code) in enumerate(emotion_codes.items()):
            mask = np.array(emotion_numeric) == code
            if np.any(mask):
                ax2.scatter(np.array(steps)[mask], np.array(emotion_numeric)[mask], 
                           c=[colors[i]], label=emotion, alpha=0.6, s=20)
        
        ax2.set_title('Recent Emotional Journey (Last 1000 steps)', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Emotion')
        ax2.set_yticks(list(emotion_codes.values()))
        ax2.set_yticklabels(list(emotion_codes.keys()), rotation=45)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
    
    # 3. Emotion Distribution (Second row, left)
    ax3 = fig.add_subplot(gs[1, 0])
    if agent.lovheim.emotion_counts:
        emotions = list(agent.lovheim.emotion_counts.keys())
        counts = list(agent.lovheim.emotion_counts.values())
        colors = plt.cm.Set2(np.linspace(0, 1, len(emotions)))
        wedges, texts, autotexts = ax3.pie(counts, labels=emotions, autopct='%1.1f%%', 
                                          colors=colors, startangle=90)
        ax3.set_title('Emotion Distribution', fontsize=12, fontweight='bold')
    
    # 4. Diversity Scores (Second row, second)
    ax4 = fig.add_subplot(gs[1, 1])
    if diversity_scores:
        ax4.plot(diversity_scores, color='green', linewidth=2)
        ax4.fill_between(range(len(diversity_scores)), diversity_scores, alpha=0.3, color='green')
        ax4.set_title('Diversity Score Over Time', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Episode (x10)')
        ax4.set_ylabel('Diversity Score')
        ax4.grid(True, alpha=0.3)
    
    # 5. Neurotransmitter Evolution (Second row, right two)
    ax5 = fig.add_subplot(gs[1, 2:])
    if agent.lovheim.history:
        recent_history = agent.lovheim.history[-500:]  # Last 500 steps
        steps = [h['step'] for h in recent_history]
        serotonin = [h['serotonin'] for h in recent_history]
        dopamine = [h['dopamine'] for h in recent_history]
        noradrenaline = [h['noradrenaline'] for h in recent_history]
        
        ax5.plot(steps, serotonin, label='Serotonin', color='blue', alpha=0.8)
        ax5.plot(steps, dopamine, label='Dopamine', color='red', alpha=0.8)
        ax5.plot(steps, noradrenaline, label='Noradrenaline', color='orange', alpha=0.8)
        ax5.axhline(y=0.5, color='black', linestyle='--', alpha=0.3, label='Neutral')
        ax5.set_title('Recent Neurotransmitter Evolution', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Step')
        ax5.set_ylabel('Level (0-1)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. Performance Metrics (Third row, left)
    ax6 = fig.add_subplot(gs[2, 0])
    metrics = agent.get_training_metrics()
    metric_names = ['Mean Reward', 'Explained Var', 'Diversity Score', 'Stability']
    metric_values = [
        metrics.get('mean_reward', 0),
        metrics.get('mean_explained_variance', 0),
        np.mean(diversity_scores) if diversity_scores else 0,
        1 / max(metrics.get('std_reward', 1), 1e-8)
    ]
    
    bars = ax6.bar(metric_names, metric_values, color=['skyblue', 'lightgreen', 'orange', 'pink'])
    ax6.set_title('Key Performance Metrics', fontsize=12, fontweight='bold')
    ax6.set_ylabel('Value')
    plt.setp(ax6.get_xticklabels(), rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 7. Episode Length Distribution (Third row, second)
    ax7 = fig.add_subplot(gs[2, 1])
    if agent.episode_lengths:
        ax7.hist(agent.episode_lengths, bins=30, alpha=0.7, color='purple', edgecolor='black')
        ax7.axvline(np.mean(agent.episode_lengths), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(agent.episode_lengths):.1f}')
        ax7.set_title('Episode Length Distribution', fontsize=12, fontweight='bold')
        ax7.set_xlabel('Episode Length')
        ax7.set_ylabel('Frequency')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
    
    # 8. Learning Curve Analysis (Third row, right two)
    ax8 = fig.add_subplot(gs[2, 2:])
    if len(agent.episode_rewards) > 100:
        # Divide into phases
        total_eps = len(agent.episode_rewards)
        phases = {
            'Early\n(0-25%)': agent.episode_rewards[:total_eps//4],
            'Learning\n(25-50%)': agent.episode_rewards[total_eps//4:total_eps//2],
            'Optimization\n(50-75%)': agent.episode_rewards[total_eps//2:3*total_eps//4],
            'Final\n(75-100%)': agent.episode_rewards[3*total_eps//4:]
        }
        
        phase_names = list(phases.keys())
        phase_means = [np.mean(rewards) for rewards in phases.values()]
        phase_stds = [np.std(rewards) for rewards in phases.values()]
        
        bars = ax8.bar(phase_names, phase_means, yerr=phase_stds, 
                      color=['lightcoral', 'gold', 'lightblue', 'lightgreen'],
                      alpha=0.8, capsize=5)
        ax8.set_title('Learning Phases Performance', fontsize=12, fontweight='bold')
        ax8.set_ylabel('Mean Reward ± Std')
        
        # Add value labels
        for bar, mean_val in zip(bars, phase_means):
            height = bar.get_height()
            ax8.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mean_val:.1f}', ha='center', va='bottom', fontsize=10)
    
    # 9. Final Summary Text (Bottom row)
    ax9 = fig.add_subplot(gs[3, :])
    ax9.axis('off')
    
    # Create summary text
    final_emotion = agent.lovheim.get_emotion()
    total_transitions = emotion_transitions
    emotions_experienced = len(agent.lovheim.emotion_counts)
    
    summary_text = f"""
🎯 TRAINING SUMMARY REPORT
═══════════════════════════════════════════════════════════════════════════════════════════════════

📊 PERFORMANCE METRICS:
   • Total Episodes: {len(agent.episode_rewards):,}
   • Best Reward: {max(agent.episode_rewards) if agent.episode_rewards else 0:.2f}
   • Final Mean Reward (last 100): {np.mean(agent.episode_rewards[-100:]) if len(agent.episode_rewards) >= 100 else 0:.2f}
   • Training Stability: {1/max(metrics.get('std_reward', 1), 1e-8):.2f}

🧠 EMOTIONAL INTELLIGENCE:
   • Final Emotional State: {final_emotion.upper()}
   • Emotions Experienced: {emotions_experienced}/8 possible emotions
   • Total Emotion Transitions: {total_transitions:,}
   • Final Diversity Score: {diversity_scores[-1] if diversity_scores else 0:.3f}

🔬 NEUROTRANSMITTER STATE:
   • Serotonin (Well-being): {agent.lovheim.serotonin:.3f}
   • Dopamine (Reward): {agent.lovheim.dopamine:.3f} 
   • Noradrenaline (Arousal): {agent.lovheim.noradrenaline:.3f}

⚡ LEARNING EFFICIENCY:
   • Explained Variance: {metrics.get('mean_explained_variance', 0):.3f}
   • Average Episode Length: {np.mean(agent.episode_lengths) if agent.episode_lengths else 0:.1f}
   • Convergence Quality: {"Good" if metrics.get('mean_explained_variance', 0) > 0.5 else "Needs Improvement"}
    """
    
    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.suptitle('🧠🤖 EMOTIONAL RL TRAINING DASHBOARD', fontsize=18, fontweight='bold', y=0.98)
    
    # Save with high quality
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"📊 Comprehensive dashboard saved: {save_path}")
    plt.close()  # Close to free memory

def create_downloadable_package(save_dir):
    """Create a ZIP file of all results for easy download"""
    if not save_dir or not os.path.exists(save_dir):
        print("❌ No results directory to package")
        return None
    
    zip_filename = f"{save_dir}.zip"
    
    try:
        with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Walk through the results directory
            for root, dirs, files in os.walk(save_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Create archive name relative to save_dir
                    arc_name = os.path.relpath(file_path, os.path.dirname(save_dir))
                    zipf.write(file_path, arc_name)
        
        file_size = os.path.getsize(zip_filename) / (1024 * 1024)  # Size in MB
        print(f"📦 Created downloadable package: {zip_filename} ({file_size:.2f} MB)")
        print(f"📥 In Google Colab, use: files.download('{zip_filename}')")
        return zip_filename
        
    except Exception as e:
        print(f"❌ Failed to create ZIP package: {e}")
        return None

def find_convergence_point(rewards, window=50, threshold=0.05):
    """Find approximate convergence point in training"""
    if len(rewards) < window * 2:
        return len(rewards)
    
    for i in range(window, len(rewards) - window):
        before = np.mean(rewards[i-window:i])
        after = np.mean(rewards[i:i+window])
        
        if abs(after - before) / max(abs(before), 1) < threshold:
            return i
    
    return len(rewards)

def analyze_learning_curve(agent):
    """Enhanced learning curve analysis with diversity"""
    rewards = agent.episode_rewards
    
    if len(rewards) < 100:
        return {}
    
    phases = {
        'exploration': rewards[:len(rewards)//4],
        'learning': rewards[len(rewards)//4:len(rewards)//2],
        'optimization': rewards[len(rewards)//2:3*len(rewards)//4],
        'convergence': rewards[3*len(rewards)//4:]
    }
    
    analysis = {}
    for phase_name, phase_rewards in phases.items():
        if phase_rewards:
            analysis[phase_name] = {
                'mean_reward': np.mean(phase_rewards),
                'std_reward': np.std(phase_rewards),
                'trend': np.polyfit(range(len(phase_rewards)), phase_rewards, 1)[0]
            }
    
    return analysis

def quick_test_improved(env_name: str = 'CartPole-v1'):
    """Quick test with improved configuration"""
    print(f"🧪 Quick IMPROVED test on {env_name}")
    
    env = gym.make(env_name)
    agent = EmotionalPPOAgent(env, emotion_weight=0.3, learning_rate=5e-4)
    agent.lovheim = LovheimCube(serotonin=0.6, dopamine=0.6, noradrenaline=0.4)
    
    emotions_seen = set()
    for episode in range(100):  # Longer test
        reward, emotion_reward, length = agent.train_episode(max_steps=200)
        current_emotion = agent.lovheim.get_emotion()
        emotions_seen.add(current_emotion)
        
        if episode % 20 == 0:
            diversity_score = len(emotions_seen) / 8.0
            print(f"Episode {episode}: Reward={reward:.1f}, Emotion={current_emotion}, "
                  f"Diversity={diversity_score:.2f}")
    
    eval_reward, eval_std, _ = agent.evaluate(num_episodes=20)
    final_diversity = len(emotions_seen) / 8.0
    print(f"Final result: Reward={eval_reward:.2f}±{eval_std:.2f}, "
          f"Emotional Diversity={final_diversity:.2f}")
    
    env.close()
    return agent

if __name__ == "__main__":
    env = ImprovedEmotionSocialEnv(max_steps=500, start_trust=0.5, difficulty="medium")

    try:
        agent, metrics = train_emotional_agent(
            env_name=None,          
            env_obj=env,
            num_episodes=10000,       
            update_timestep=512,   
            emotion_weight=0.01,    
            save_results=True,
            show_plots=True
        )

        mean, std, _ = agent.evaluate(num_episodes=50)
        print(f"\n🎯 Final Evaluation: {mean:.1f} ± {std:.1f}")
        
        print("\n🧠🤖 EMOTIONAL REINFORCEMENT LEARNING")

        print("\n🎉 Training completed successfully!")
        print(f"\n KEY PERFORMANCE INDICATORS:")
        print(f"Final Mean Reward:       {metrics['mean_reward']:.2f}")
        print(f"Explained Variance:      {metrics['mean_explained_variance']:.3f}")
        print(f"Training Stability:      {1 / max(metrics['std_reward'], 1e-8):.3f}")
        print(f"Current Emotional State: {metrics['current_emotion']}")
        
        # Final diversity analysis
        diversity_report = agent.lovheim.get_diversity_report()
        print(f"Emotional Diversity:     {diversity_report['emotional_health']['diversity_score']:.3f}")
        print(f"Interventions Applied:   {diversity_report['diversity_interventions']}")

        curve_analysis = analyze_learning_curve(agent)
        if curve_analysis:
            print(f"\n📈 LEARNING CURVE ANALYSIS:")
            for phase, stats in curve_analysis.items():
                print(f"  {phase.title():12}: Mean={stats['mean_reward']:6.2f}, "
                      f"Trend={stats['trend']:+.3f}")

        print(f"\n✅ Enhanced system working with improved diversity!")

    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback; traceback.print_exc()

    print("\n🔬 Test quick_test_improved() for rapid validation")

def setup_for_colab():
    """Setup function for Google Colab users"""
    print("🧠🤖 EMOTIONAL RL FOR GOOGLE COLAB")
    print("=" * 50)
    print("1. Install requirements:")
    print("   !pip install torch gymnasium matplotlib numpy pandas")
    print("\n2. Upload your Python files to Colab")
    print("\n3. Run training with reduced episodes:")
    print("   agent, metrics = train_emotional_agent(")
    print("       env_name=None,")
    print("       env_obj=ImprovedEmotionSocialEnv(max_steps=500),")
    print("       num_episodes=1000,  # Reduced for Colab")
    print("       save_results=True)")
    print("\n4. Download results:")
    print("   from google.colab import files")
    print("   files.download('results_*.zip')")
    print("=" * 50)

def colab_demo():
    """Quick demo optimized for Google Colab"""
    print("🚀 Starting Colab-optimized demo...")
    
    # Smaller environment for faster training
    env = ImprovedEmotionSocialEnv(max_steps=500, start_trust=0.5, difficulty="easy")
    
    try:
        agent, metrics = train_emotional_agent(
            env_name=None,
            env_obj=env,
            num_episodes=10000,  # Reduced for demo
            update_timestep=512,  # More frequent updates
            emotion_weight=0.01,
            save_results=True,
            show_plots=True
        )
        
        print("\n✅ Demo completed successfully!")
        print(f"📊 Final metrics: {metrics}")
        
        # Trigger download in Colab
        # try:
        #     from google.colab import files
        #     import glob
            
        #     # Find the most recent results zip
        #     zip_files = glob.glob("results_*.zip")
        #     if zip_files:
        #         latest_zip = max(zip_files, key=os.path.getctime)
        #         print(f"\n📥 Downloading: {latest_zip}")
        #         files.download(latest_zip)
        # except ImportError:
        #     print("📝 Not running in Google Colab - download manually")
            
        return agent
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return None
