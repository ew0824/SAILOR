#!/usr/bin/env python3
"""
Timestep Selector for Speculative Decoding
Loads an episode and highlights selected timesteps to help identify critical states.
"""

import argparse
import pickle
import numpy as np
import cv2
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Dict
import sys
import os
from PIL import Image

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_episode(episodes_path: str, episode_id: str) -> Dict:
    """Load a specific episode from the episodes file."""
    print(f"📂 Loading episode {episode_id} from {episodes_path}...")
    
    with open(episodes_path, 'rb') as f:
        episodes = pickle.load(f)
    
    if episode_id not in episodes:
        available_episodes = list(episodes.keys())
        print(f"❌ Episode {episode_id} not found!")
        print(f"Available episodes: {available_episodes[:10]}...")
        return None
    
    episode = episodes[episode_id]
    print(f"✅ Loaded episode {episode_id} with {len(episode['state'])} timesteps")
    return episode


def create_highlighted_gif(episode: Dict, 
                          timesteps: List[int], 
                          output_path: str,
                          fps: int = 10,
                          highlight_color: tuple = (255, 0, 0)):  # Blue highlight
    """
    Create a GIF with highlighted timesteps showing both camera views.
    
    Args:
        episode: Episode data
        timesteps: List of timesteps to highlight
        output_path: Output GIF path
        fps: Frames per second
        highlight_color: RGB color for highlights (default: blue)
    """
    print(f"🎬 Creating highlighted GIF for timesteps: {timesteps}")
    
    # Get video dimensions from first frame
    first_agentview = episode['agentview_image'][0]
    first_eye_in_hand = episode['robot0_eye_in_hand_image'][0]
    height, width = first_agentview.shape[:2]
    
    # Create frames for GIF
    frames = []
    total_frames = len(episode['agentview_image'])
    
    for t in range(total_frames):
        # Get both camera views
        agentview_frame = episode['agentview_image'][t].copy()
        eye_in_hand_frame = episode['robot0_eye_in_hand_image'][t].copy()
        
        # Add highlight if this timestep is selected
        if t in timesteps:
            # Create a blue overlay for both views
            overlay_color = highlight_color
            
            # Add overlay to agentview
            overlay_agentview = agentview_frame.copy()
            cv2.rectangle(overlay_agentview, (0, 0), (width, height), overlay_color, -1)
            alpha = 0.3
            agentview_frame = cv2.addWeighted(agentview_frame, 1-alpha, overlay_agentview, alpha, 0)
            
            # Add overlay to eye_in_hand
            overlay_eye_in_hand = eye_in_hand_frame.copy()
            cv2.rectangle(overlay_eye_in_hand, (0, 0), (width, height), overlay_color, -1)
            eye_in_hand_frame = cv2.addWeighted(eye_in_hand_frame, 1-alpha, overlay_eye_in_hand, alpha, 0)
            
            # Add text indicator to both views
            cv2.putText(agentview_frame, f"TIMESTEP {t}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(eye_in_hand_frame, f"TIMESTEP {t}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add timestep counter to both views
        cv2.putText(agentview_frame, f"t={t}", (10, height-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(eye_in_hand_frame, f"t={t}", (10, height-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add camera labels
        cv2.putText(agentview_frame, "AGENT VIEW", (width-120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(eye_in_hand_frame, "EYE IN HAND", (width-120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Combine both views horizontally
        combined_frame = np.hstack([agentview_frame, eye_in_hand_frame])
        
        # Convert BGR to RGB for PIL
        combined_frame_rgb = cv2.cvtColor(combined_frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(combined_frame_rgb)
        frames.append(pil_image)
    
    # Save as GIF
    duration = int(1000 / fps)  # Convert fps to milliseconds
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0
    )
    
    print(f"✅ Highlighted GIF saved to {output_path}")


def create_timestep_summary(episode: Dict, timesteps: List[int], output_path: str):
    """Create a summary image showing the selected timesteps with both camera views."""
    print(f"📊 Creating timestep summary...")
    
    # Create subplot for each timestep (2 rows: agentview and eye_in_hand)
    n_timesteps = len(timesteps)
    fig, axes = plt.subplots(2, n_timesteps, figsize=(4*n_timesteps, 8))
    if n_timesteps == 1:
        axes = axes.reshape(2, 1)
    
    for i, t in enumerate(timesteps):
        if t < len(episode['agentview_image']):
            # Agent view (top row)
            agentview_frame = episode['agentview_image'][t]
            axes[0, i].imshow(agentview_frame)
            axes[0, i].set_title(f'Agent View - Timestep {t}')
            axes[0, i].axis('off')
            
            # Eye in hand view (bottom row)
            eye_in_hand_frame = episode['robot0_eye_in_hand_image'][t]
            axes[1, i].imshow(eye_in_hand_frame)
            axes[1, i].set_title(f'Eye in Hand - Timestep {t}')
            axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Timestep summary saved to {output_path}")


def suggest_critical_timesteps(episode: Dict) -> Dict[str, int]:
    """Suggest critical timesteps based on episode structure."""
    total_timesteps = len(episode['state'])
    
    suggestions = {
        'start': 0,
        'quarter': total_timesteps // 4,
        'middle': total_timesteps // 2,
        'three_quarters': 3 * total_timesteps // 4,
        'near_end': max(0, total_timesteps - 10),
        'end': total_timesteps - 1
    }
    
    print(f"📋 Episode has {total_timesteps} timesteps")
    print(f"💡 Suggested critical timesteps:")
    for name, timestep in suggestions.items():
        print(f"   {name}: {timestep}")
    
    return suggestions


def main():
    parser = argparse.ArgumentParser(description='Visualize episode with highlighted timesteps')
    parser.add_argument('--episodes', type=str, required=True,
                       help='Path to episodes pickle file')
    parser.add_argument('--episode_id', type=str, required=True,
                       help='Episode ID to analyze')
    parser.add_argument('--timesteps', type=int, nargs='+', default=[],
                       help='Timesteps to highlight')
    parser.add_argument('--output_dir', type=str, default='tts/timestep_analysis',
                       help='Output directory for videos and summaries')
    parser.add_argument('--fps', type=int, default=10,
                       help='Frames per second for video')
    parser.add_argument('--suggest', action='store_true',
                       help='Show suggested critical timesteps')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load episode
    episode = load_episode(args.episodes, args.episode_id)
    if episode is None:
        return
    
    # Show suggestions if requested
    if args.suggest:
        suggestions = suggest_critical_timesteps(episode)
        print(f"\n🎯 Use --timesteps to highlight specific timesteps")
        print(f"Example: --timesteps {suggestions['start']} {suggestions['middle']} {suggestions['near_end']}")
        return
    
    # Use provided timesteps or default to start, middle, near-end
    if not args.timesteps:
        total_timesteps = len(episode['state'])
        args.timesteps = [0, total_timesteps // 2, max(0, total_timesteps - 10)]
        print(f"📌 Using default timesteps: {args.timesteps}")
    
    # Create highlighted GIF
    gif_path = output_dir / f"{args.episode_id}_highlighted.gif"
    create_highlighted_gif(episode, args.timesteps, str(gif_path), args.fps)
    
    # Create timestep summary
    summary_path = output_dir / f"{args.episode_id}_summary.png"
    create_timestep_summary(episode, args.timesteps, str(summary_path))
    
    # Print episode info
    print(f"\n📊 Episode Information:")
    print(f"   Total timesteps: {len(episode['state'])}")
    print(f"   State dimension: {len(episode['state'][0])}")
    print(f"   Action dimension: {len(episode['action'][0])}")
    print(f"   Highlighted timesteps: {args.timesteps}")
    
    print(f"\n🎯 Next steps:")
    print(f"   1. Watch the highlighted GIF: {gif_path}")
    print(f"   2. Check the summary image: {summary_path}")
    print(f"   3. Use these timesteps in your prediction script")


if __name__ == "__main__":
    main() 