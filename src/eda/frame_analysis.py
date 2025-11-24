import av
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "frame_analysis_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def visualize_sampled_frames(video_path, fps=6, max_frames=120, save_plot=False):
    """
    Visualize sampled frames from a video for manual validation.
    
    Args:
        video_path: Path to the video file
        fps: Target sampling rate (frames per second)
        max_frames: Maximum number of frames to extract
        save_plot: Whether to save the visualization
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] Video file not found: {video_path}")
        return
    
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'

        video_fps = float(stream.average_rate)
        video_duration = float(stream.duration * stream.time_base)
        total_frames = int(stream.duration * stream.average_rate * stream.time_base)
        frame_interval = int(video_fps / fps)

        print(f"[INFO] Video: {os.path.basename(video_path)}")
        print(f"[INFO] Duration: {video_duration:.1f}s")
        print(f"[INFO] Original FPS: {video_fps:.1f}")
        print(f"[INFO] Total frames: {total_frames}")
        print(f"[INFO] Sampling every {frame_interval} frames ({fps} FPS)")

        frames = []
        timestamps = []
        
        for idx, frame in enumerate(container.decode(video=0)):
            if len(frames) >= max_frames:
                break
            if idx % frame_interval == 0:
                frames.append(frame.to_image())
                timestamp = (idx / video_fps)
                timestamps.append(timestamp)

        print(f"[INFO] Extracted {len(frames)} frames")
        print(f"[INFO] Coverage: {timestamps[-1]:.1f}s / {video_duration:.1f}s ({timestamps[-1]/video_duration*100:.1f}%)")

        cols = min(6, len(frames))
        rows = (len(frames) + cols - 1) // cols
        fig = plt.figure(figsize=(18, rows * 3))
        
        for i, (img, timestamp) in enumerate(zip(frames, timestamps)):
            plt.subplot(rows, cols, i + 1)
            plt.imshow(img)
            plt.axis("off")
            plt.title(f"Frame {i+1}\n{timestamp:.1f}s", fontsize=10, pad=10)
        
        plt.suptitle(f'Sampled Frames: {os.path.basename(video_path)}\n'
                    f'Sampling: {fps} FPS | Original: {video_fps:.1f} FPS | '
                    f'Interval: every {frame_interval} frames', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_plot:
            filename = f"frame_analysis_{os.path.splitext(os.path.basename(video_path))[0]}.png"
            output_path = os.path.join(OUTPUT_DIR, filename)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Saved visualization: {output_path}")
        
        plt.show()
        
        print(f"\n[ANALYSIS] Frame sampling validation:")
        print(f"  • Sampling rate: {fps} FPS (every {1/fps:.2f}s)")
        print(f"  • Time between frames: {timestamps[1] - timestamps[0]:.2f}s")
        print(f"  • Coverage: {len(frames)} frames over {timestamps[-1]:.1f}s")
            
        container.close()
        
    except Exception as e:
        print(f"[ERROR] Failed to process video: {str(e)}")

def analyze_multiple_videos(video_paths, fps=6, max_frames=24):
    """Quick analysis of multiple videos with fewer frames per video"""
    print(f"[INFO] Analyzing {len(video_paths)} videos. Plots will be saved in: {OUTPUT_DIR}/")
    for video_path in video_paths:
        print(f"\n{'='*60}")
        visualize_sampled_frames(video_path, fps=fps, max_frames=max_frames, save_plot=True)

if __name__ == "__main__":
    print(f"[INFO] Plots will be saved in: {OUTPUT_DIR}/")
    
    video_path = "/Users/tathagatachattopadhyay/Desktop/videos_sign/raw_videos/_fZbAxSSbX4_15-5-rgb_front.mp4"
    visualize_sampled_frames(video_path, fps=6, max_frames=120, save_plot=True)