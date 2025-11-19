"""
Video frame extraction module for converting videos to images.
"""
import cv2
import os
from pathlib import Path
from tqdm import tqdm


class VideoExtractor:
    """Extracts frames from video files at specified intervals."""
    
    def __init__(self, output_dir="extracted_frames", frame_interval=30):
        """
        Initialize the video extractor.
        
        Args:
            output_dir: Directory to save extracted frames
            frame_interval: Extract every Nth frame (default: 30, ~1 frame per second at 30fps)
        """
        self.output_dir = Path(output_dir)
        self.frame_interval = frame_interval
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_frames(self, video_path, video_name=None):
        """
        Extract frames from a video file.
        
        Args:
            video_path: Path to the video file
            video_name: Optional name prefix for output frames
            
        Returns:
            List of paths to extracted frame images
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if video_name is None:
            video_name = video_path.stem
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frame_paths = []
        frame_count = 0
        saved_count = 0
        
        print(f"Extracting frames from {video_path.name}...")
        print(f"FPS: {fps:.2f}, Total frames: {total_frames}")
        
        with tqdm(total=total_frames, desc="Extracting frames") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % self.frame_interval == 0:
                    frame_filename = f"{video_name}_frame_{saved_count:06d}.jpg"
                    frame_path = self.output_dir / frame_filename
                    cv2.imwrite(str(frame_path), frame)
                    frame_paths.append(frame_path)
                    saved_count += 1
                
                frame_count += 1
                pbar.update(1)
        
        cap.release()
        print(f"Extracted {saved_count} frames from {video_path.name}")
        return frame_paths
    
    def extract_from_directory(self, video_dir):
        """
        Extract frames from all video files in a directory.
        
        Args:
            video_dir: Directory containing video files
            
        Returns:
            List of all extracted frame paths
        """
        video_dir = Path(video_dir)
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
        
        video_files = []
        for ext in video_extensions:
            video_files.extend(video_dir.glob(f'*{ext}'))
            video_files.extend(video_dir.glob(f'*{ext.upper()}'))
        
        all_frame_paths = []
        for video_file in video_files:
            try:
                frame_paths = self.extract_frames(video_file)
                all_frame_paths.extend(frame_paths)
            except Exception as e:
                print(f"Error processing {video_file}: {e}")
                continue
        
        return all_frame_paths

