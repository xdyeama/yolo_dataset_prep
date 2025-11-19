"""
Helper script to set up SAM2 (Segment Anything Model 2).
This script helps download and configure SAM2 for the dataset generation pipeline.
"""
import subprocess
import sys
from pathlib import Path
import urllib.request
import os


def install_sam2():
    """Install SAM2 from GitHub."""
    print("Installing SAM2 from GitHub...")
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "git+https://github.com/facebookresearch/segment-anything-2.git"
        ])
        print("✓ SAM2 installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing SAM2: {e}")
        return False


def download_checkpoint(checkpoint_url, output_path):
    """Download SAM2 checkpoint file."""
    print(f"Downloading checkpoint from {checkpoint_url}...")
    print(f"Saving to {output_path}...")
    
    try:
        urllib.request.urlretrieve(checkpoint_url, output_path)
        print(f"✓ Checkpoint downloaded to {output_path}")
        return True
    except Exception as e:
        print(f"✗ Error downloading checkpoint: {e}")
        print("\nPlease manually download the checkpoint from:")
        print("https://github.com/facebookresearch/segment-anything-2")
        return False


def main():
    print("="*60)
    print("SAM2 Setup Script")
    print("="*60)
    
    # Install SAM2
    if not install_sam2():
        print("\nSetup incomplete. Please install SAM2 manually.")
        return
    
    print("\n" + "="*60)
    print("Next Steps:")
    print("="*60)
    print("1. Download a SAM2 checkpoint from:")
    print("   https://github.com/facebookresearch/segment-anything-2")
    print("\n2. Recommended checkpoints:")
    print("   - sam2_hiera_large.pt (best quality, requires more GPU memory)")
    print("   - sam2_hiera_base.pt (balanced)")
    print("   - sam2_hiera_tiny.pt (faster, less memory)")
    print("\n3. Place the checkpoint file in the project directory")
    print("\n4. Run the main script:")
    print("   python main.py --sam2_checkpoint sam2_hiera_large.pt")
    print("="*60)


if __name__ == "__main__":
    main()

