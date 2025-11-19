"""
Main script for automated YOLO12 dataset generation from CCTV videos using SAM2.
"""
import argparse
from pathlib import Path
from tqdm import tqdm
import json

from video_extractor import VideoExtractor
from sam2_detector import SAM2Detector
from yolo_dataset_generator import YOLODatasetGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Generate YOLO12 dataset from CCTV videos using SAM2"
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default="raw_data",
        help="Directory containing input video files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="yolo_dataset",
        help="Output directory for YOLO dataset"
    )
    parser.add_argument(
        "--frame_interval",
        type=int,
        default=30,
        help="Extract every Nth frame (default: 30)"
    )
    parser.add_argument(
        "--sam2_checkpoint",
        type=str,
        default=None,
        help="Path to SAM2 checkpoint file"
    )
    parser.add_argument(
        "--sam2_config",
        type=str,
        default="sam2_hiera_large.yaml",
        help="SAM2 model configuration"
    )
    parser.add_argument(
        "--classes",
        type=str,
        nargs="+",
        default=["repair_car", "mechanic_1", "mechanic_2", "repair_instrument"],
        help="List of class names"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Training set ratio (default: 0.7)"
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation set ratio (default: 0.2)"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="Test set ratio (default: 0.1)"
    )
    parser.add_argument(
        "--skip_extraction",
        action="store_true",
        help="Skip video extraction if frames already exist"
    )
    parser.add_argument(
        "--skip_detection",
        action="store_true",
        help="Skip detection if labels already exist"
    )
    
    args = parser.parse_args()
    
    # Create class mapping
    class_mapping = {name: idx for idx, name in enumerate(args.classes)}
    print(f"Class mapping: {class_mapping}")
    
    # Step 1: Extract frames from videos
    print("\n" + "="*50)
    print("Step 1: Extracting frames from videos")
    print("="*50)
    
    extractor = VideoExtractor(
        output_dir="extracted_frames",
        frame_interval=args.frame_interval
    )
    
    if not args.skip_extraction:
        frame_paths = extractor.extract_from_directory(args.video_dir)
        print(f"Total frames extracted: {len(frame_paths)}")
    else:
        frame_paths = list(Path("extracted_frames").glob("*.jpg"))
        print(f"Using existing frames: {len(frame_paths)}")
    
    if not frame_paths:
        print("No frames found! Please check video directory and extraction settings.")
        return
    
    # Step 2: Run SAM2 detection
    print("\n" + "="*50)
    print("Step 2: Running SAM2 object detection")
    print("="*50)
    
    try:
        detector = SAM2Detector(
            model_cfg=args.sam2_config,
            checkpoint_path=args.sam2_checkpoint
        )
    except Exception as e:
        print(f"Error initializing SAM2: {e}")
        print("\nPlease ensure SAM2 is properly installed:")
        print("1. Install: pip install git+https://github.com/facebookresearch/segment-anything-2.git")
        print("2. Download checkpoint from: https://github.com/facebookresearch/segment-anything-2")
        return
    
    detections_dict = {}
    
    if not args.skip_detection:
        for frame_path in tqdm(frame_paths, desc="Processing frames"):
            try:
                detections = detector.detect_objects(frame_path)
                # Classify detections
                detections = detector.classify_detections(detections, class_mapping)
                detections_dict[frame_path] = detections
            except Exception as e:
                print(f"Error processing {frame_path}: {e}")
                detections_dict[frame_path] = []
    else:
        # Load existing detections if available
        print("Skipping detection (using --skip_detection flag)")
        detections_dict = {fp: [] for fp in frame_paths}
    
    # Filter out images with no detections (optional - you might want to keep them)
    frame_paths = [fp for fp in frame_paths if len(detections_dict.get(fp, [])) > 0]
    print(f"Frames with detections: {len(frame_paths)}")
    
    # Step 3: Generate YOLO dataset structure
    print("\n" + "="*50)
    print("Step 3: Generating YOLO dataset structure")
    print("="*50)
    
    dataset_generator = YOLODatasetGenerator(
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )
    
    dataset_generator.create_dataset(
        images=frame_paths,
        detections=detections_dict,
        class_mapping=class_mapping
    )
    
    print("\n" + "="*50)
    print("Dataset generation complete!")
    print("="*50)
    print(f"Dataset saved to: {Path(args.output_dir).absolute()}")
    print(f"Configuration file: {Path(args.output_dir) / 'data.yaml'}")
    print("\nYou can now train YOLO12 with:")
    print(f"  yolo train data={Path(args.output_dir) / 'data.yaml'} model=yolo12n.pt")


if __name__ == "__main__":
    main()

