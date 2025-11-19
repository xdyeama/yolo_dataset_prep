"""
YOLO12 dataset structure generator.
Creates train/val/test splits and generates data.yaml configuration.
"""
import shutil
import random
from pathlib import Path
from typing import List, Dict, Tuple
import yaml


class YOLODatasetGenerator:
    """Generates YOLO12 format dataset structure."""
    
    def __init__(self, output_dir="yolo_dataset", train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
        """
        Initialize dataset generator.
        
        Args:
            output_dir: Root directory for YOLO dataset
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
        """
        self.output_dir = Path(output_dir)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1.0"
        
        # Create directory structure
        self.train_images_dir = self.output_dir / "train" / "images"
        self.train_labels_dir = self.output_dir / "train" / "labels"
        self.val_images_dir = self.output_dir / "val" / "images"
        self.val_labels_dir = self.output_dir / "val" / "labels"
        self.test_images_dir = self.output_dir / "test" / "images"
        self.test_labels_dir = self.output_dir / "test" / "labels"
        
        for dir_path in [self.train_images_dir, self.train_labels_dir,
                         self.val_images_dir, self.val_labels_dir,
                         self.test_images_dir, self.test_labels_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def create_dataset(self, images: List[Path], detections: Dict[Path, List[Dict]], 
                      class_mapping: Dict[str, int], seed=42):
        """
        Create YOLO dataset from images and detections.
        
        Args:
            images: List of image paths
            detections: Dictionary mapping image paths to detection lists
            class_mapping: Dictionary mapping class names to class IDs
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        
        # Shuffle images
        image_detection_pairs = [(img, detections.get(img, [])) for img in images]
        random.shuffle(image_detection_pairs)
        
        # Split data
        total = len(image_detection_pairs)
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)
        
        train_data = image_detection_pairs[:train_end]
        val_data = image_detection_pairs[train_end:val_end]
        test_data = image_detection_pairs[val_end:]
        
        print(f"Dataset split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")
        
        # Process each split
        self._process_split(train_data, self.train_images_dir, self.train_labels_dir, class_mapping)
        self._process_split(val_data, self.val_images_dir, self.val_labels_dir, class_mapping)
        self._process_split(test_data, self.test_images_dir, self.test_labels_dir, class_mapping)
        
        # Generate data.yaml
        self._generate_yaml(class_mapping)
    
    def _process_split(self, data: List[Tuple[Path, List[Dict]]], 
                      images_dir: Path, labels_dir: Path, class_mapping: Dict[str, int]):
        """Process a data split (train/val/test)."""
        for img_path, detections in data:
            # Copy image
            img_filename = img_path.name
            dest_img_path = images_dir / img_filename
            shutil.copy2(img_path, dest_img_path)
            
            # Create label file
            label_filename = img_path.stem + ".txt"
            label_path = labels_dir / label_filename
            
            with open(label_path, 'w') as f:
                for det in detections:
                    class_name = det.get('class', 'object')
                    class_id = class_mapping.get(class_name, 0)
                    bbox = det['bbox']
                    
                    # YOLO format: class_id x_center y_center width height
                    f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    def _generate_yaml(self, class_mapping: Dict[str, int]):
        """Generate data.yaml configuration file for YOLO."""
        # Sort classes by ID
        sorted_classes = sorted(class_mapping.items(), key=lambda x: x[1])
        class_names = [name for name, _ in sorted_classes]
        
        yaml_data = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': len(class_mapping),
            'names': class_names
        }
        
        yaml_path = self.output_dir / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
        
        print(f"Generated data.yaml at {yaml_path}")
        print(f"Classes: {class_names}")

