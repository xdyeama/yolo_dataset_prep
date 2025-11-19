"""
SAM2 (Segment Anything Model 2) integration for object detection and bounding box generation.
"""
import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from PIL import Image
import json

try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    SAM2_AVAILABLE = True
except ImportError:
    try:
        # Alternative import paths
        import sys
        from pathlib import Path
        sam2_path = Path(__file__).parent / "sam2"
        if sam2_path.exists():
            sys.path.insert(0, str(sam2_path.parent))
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            SAM2_AVAILABLE = True
        else:
            SAM2_AVAILABLE = False
    except:
        SAM2_AVAILABLE = False
        print("Warning: SAM2 not available. Please install segment-anything-2")


class SAM2Detector:
    """Uses SAM2 for automatic object detection and bounding box generation."""
    
    def __init__(self, model_cfg="sam2_hiera_large.yaml", checkpoint_path=None, device=None):
        """
        Initialize SAM2 detector.
        
        Args:
            model_cfg: SAM2 model configuration file (can be just name like "sam2_hiera_large.yaml")
            checkpoint_path: Path to SAM2 checkpoint file
            device: Device to run inference on ('cuda' or 'cpu')
        """
        if not SAM2_AVAILABLE:
            raise ImportError("SAM2 is not installed. Please install segment-anything-2")
        
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Initialize SAM2 model
        if checkpoint_path is None:
            # Default checkpoint paths (user should download these)
            checkpoint_path = "sam2_hiera_large.pt"
        
        # Handle config file path - resolve to absolute path
        model_cfg_path = Path(model_cfg).resolve()
        if model_cfg_path.exists():
            # Use absolute path as string
            model_cfg = str(model_cfg_path)
        else:
            # Try to find config in sam2 directory
            try:
                import sam2
                sam2_path = Path(sam2.__file__).parent
                possible_cfg = sam2_path / "configs" / Path(model_cfg).name
                if possible_cfg.exists():
                    model_cfg = str(possible_cfg.resolve())
                else:
                    # Use config name as-is, SAM2/Hydra might handle it
                    model_cfg = str(Path(model_cfg).name)
            except:
                # Fallback: use the original string
                pass
        
        # Ensure checkpoint path is absolute
        checkpoint_path = str(Path(checkpoint_path).resolve()) if checkpoint_path else None
        
        self.predictor = None
        self._load_model(model_cfg, checkpoint_path)
    
    def _load_model(self, model_cfg, checkpoint_path):
        """Load SAM2 model."""
        try:
            from pathlib import Path
            import os
            import shutil
            
            # Check if model_cfg is a file path
            cfg_path = Path(model_cfg)
            if cfg_path.exists() and cfg_path.suffix == '.yaml':
                # SAM2 uses Hydra which expects configs in its search path
                # We'll use Hydra's compose API to load the config
                try:
                    from hydra import compose, initialize_config_dir
                    from hydra.core.global_hydra import GlobalHydra
                    
                    # Clear any existing Hydra instance
                    GlobalHydra.instance().clear()
                    
                    # Get the config directory (parent of the config file)
                    config_dir = str(cfg_path.parent.resolve())
                    config_name = cfg_path.stem
                    
                    print(f"Loading SAM2 config from: {config_dir}/{config_name}")
                    print(f"Checkpoint: {checkpoint_path}")
                    
                    # Initialize Hydra with the config directory
                    with initialize_config_dir(config_dir=config_dir, version_base=None):
                        # Compose the config
                        cfg = compose(config_name=config_name)
                        # Build the model using the composed config
                        sam2_model = build_sam2(cfg, checkpoint_path, device=self.device)
                        
                except ImportError:
                    # Fallback: try direct path or copy to current directory
                    print("Hydra compose not available, trying alternative method...")
                    model_cfg_str = str(cfg_path.resolve())
                    try:
                        sam2_model = build_sam2(model_cfg_str, checkpoint_path, device=self.device)
                    except Exception as e1:
                        # Try copying config to current directory
                        print(f"Direct path failed: {e1}")
                        print("Trying with config file in current directory...")
                        cfg_name = cfg_path.name
                        current_cfg = Path(cfg_name)
                        if not current_cfg.exists() or current_cfg.stat().st_mtime < cfg_path.stat().st_mtime:
                            shutil.copy2(cfg_path, cfg_name)
                        sam2_model = build_sam2(cfg_name, checkpoint_path, device=self.device)
                except Exception as e_hydra:
                    # If Hydra method fails, try fallback
                    print(f"Hydra compose failed: {e_hydra}")
                    print("Trying fallback method...")
                    model_cfg_str = str(cfg_path.resolve())
                    try:
                        sam2_model = build_sam2(model_cfg_str, checkpoint_path, device=self.device)
                    except Exception as e2:
                        # Last resort: copy to current dir
                        cfg_name = cfg_path.name
                        current_cfg = Path(cfg_name)
                        if not current_cfg.exists() or current_cfg.stat().st_mtime < cfg_path.stat().st_mtime:
                            shutil.copy2(cfg_path, cfg_name)
                        sam2_model = build_sam2(cfg_name, checkpoint_path, device=self.device)
            else:
                # Config name (Hydra will resolve it from its search path)
                print(f"Loading SAM2 model with config name: {model_cfg}")
                print(f"Checkpoint: {checkpoint_path}")
                sam2_model = build_sam2(model_cfg, checkpoint_path, device=self.device)
            
            self.predictor = SAM2ImagePredictor(sam2_model)
            print("SAM2 model loaded successfully")
        except Exception as e:
            print(f"Error loading SAM2 model: {e}")
            import traceback
            traceback.print_exc()
            print(f"Config path used: {model_cfg}")
            print(f"Checkpoint path used: {checkpoint_path}")
            print("Note: You may need to download SAM2 checkpoints from:")
            print("https://github.com/facebookresearch/segment-anything-2")
            raise
    
    def detect_objects(self, image_path: Path, prompt_points: Optional[List[Tuple[int, int]]] = None,
                      prompt_labels: Optional[List[int]] = None) -> List[Dict]:
        """
        Detect objects in an image using SAM2.
        
        Args:
            image_path: Path to the image
            prompt_points: Optional list of (x, y) points to guide detection
            prompt_labels: Optional list of labels (1 for foreground, 0 for background)
            
        Returns:
            List of detection dictionaries with 'bbox', 'mask', 'score', 'class'
        """
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image_rgb.shape[:2]
        
        self.predictor.set_image(image_rgb)
        
        # If no prompts provided, use automatic mask generation
        # Note: SAM2 might require prompts, so we'll generate a grid of points
        if prompt_points is None:
            # Generate grid points for automatic detection
            grid_size = 5
            x_coords = np.linspace(w // 4, 3 * w // 4, grid_size)
            y_coords = np.linspace(h // 4, 3 * h // 4, grid_size)
            prompt_points = [(int(x), int(y)) for y in y_coords for x in x_coords]
            prompt_labels = [1] * len(prompt_points)
        
        # Use prompt points
        input_points = np.array(prompt_points)
        input_labels = np.array(prompt_labels) if prompt_labels else np.ones(len(prompt_points))
        
        try:
            masks, scores, logits = self.predictor.predict(
                point_coords=input_points,
                point_labels=input_labels,
                multimask_output=True
            )
        except Exception as e:
            # Fallback: try without multimask
            try:
                masks, scores, logits = self.predictor.predict(
                    point_coords=input_points,
                    point_labels=input_labels,
                    multimask_output=False
                )
            except Exception as e2:
                print(f"Error in SAM2 prediction: {e2}")
                return []
        
        detections = []
        for i, (mask, score) in enumerate(zip(masks, scores)):
            # Convert mask to bounding box
            bbox = self._mask_to_bbox(mask, w, h)
            if bbox is not None:
                detections.append({
                    'bbox': bbox,  # [x_center, y_center, width, height] normalized
                    'mask': mask,
                    'score': float(score),
                    'class': 'object'  # Default class, will be updated later
                })
        
        return detections
    
    def _mask_to_bbox(self, mask: np.ndarray, img_width: int, img_height: int) -> Optional[Tuple[float, float, float, float]]:
        """
        Convert binary mask to YOLO format bounding box.
        
        Args:
            mask: Binary mask array
            img_width: Image width
            img_height: Image height
            
        Returns:
            Bounding box in YOLO format [x_center, y_center, width, height] normalized (0-1)
        """
        # Find bounding box from mask
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        if not np.any(rows) or not np.any(cols):
            return None
        
        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        
        # Convert to YOLO format (normalized center coordinates and dimensions)
        x_center = (x_min + x_max) / 2.0 / img_width
        y_center = (y_min + y_max) / 2.0 / img_height
        width = (x_max - x_min) / img_width
        height = (y_max - y_min) / img_height
        
        # Ensure values are within [0, 1]
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))
        
        return (x_center, y_center, width, height)
    
    def classify_detections(self, detections: List[Dict], class_mapping: Dict[str, int]) -> List[Dict]:
        """
        Classify detections based on size, position, or other heuristics.
        This is a placeholder - in practice, you might want to use a classifier model.
        
        Args:
            detections: List of detection dictionaries
            class_mapping: Dictionary mapping class names to class IDs
            
        Returns:
            List of detections with updated class information
        """
        # Simple heuristic-based classification
        # You can enhance this with actual classification models
        for det in detections:
            bbox = det['bbox']
            width, height = bbox[2], bbox[3]
            area = width * height
            
            # Heuristic: larger objects are likely cars
            if area > 0.3:
                det['class'] = 'repair_car'
            elif area > 0.1:
                det['class'] = 'mechanic_1'  # Could be mechanic or instrument
            else:
                det['class'] = 'repair_instrument'
        
        return detections

