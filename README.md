# YOLO12 Dataset Generator from CCTV Videos

Automated pipeline for generating YOLO12 format datasets from CCTV footage using Segment Anything Model 2 (SAM2).

## Features

- **Video Frame Extraction**: Automatically extracts frames from MP4 videos at configurable intervals
- **SAM2 Object Detection**: Uses Meta's Segment Anything Model 2 for automatic object detection and segmentation
- **YOLO12 Format**: Generates complete YOLO12 dataset structure with train/val/test splits
- **Custom Classes**: Supports multiple object classes (repair_car, mechanic_1, mechanic_2, repair_instrument, etc.)

## Installation

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Install SAM2:**
```bash
# Option 1: Use the setup script
python setup_sam2.py

# Option 2: Manual installation
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

3. **Download SAM2 checkpoint:**
   - Visit: https://github.com/facebookresearch/segment-anything-2
   - Download a checkpoint file. Recommended options:
     - `sam2_hiera_large.pt` - Best quality (requires more GPU memory)
     - `sam2_hiera_base.pt` - Balanced option
     - `sam2_hiera_tiny.pt` - Faster, less memory
   - Place it in the project directory or specify the path with `--sam2_checkpoint`

## Usage

### Basic Usage

```bash
python main.py --video_dir raw_data --output_dir yolo_dataset
```

### Advanced Usage

```bash
python main.py \
    --video_dir raw_data \
    --output_dir yolo_dataset \
    --frame_interval 30 \
    --sam2_checkpoint sam2_hiera_large.pt \
    --classes repair_car mechanic_1 mechanic_2 repair_instrument \
    --train_ratio 0.7 \
    --val_ratio 0.2 \
    --test_ratio 0.1
```

### Command Line Arguments

- `--video_dir`: Directory containing input video files (default: `raw_data`)
- `--output_dir`: Output directory for YOLO dataset (default: `yolo_dataset`)
- `--frame_interval`: Extract every Nth frame (default: 30, ~1 frame per second at 30fps)
- `--sam2_checkpoint`: Path to SAM2 checkpoint file
- `--sam2_config`: SAM2 model configuration (default: `sam2_hiera_large.yaml`)
- `--classes`: List of class names (default: repair_car, mechanic_1, mechanic_2, repair_instrument)
- `--train_ratio`: Training set ratio (default: 0.7)
- `--val_ratio`: Validation set ratio (default: 0.2)
- `--test_ratio`: Test set ratio (default: 0.1)
- `--skip_extraction`: Skip video extraction if frames already exist
- `--skip_detection`: Skip detection if labels already exist

## Output Structure

The generated dataset follows YOLO12 format:

```
yolo_dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── data.yaml
```

## Training YOLO12

After generating the dataset, train YOLO12 with:

```bash
yolo train data=yolo_dataset/data.yaml model=yolo12n.pt epochs=100 imgsz=640
```

## Customization

### Adding More Classes

Edit the `--classes` argument or modify the default classes in `main.py`:

```python
--classes repair_car mechanic_1 mechanic_2 repair_instrument tool_box lift
```

### Improving Detection Quality

The current implementation uses heuristic-based classification. For better results:

1. **Use prompt points**: Modify `sam2_detector.py` to accept user-provided prompt points
2. **Add a classifier**: Integrate a separate classification model to better distinguish between classes
3. **Fine-tune SAM2**: Fine-tune SAM2 on your specific domain

### Adjusting Frame Extraction

- Lower `--frame_interval` for more frames (e.g., 15 for 2 fps)
- Higher `--frame_interval` for fewer frames (e.g., 60 for 0.5 fps)

## Notes

- SAM2 requires significant GPU memory. Ensure you have adequate resources.
- The detection quality depends on SAM2's automatic mask generation. For better results, consider providing prompt points or using a fine-tuned model.
- Class classification is currently heuristic-based. Consider adding a dedicated classifier for production use.

## Troubleshooting

### SAM2 Import Error
If you get import errors, ensure SAM2 is properly installed:
```bash
pip install git+https://github.com/facebookresearch/segment-anything-2.git
```

### CUDA Out of Memory
- Use a smaller SAM2 model (e.g., `sam2_hiera_tiny.yaml`)
- Process fewer frames at a time
- Reduce image resolution

### No Detections Found
- Check that SAM2 checkpoint is correctly loaded
- Verify video frames are being extracted correctly
- Consider adjusting SAM2 parameters or using prompt points

## License

This project uses:
- SAM2: Apache 2.0 License (Facebook Research)
- Ultralytics YOLO: AGPL-3.0 License

