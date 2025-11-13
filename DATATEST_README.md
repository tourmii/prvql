# PRVQL Datatest - Custom Object Tracking Inference

This module enables running PRVQL inference on custom test videos with query images.

## Directory Structure

Your test data should be organized as follows:

```
datatest/
├── ObjectName_0/
│   ├── drone_video.mp4
│   └── object_images/
│       ├── img_1.jpg
│       ├── img_2.jpg
│       └── img_3.jpg
├── ObjectName_1/
│   ├── drone_video.mp4
│   └── object_images/
│       └── ref.jpg
...
```

- Each test case is a folder with format `ObjectName_N`
- `drone_video.mp4`: The video to process
- `object_images/`: Reference images of the object to track (first image will be used)

## Usage

### 1. Prepare Your Data

Place your test videos in the `datatest/` directory following the structure above.

### 2. Run Inference

```bash
bash test_datatest.sh
```

Or run directly with Python:

```bash
python inference_predict_datatest.py --cfg config/val.yaml --datatest-dir ./datatest
```

### 3. Check Results

Results will be saved in the output directory:

- **Predictions**: `output_egotrack/proposal_15/inference_cache_datatest/`
  - `.pt` files containing bounding boxes and confidence scores for each frame
  
- **Visualizations**: `output_egotrack/proposal_15/visualizations/`
  - `.gif` files showing tracking results with bounding boxes
  - `*_query.png` files showing the reference query image used

## Configuration

Edit `config/val.yaml` to adjust settings:

- `model.cpt_path`: Path to model checkpoint
- `dataset.query_size`: Size of query image (default: 448)
- `dataset.clip_num_frames`: Frames processed per batch (default: 30)
- `train.batch_size`: Batch size for inference (default: 4)

## Output Format

Each `.pt` file contains a dictionary:
```python
{
    'ret_bboxes': torch.Tensor,  # Shape: [num_frames, 4] (x1, y1, x2, y2)
    'ret_scores': torch.Tensor   # Shape: [num_frames] (confidence scores)
}
```

Load results:
```python
import torch
results = torch.load('path/to/result.pt')
bboxes = results['ret_bboxes']  # Bounding boxes
scores = results['ret_scores']   # Confidence scores
```

## Example

Given this structure:
```
datatest/
├── Backpack_0/
│   ├── drone_video.mp4       # 1920x1080, 600 frames
│   └── object_images/
│       └── backpack_ref.jpg
```

Running inference will:
1. Load the video and reference image
2. Process all 600 frames searching for the backpack
3. Save predictions to `Backpack_0_test_test.pt`
4. Generate `Backpack_0_test_test.gif` showing tracking results

## Visualization

The generated GIF shows:
- Green bounding boxes where the object is detected
- Confidence scores displayed above boxes
- Maximum 300 frames to prevent memory issues
- 5 FPS playback speed (200ms per frame)

## Troubleshooting

**Error: "No valid test cases found"**
- Check that your folders contain both `drone_video.mp4` and `object_images/`

**Error: "Import module X could not be resolved"**
- These are false lint errors, ignore them if the script runs correctly

**Memory issues**
- Reduce `train.batch_size` in config
- Videos are automatically limited to 300 frames for visualization
- Large videos will process but only first 300 frames are visualized

**No detections**
- Check that query image clearly shows the object
- Verify model checkpoint path is correct
- Object may not appear in video or be occluded

## Files

- `inference_predict_datatest.py`: Main inference script
- `evaluation/task_inference_predict_datatest.py`: Task processing with visualization
- `test_datatest.sh`: Convenience script to run inference
- `config/val.yaml`: Configuration file

## Notes

- Only the first image in `object_images/` is used as query
- The entire video is searched (from frame 0 to end)
- Visualization generation is automatic
- Results are cached - delete `.pt` files to recompute
