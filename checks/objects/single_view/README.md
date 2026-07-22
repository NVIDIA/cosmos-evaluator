# Objects Single-View Processing

This module provides single-camera objects correspondence analysis between AV World Model and Cosmos generated video output.

## Architecture

The system is built with a modular design consisting of several core components:

### Modules

- **`cuboid.py`**: `Cuboid` - 3D geometry and projection operations for objects cuboids
- **`seg_helper.py`**: `SegHelper` - Instance segmentation model and mask processing
- **`processor.py`**: `ObjectsProcessor` - Main orchestrator for the entire pipeline
- **`importance_filter.py`**: `ImportanceFilter` - Filters objects based on distance, oncoming, and lane criteria
- **`visualization_helper.py`**: `VisualizationHelper` - Frame visualization with object overlays and filter markers

### Entry Point

- **`run.py`**: Main entry point with command line interface and configuration management
- **`api.py`**: Core processing logic that runs both static and dynamic processors

## Features

- **Modular Design**: Clean separation of concerns with reusable components
- **Configuration Management**: Uses `cosmos_evaluator.yaml` for configurable thresholds and parameters
- **Comprehensive Logging**: Detailed progress tracking and error handling with DEBUG mode support
- **Advanced Visualization**: Generates frame-by-frame visualizations with:
  - Green contours for scored objects
  - Filter markers for unprocessed objects (red dots for distance, blue crosses for oncoming, blue circles for lanes, orange crosses for occluded)
  - Track IDs in DEBUG mode
  - Frame index and legend
- **Performance Profiling**: Automatic timing statistics for segmentation, processing, and visualization
- **Statistics**: Provides detailed statistics on correspondence scores
- **Trial Mode**: Process limited frames for quick testing and debugging
- **JSON Output**: Results automatically saved to `{clip_id}.static.objects.results.json` and `{clip_id}.dynamic.objects.results.json` with compact array formatting
- **Error Handling**: Comprehensive error handling with clear error messages for missing data and invalid inputs

## Usage

### Command Line Interface

Both static (CWIP) and dynamic (SegFormer) processors run together in a single invocation.
If `--world_video_path` is omitted, only the dynamic (SegFormer) processor runs.

```bash
dazel run //checks/objects/single_view:run -- \
  --input_data /path/to/rds_hq/ \
  --clip_id <clip_id> \
  --camera_name camera_front_wide_120fov \
  --video_path /path/to/camera.mp4 \
  --world_video_path /path/to/world.mp4 \
  --output_dir /tmp/results
```

For SDG cloud inputs (metadata JSON or video UUID), use the unified SDG runner:

```bash
dazel run //checks/tools/sdg:run -- objects_single_view \
  --metadata_file /path/to/metadata.json \
  --camera_name camera_front_wide_120fov \
  --output_dir /tmp/results
```

### Inference Caching (SegFormer and CWIP)

Both the dynamic (SegFormer) and static (CWIP) processors cache their inference
outputs to disk by default.  This is useful for KPI evaluation runs that re-process
the same video multiple times with different world model perturbations, since inference
accounts for the majority of runtime and depends only on the video content, not on
world model metadata.

Caches are stored automatically — no configuration needed. Pass `--no_cache` to
disable caching (e.g. when testing with a modified model).

Cache layout:
- `~/.cache/cosmos_evaluator/inference/<clip_id>/`

| Processor | Cached artifact | Cache key | File layout |
|-----------|----------------|-----------|-------------|
| Dynamic (SegFormer) | Per-frame resized segmentation masks | `SHA-256(resolved_camera_video_path)[:16]` | `<cache_dir>/<video_hash>/frame_<N>.pt` |
| Static (CWIP) | Full inference result (similarity indices, type indices, raw type logits) | `SHA-256(resolved_camera_path + "\|" + resolved_world_path)[:16]` | `<cache_dir>/<pair_hash>/inference.pt` |

**Cache key note**: Both caches use the *resolved absolute path string* as the key,
not the file contents.  Two runs pointing at the same path always share a cache entry;
the same file accessed via a different path (symlink, re-download) will produce a cache
miss.

```bash
# First run: inference is executed and results are cached to ~/.cache/cosmos_evaluator/inference/<clip_id>/
dazel run //checks/objects/single_view:run -- \
  --video_path /data/clip.mp4 --world_video_path /data/world.mp4 <other args>

# Subsequent runs: both SegFormer masks and CWIP outputs are loaded from cache
dazel run //checks/objects/single_view:run -- \
  --video_path /data/clip.mp4 --world_video_path /data/world.mp4 <other args with different WM>

# Disable caching (e.g. after updating a model)
dazel run //checks/objects/single_view:run -- \
  --video_path /data/clip.mp4 --world_video_path /data/world.mp4 --no_cache <other args>
```

### Configuration

The system uses `cosmos_evaluator.yaml` by default for configuration:

```yaml
av.objects_single_view:
  overlap_check:
    vehicle:
      method: bev
      threshold: 0.5
    pedestrian:
      method: image
      threshold: 0.3
    motorcycle:
      method: bev
      threshold: 0.4
    bicycle:
      method: image
      threshold: 0.3

  importance_filter:
    distance_threshold_m: 50.0
    skip_oncoming_objects: true
    relevant_lanes: ["ego", "left", "right"]
```

## Processing Pipeline

1. **Data Loading**: Load camera poses, intrinsics, and object data from the dataset
2. **Video Processing**: Process video frames through instance segmentation model
3. **Object Analysis**: For each frame, analyze correspondence between:
   - World model cuboids (projected to image space)
   - Segmentation masks (detected objects in image)
4. **Importance Filtering**: Apply filters for distance, oncoming, and lane-based criteria
5. **Score Computation**: Calculate correspondence scores based on overlap
6. **Matrix Building**: Build 2D score matrix (frames × track_ids) with NaN for missing observations
7. **Statistics**: Compute overall statistics using robust NaN-aware methods
8. **Performance Profiling**: Track timing for segmentation, processing, and visualization steps

## Output

- **Score Matrix**: 2D NumPy array (frames × track_ids) with correspondence scores
- **JSON Results**: Results saved to `{clip_id}.static.objects.results.json` and `{clip_id}.dynamic.objects.results.json` with compact array formatting
- **Statistics**: Console output with processing statistics (mean, std, min, max)
- **Track IDs**: Set of all unique track IDs processed
- **Tracks Summary**: Unified list of tracks, each with `track_id`, `object_type`, `object_type_index` (static objects only), and `processor_output` (integer counts aligned to `processor_output_labels`)
- **Detailed Results**: Optional verbose output with detailed results
- **Performance Summary**: Timing statistics for segmentation, processing, and visualization
- **Visualization**: Frame-by-frame visualization with object overlays and filter markers
- **Log Files**: Detailed logs with DEBUG information when verbose mode is enabled

### JSON Results Format

Results are automatically saved to `{clip_id}.static.objects.results.json` and `{clip_id}.dynamic.objects.results.json`:

```json
{
  "processed_frames": 150,
  "track_ids": [5,12,23,45,67],
  "processed_frame_ids": [0,5,10,15,20],
  "processor_output_labels": ["scored", "occluded", "distance_threshold_m (100m)"],
  "tracks": [
    {
      "track_id": 5,
      "object_type": "Car",
      "processor_output": [10, 2, 10]
    },
    {
      "track_id": 12,
      "object_type": "Pedestrian",
      "processor_output": [8, 0, 0]
    },
    {
      "track_id": 1001,
      "object_type": "LaneLine",
      "object_type_index": 19,
      "processor_output": [150, 0, 0]
    }
  ],
  "score_matrix": {
    "format": "sparse",
    "shape": [150, 5],
    "data": [
      {"frame_idx": 0, "track_idx": 0, "score": 0.85},
      {"frame_idx": 0, "track_idx": 1, "score": 0.72}
    ]
  },
  "mean_score": 0.723,
  "std_score": 0.234,
  "min_score": 0.001,
  "max_score": 0.998
}
```

Note: The `object_type_index` field is only present for static objects (lane lines, road boundaries, traffic lights, traffic signs, wait lines, crosswalks) and corresponds to the CWIP model's object type classification.

## Example Output

```bash
Configuration loaded successfully:
  - Overlap check: {'vehicle': {'method': 'bev', 'threshold': 0.5}, ...}
  - Importance filter: {'distance_threshold_m': 50.0, ...}
  - Model device: cuda

Processing with arguments:
  - Input data: ~/rds_hq/
  - Clip ID: cc998c05-705c-4f3a-ae9a-f1dd3cb0e3f0_563770219000
  - Camera name: camera_front_wide_120fov
  - Video path: ~/rendered_wm/cc998c05-705c-4f3a-ae9a-f1dd3cb0e3f0_563770219000_Original.mp4
  - World video path: ~/rendered_wm/cc998c05-705c-4f3a-ae9a-f1dd3cb0e3f0_563770219000_WM.mp4
  - Output directory: /tmp/masks_cc998c05-705c-4f3a-ae9a-f1dd3cb0e3f0_563770219000
  - Log level: INFO

Starting object processing...
INFO: Loading data for clip cc998c05-705c-4f3a-ae9a-f1dd3cb0e3f0_563770219000
INFO: Starting frame processing
INFO: Processed frame 0
INFO: Processed frame 10
...

============================================================
PERFORMANCE PROFILING SUMMARY
============================================================
segmentation:
  Total: 12.345s (45.2%)
  Average: 0.082s
  Count: 150
  Range: 0.075s - 0.095s
processing:
  Total: 10.234s (37.5%)
  Average: 0.068s
  Count: 150
  Range: 0.062s - 0.078s
visualization:
  Total: 4.789s (17.3%)
  Average: 0.032s
  Count: 150
  Range: 0.028s - 0.041s

Total processing time: 27.368s
============================================================

Processing complete!

=== STATIC Processor Results ===
  - Total frames processed: 150
  - Unique track IDs: 23
  - Score matrix shape: (150, 24)
  - Mean correspondence score: 0.723
  - Score range: 0.000 - 1.000
  - Standard deviation: 0.234

=== DYNAMIC Processor Results ===
  - Total frames processed: 150
  - Unique track IDs: 23
  - Score matrix shape: (150, 24)
  - Mean correspondence score: 0.812
  - Score range: 0.000 - 1.000
  - Standard deviation: 0.189
```

## Error Handling

The system provides comprehensive error handling:
- **Data Loading**: Clear error messages for missing camera data or invalid model types
- **Configuration**: Validation of config file paths and parameters
- **Processing**: Graceful handling of missing object data and invalid inputs

## Troubleshooting

### Common Issues

1. **Missing Camera Data**: Ensure camera intrinsics files exist in the dataset
2. **Invalid Model Types**: Use "pinhole" or "ftheta" for camera model types
3. **Memory Issues**: Use trial mode (`--trial N`) for large videos
4. **CUDA Errors**: Fallback to CPU processing if GPU unavailable

### Debug Mode

Use `--verbose DEBUG` for detailed logging and visualization with track IDs.

## Development

### Adding New Object Types

To add support for new object types (e.g., trucks, motorcycles):

1. Update the configuration in `cosmos_evaluator.yaml` under `av.objects_single_view.overlap_check`
2. Modify `ObjectsProcessor._get_objects_by_class()` to map new object types
3. Add corresponding segmentation class support in `SegHelper.get_class_mask()`

### Extending Importance Filters

To add new filtering criteria:

1. Add new filter methods to `ImportanceFilter` class
2. Update the filter configuration in `cosmos_evaluator.yaml`
3. Modify `ImportanceFilter.should_process_object()` to include new checks

### Debugging and Logging

The system provides comprehensive debugging capabilities:

- **DEBUG Mode**: Use `--verbose DEBUG` to enable detailed logging including:
  - Ego position and orientation in world coordinates
  - Object positions in both ego and world coordinates
  - Track IDs displayed on visualization
  - Detailed filter reasoning
- **Trial Mode**: Use `--trial N` to process only the first N frames for quick testing
- **Performance Profiling**: Automatic timing statistics for segmentation, processing, and visualization
- **Log Files**: Clean log files (cleared at each run) with detailed processing information

### Performance Optimization

- The system uses CUDA for model inference when available
- Consider batch processing for multiple clips
- Profile and optimize data loading for large datasets
