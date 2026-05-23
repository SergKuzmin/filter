# Thermal Frame Filter

Fast modular v1 quality filter for thermal camera frames from a drone without
GPS dependency.

The filter returns only a boolean decision. A frame is accepted only when every
configured check passes. On the first failure, processing stops and the failed
check returns one rejection reason.

## Requirements

- Python `>=3.10,<3.11`
- `numpy`
- `opencv-python`

Create and use the local environment:

```bash
uv venv --python 3.10 .venv
uv pip install -e ".[dev]" --python .venv/bin/python
source .venv/bin/activate
```

Run tests:

```bash
.venv/bin/python -m pytest -q
```

## Input Types

```python
class Frame(NamedTuple):
    video_frame: VideoFrame
    telemetry: Telemetry


class VideoFrame(NamedTuple):
    idx: int
    timestamp: float
    image: np.ndarray
    fov: float | None = None


class Telemetry(NamedTuple):
    idx: int
    timestamp: float
    status: int
    rotation: Rotation | None
    altitude: float
    point: GCSPoint | None = None
    speed: float | None = None
    throttle: int | None = None


class Rotation(NamedTuple):
    pitch: float
    roll: float
    yaw: float
```

In v1 only image data and `telemetry.rotation` with `telemetry.timestamp` are
used. GPS point, status, altitude, speed, and throttle are intentionally ignored.

## Result

```python
@dataclass
class FilterResult:
    ok: bool
    reason: str | None = None
    filter_name: str | None = None
    metrics: dict[str, float | int | str | bool | None] = field(default_factory=dict)
```

Rules:

- `ok=True` means the frame passed.
- `ok=True` keeps `reason=None`.
- `ok=False` contains one rejection reason.
- `FastFrameFilter` stops after the first failed check.
- Metrics are diagnostics only; there is no score.

## Usage

```python
from thermal_frame_filter import (
    FastFrameFilter,
    ImageQualityCheck,
    ImageQualityConfig,
    RotationRateCheck,
    RotationRateConfig,
)

image_check = ImageQualityCheck(ImageQualityConfig())
rotation_check = RotationRateCheck(RotationRateConfig())

frame_filter = FastFrameFilter([
    image_check,
    rotation_check,
])

result = frame_filter.check(frame)

if result.ok:
    handle_good_frame(frame)
else:
    log_rejected_frame(result.filter_name, result.reason, result.metrics)
```

## Checks

### `ImageQualityCheck`

Fast image quality check for thermal frames.

Processing:

1. Validate image.
2. Convert 3-channel images to grayscale.
3. Downscale to `resize_width`, default `160`.
4. Compute thermal contrast.
5. Compute saturation ratio.
6. Compute blur score with variance of Laplacian.

Supported image data:

- `uint8`
- `uint16`
- floating point arrays

Failure order:

1. `invalid_image`
2. `low_contrast`
3. `high_saturation`
4. `blur`

Metrics:

- `contrast`
- `saturation_ratio`
- `blur_score`
- `resized_shape`

Default config:

```python
ImageQualityConfig(
    resize_width=160,
    percentile_low=5.0,
    percentile_high=95.0,
    min_contrast=15.0,
    max_saturation_ratio=0.08,
    min_blur_score=8.0,
    saturation_low_percentile=1.0,
    saturation_high_percentile=99.0,
)
```

### `RotationRateCheck`

Stateful telemetry check for sudden orientation changes.

Behavior:

- Uses only `telemetry.rotation` and `telemetry.timestamp`.
- Does not filter absolute pitch, roll, or yaw.
- Stores previous rotation and timestamp inside the check instance.
- First frame passes.
- `rotation is None` passes and does not update state.
- `dt <= 0` passes.
- Yaw delta uses wrap-around via `angle_delta_deg`.
- State is updated even when the current frame fails.

Failure reason:

- `high_angular_rate`

Metrics:

- `dt`
- `delta_pitch`
- `delta_roll`
- `delta_yaw`
- `angular_rate_deg_s`
- `max_angular_rate_deg_s`

Default config:

```python
RotationRateConfig(max_angular_rate_deg_s=60.0)
```

## Architecture

The v1 architecture is intentionally simple:

- A check implements `FrameCheck`.
- Each check owns its state.
- There is no shared filter context.
- There is no score.
- There are no OR, NOT, or composite filter trees.
- Final filtering is an ordered list of checks.
- A frame is good only if all checks return `ok=True`.

## Public API

Main imports are exposed from `thermal_frame_filter`:

```python
from thermal_frame_filter import (
    FastFrameFilter,
    FilterResult,
    Frame,
    FrameCheck,
    GCSPoint,
    ImageQualityCheck,
    ImageQualityConfig,
    Rotation,
    RotationRateCheck,
    RotationRateConfig,
    Telemetry,
    VideoFrame,
    angle_delta_deg,
)
```
