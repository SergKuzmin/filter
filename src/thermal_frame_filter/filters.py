from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Protocol, Sequence

import cv2
import numpy as np


MetricValue = float | int | str | bool | None


class GCSPoint(NamedTuple):
    """Geographic point placeholder kept only for input type compatibility.

    The v1 filter intentionally does not read or use this value.
    """

    lat: float
    lon: float


class Rotation(NamedTuple):
    """Drone orientation in degrees."""

    pitch: float
    roll: float
    yaw: float


class Telemetry(NamedTuple):
    """Telemetry sample associated with a video frame.

    The v1 checks use only ``timestamp`` and ``rotation``. GPS point, status,
    altitude, speed, and throttle are intentionally ignored.
    """

    idx: int
    timestamp: float
    status: int
    rotation: Rotation | None
    altitude: float
    point: GCSPoint | None = None
    speed: float | None = None
    throttle: int | None = None


class VideoFrame(NamedTuple):
    """Thermal video frame payload and minimal frame metadata."""

    idx: int
    timestamp: float
    image: np.ndarray
    fov: float | None = None


class Frame(NamedTuple):
    """Input object passed to every frame check."""

    video_frame: VideoFrame
    telemetry: Telemetry


@dataclass
class FilterResult:
    """Boolean result returned by a check or by ``FastFrameFilter``.

    ``ok=False`` must contain exactly one refusal reason. ``ok=True`` should
    keep ``reason=None``. Metrics are diagnostic values and are not combined
    into any score.
    """

    ok: bool
    reason: str | None = None
    filter_name: str | None = None
    metrics: dict[str, MetricValue] = field(default_factory=dict)


class FrameCheck(Protocol):
    """Protocol for a stateful or stateless frame quality check."""

    name: str

    def check(self, frame: Frame) -> FilterResult:
        """Validate one frame and return a boolean filter result."""
        ...


class FastFrameFilter:
    """Sequential frame filter composed from simple checks.

    Checks are called in the order provided to the constructor. Processing stops
    immediately after the first failed check, so later checks are not called for
    a rejected frame.
    """

    def __init__(self, checks: Sequence[FrameCheck]):
        """Create a filter from an ordered sequence of frame checks."""
        self.checks = list(checks)

    def check(self, frame: Frame) -> FilterResult:
        """Return the first failed check result, or ``ok=True`` if all pass."""
        for check in self.checks:
            result = check.check(frame)
            if not result.ok:
                return result
        return FilterResult(ok=True)


@dataclass(frozen=True)
class ImageQualityConfig:
    """Thresholds and preprocessing settings for ``ImageQualityCheck``."""

    resize_width: int = 160
    percentile_low: float = 5.0
    percentile_high: float = 95.0
    min_contrast: float = 15.0
    max_saturation_ratio: float = 0.08
    min_blur_score: float = 8.0
    saturation_low_percentile: float = 1.0
    saturation_high_percentile: float = 99.0


class ImageQualityCheck:
    """Fast image-only quality check for thermal frames.

    The check converts 3-channel input to grayscale, downsizes the image, and
    evaluates contrast, saturation ratio, and Laplacian blur. Failure checks are
    ordered and return only the first reason: invalid image, low contrast, high
    saturation, then blur.
    """

    name = "image_quality"

    def __init__(self, config: ImageQualityConfig):
        """Create an image quality check with explicit thresholds."""
        self.config = config

    def check(self, frame: Frame) -> FilterResult:
        """Evaluate image quality for a single frame."""
        gray_small = self._prepare_gray_small(frame.video_frame.image)
        if gray_small is None:
            return self._reject("invalid_image", {})

        finite = gray_small[np.isfinite(gray_small)]
        if finite.size == 0:
            return self._reject("invalid_image", {})

        contrast = float(
            np.percentile(finite, self.config.percentile_high)
            - np.percentile(finite, self.config.percentile_low)
        )
        saturation_ratio = self._saturation_ratio(finite)
        blur_score = float(cv2.Laplacian(gray_small, cv2.CV_32F).var())
        metrics: dict[str, MetricValue] = {
            "contrast": contrast,
            "saturation_ratio": saturation_ratio,
            "blur_score": blur_score,
            "resized_shape": str(tuple(int(v) for v in gray_small.shape)),
        }

        if contrast < self.config.min_contrast:
            return self._reject("low_contrast", metrics)
        if saturation_ratio > self.config.max_saturation_ratio:
            return self._reject("high_saturation", metrics)
        if blur_score < self.config.min_blur_score:
            return self._reject("blur", metrics)
        return FilterResult(ok=True, filter_name=self.name, metrics=metrics)

    def _prepare_gray_small(self, image: object) -> np.ndarray | None:
        """Convert an input image to a small grayscale ``float32`` array."""
        if not isinstance(image, np.ndarray):
            return None
        if image.size == 0 or image.ndim not in (2, 3):
            return None
        if not np.issubdtype(image.dtype, np.number):
            return None

        if image.ndim == 2:
            gray = image
        elif image.shape[2] == 1:
            gray = image[:, :, 0]
        elif image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            return None

        if gray.shape[0] <= 0 or gray.shape[1] <= 0:
            return None

        gray_float = gray.astype(np.float32, copy=False)
        width = min(self.config.resize_width, gray_float.shape[1])
        if width <= 0:
            return None
        scale = width / gray_float.shape[1]
        height = max(1, int(round(gray_float.shape[0] * scale)))
        if width == gray_float.shape[1] and height == gray_float.shape[0]:
            return gray_float
        return cv2.resize(gray_float, (width, height), interpolation=cv2.INTER_AREA)

    def _saturation_ratio(self, finite_pixels: np.ndarray) -> float:
        """Return the fraction of pixels near the low or high value boundary."""
        min_value, max_value = self._value_range(finite_pixels)
        if max_value <= min_value:
            return 1.0

        span = max_value - min_value
        low_threshold = min_value + span * (self.config.saturation_low_percentile / 100.0)
        high_threshold = min_value + span * (self.config.saturation_high_percentile / 100.0)
        saturated = (finite_pixels <= low_threshold) | (finite_pixels >= high_threshold)
        return float(np.count_nonzero(saturated) / finite_pixels.size)

    @staticmethod
    def _value_range(finite_pixels: np.ndarray) -> tuple[float, float]:
        """Return the saturation value range for the given pixel array."""
        if np.issubdtype(finite_pixels.dtype, np.integer):
            info = np.iinfo(finite_pixels.dtype)
            return float(info.min), float(info.max)
        return float(np.min(finite_pixels)), float(np.max(finite_pixels))

    def _reject(
        self,
        reason: str,
        metrics: dict[str, MetricValue],
    ) -> FilterResult:
        """Build a failed result owned by this check."""
        return FilterResult(
            ok=False,
            reason=reason,
            filter_name=self.name,
            metrics=metrics,
        )


@dataclass(frozen=True)
class RotationRateConfig:
    """Thresholds for ``RotationRateCheck``."""

    max_angular_rate_deg_s: float = 60.0


class RotationRateCheck:
    """Stateful rotation-rate check based only on telemetry orientation.

    The check compares the current rotation with the previous rotation stored in
    the instance. It does not reject absolute pitch, roll, or yaw values. The
    first frame, missing rotation, and non-positive ``dt`` all pass.
    """

    name = "rotation_rate"

    def __init__(self, config: RotationRateConfig):
        """Create a rotation-rate check with its own previous-frame state."""
        self.config = config
        self.prev_rotation: Rotation | None = None
        self.prev_timestamp: float | None = None

    def check(self, frame: Frame) -> FilterResult:
        """Evaluate angular rate and update state when rotation is present."""
        rotation = frame.telemetry.rotation
        timestamp = frame.telemetry.timestamp
        if rotation is None:
            return FilterResult(ok=True, filter_name=self.name)

        prev_rotation = self.prev_rotation
        prev_timestamp = self.prev_timestamp
        self.prev_rotation = rotation
        self.prev_timestamp = timestamp

        if prev_rotation is None or prev_timestamp is None:
            return FilterResult(ok=True, filter_name=self.name)

        dt = float(timestamp - prev_timestamp)
        if dt <= 0:
            return FilterResult(ok=True, filter_name=self.name)

        delta_pitch = float(rotation.pitch - prev_rotation.pitch)
        delta_roll = float(rotation.roll - prev_rotation.roll)
        delta_yaw = angle_delta_deg(rotation.yaw, prev_rotation.yaw)
        angular_rate = float(
            np.sqrt(delta_pitch**2 + delta_roll**2 + delta_yaw**2) / dt
        )
        metrics: dict[str, MetricValue] = {
            "dt": dt,
            "delta_pitch": delta_pitch,
            "delta_roll": delta_roll,
            "delta_yaw": delta_yaw,
            "angular_rate_deg_s": angular_rate,
            "max_angular_rate_deg_s": self.config.max_angular_rate_deg_s,
        }

        if angular_rate > self.config.max_angular_rate_deg_s:
            return FilterResult(
                ok=False,
                reason="high_angular_rate",
                filter_name=self.name,
                metrics=metrics,
            )
        return FilterResult(ok=True, filter_name=self.name, metrics=metrics)


def angle_delta_deg(current: float, previous: float) -> float:
    """Return signed angular delta in degrees within the ``[-180, 180]`` range."""
    return float((current - previous + 180.0) % 360.0 - 180.0)
