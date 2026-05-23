import numpy as np

from thermal_frame_filter import (
    FastFrameFilter,
    FilterResult,
    Frame,
    ImageQualityCheck,
    ImageQualityConfig,
    Rotation,
    RotationRateCheck,
    RotationRateConfig,
    Telemetry,
    VideoFrame,
    angle_delta_deg,
)


def make_frame(image: np.ndarray, rotation: Rotation | None = None, timestamp: float = 0.0) -> Frame:
    return Frame(
        video_frame=VideoFrame(idx=1, timestamp=timestamp, image=image),
        telemetry=Telemetry(
            idx=1,
            timestamp=timestamp,
            status=0,
            rotation=rotation,
            altitude=0.0,
        ),
    )


def test_fast_frame_filter_stops_after_first_failure() -> None:
    calls: list[str] = []

    class RejectingCheck:
        name = "rejecting"

        def check(self, frame: Frame) -> FilterResult:
            calls.append(self.name)
            return FilterResult(ok=False, reason="failed", filter_name=self.name)

    class LaterCheck:
        name = "later"

        def check(self, frame: Frame) -> FilterResult:
            calls.append(self.name)
            return FilterResult(ok=True)

    result = FastFrameFilter([RejectingCheck(), LaterCheck()]).check(
        make_frame(np.zeros((8, 8), dtype=np.uint8))
    )

    assert result.ok is False
    assert result.reason == "failed"
    assert calls == ["rejecting"]


def test_image_quality_returns_first_failure_reason() -> None:
    check = ImageQualityCheck(ImageQualityConfig(min_contrast=10.0, min_blur_score=0.0))
    result = check.check(make_frame(np.full((32, 32), 100, dtype=np.uint8)))

    assert result.ok is False
    assert result.reason == "low_contrast"
    assert result.filter_name == "image_quality"


def test_image_quality_detects_high_saturation_after_contrast() -> None:
    image = np.zeros((40, 40), dtype=np.uint8)
    image[:, 20:] = 255
    check = ImageQualityCheck(
        ImageQualityConfig(
            min_contrast=1.0,
            max_saturation_ratio=0.08,
            min_blur_score=0.0,
        )
    )

    result = check.check(make_frame(image))

    assert result.ok is False
    assert result.reason == "high_saturation"
    assert result.metrics["saturation_ratio"] == 1.0


def test_rotation_rate_uses_yaw_wraparound_and_updates_state_on_failure() -> None:
    check = RotationRateCheck(RotationRateConfig(max_angular_rate_deg_s=10.0))

    first = check.check(make_frame(np.zeros((4, 4), dtype=np.uint8), Rotation(0, 0, 179), 1.0))
    second = check.check(make_frame(np.zeros((4, 4), dtype=np.uint8), Rotation(0, 0, -179), 2.0))
    third = check.check(make_frame(np.zeros((4, 4), dtype=np.uint8), Rotation(0, 0, -178), 3.0))

    assert first.ok is True
    assert second.ok is True
    assert second.metrics["delta_yaw"] == 2.0
    assert third.ok is True

    failed = check.check(make_frame(np.zeros((4, 4), dtype=np.uint8), Rotation(0, 0, 100), 4.0))
    after_failed = check.check(make_frame(np.zeros((4, 4), dtype=np.uint8), Rotation(0, 0, 101), 5.0))

    assert failed.ok is False
    assert failed.reason == "high_angular_rate"
    assert after_failed.ok is True


def test_angle_delta_deg_range() -> None:
    assert angle_delta_deg(-179.0, 179.0) == 2.0
    assert angle_delta_deg(179.0, -179.0) == -2.0
