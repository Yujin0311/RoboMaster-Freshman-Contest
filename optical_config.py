"""光学参数配置模块，唯一公开接口为 get_parameters。"""

from dataclasses import dataclass, fields, replace
from math import isfinite
from numbers import Real
from typing import Mapping, Optional

from camera_calibration import CALIBRATION_PATH, load_calibration

_MATRIX, _DISTORTION, _IMAGE_SIZE = load_calibration()

__all__ = ["get_parameters"]

_MM_PER_CM = 10.0


@dataclass(frozen=True)
class _OpticalParameters:
    # Windows DirectShow 编号 1：USB 摄像头 Integrated Webcam。
    camera_index: int = 1
    frame_width: int = _IMAGE_SIZE[0]
    frame_height: int = _IMAGE_SIZE[1]
    # 2026-12-01 15:46 批次：18 张有效照片，RMS 0.137417 px；11×8 内角点，格子边长 0.02 m。
    # 与去畸变模块共同读取完整精度参数，输出保持原 K。
    fx: float = float(_MATRIX[0, 0])
    fy: float = float(_MATRIX[1, 1])
    cx: float = float(_MATRIX[0, 2])
    cy: float = float(_MATRIX[1, 2])
    target_side_mm: float = 100.0
    # 测距延续原程序使用 fy 的约定，单位 px。
    focal_length_px: float = float(_MATRIX[1, 1])
    long_distance_start_cm: float = 58.0
    long_distance_offset_cm: float = 2.0
    long_distance_offset_slope: float = 0.11
    long_distance_scale: float = (58.0 / 60.0 + 62.0 / 64.0) / 2.0
    very_long_distance_start_cm: float = 70.0
    very_long_distance_scale: float = 0.965
    # 根据七组实测数据拟合，在原有距离修正后统一补偿。
    distance_scale: float = 1.051
    min_distance_cm: float = 2.0
    max_distance_cm: float = 200.0

    @property
    def target_side_cm(self):
        return self.target_side_mm / _MM_PER_CM

    @property
    def dist_coeffs(self):
        """原相机畸变 [k1, k2, p1, p2, k3]；已去畸变画面的畸变应填零。"""
        return tuple(float(v) for v in _DISTORTION)

    @property
    def calibration_file(self):
        return CALIBRATION_PATH


def _validate(parameters):
    for name in ("camera_index", "frame_width", "frame_height"):
        value = getattr(parameters, name)
        minimum = 0 if name == "camera_index" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")

    for field in fields(parameters):
        if field.name in ("camera_index", "frame_width", "frame_height"):
            continue
        value = getattr(parameters, field.name)
        if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
            raise ValueError(f"{field.name} 必须是有限实数")
        if field.name in ("long_distance_offset_cm", "long_distance_offset_slope"):
            if value < 0:
                raise ValueError(f"{field.name} 不能为负数")
        elif value <= 0:
            raise ValueError(f"{field.name} 必须大于 0")

    if parameters.min_distance_cm >= parameters.max_distance_cm:
        raise ValueError("min_distance_cm 必须小于 max_distance_cm")
    if parameters.long_distance_start_cm > parameters.very_long_distance_start_cm:
        raise ValueError("远距离修正起点不能大于超远距离修正起点")


def get_parameters(
    overrides: Optional[Mapping[str, object]] = None,
    *,
    base: Optional[_OpticalParameters] = None,
) -> _OpticalParameters:
    if base is not None and not isinstance(base, _OpticalParameters):
        raise TypeError("base 必须是 get_parameters 返回的配置对象")
    if overrides is not None and not isinstance(overrides, Mapping):
        raise TypeError("overrides 必须是字段名到参数值的映射")

    changes = dict(overrides) if overrides is not None else {}
    allowed = {field.name for field in fields(_OpticalParameters)}
    unknown = set(changes) - allowed
    if unknown:
        raise ValueError(f"未知配置字段：{', '.join(sorted(map(str, unknown)))}")

    parameters = replace(base if base is not None else _OpticalParameters(), **changes)
    _validate(parameters)
    return parameters
