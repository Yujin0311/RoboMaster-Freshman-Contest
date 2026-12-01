"""所有实拍程序共用的标定加载与去畸变；输出保持原内参和完整尺寸。"""

from pathlib import Path
import warnings

import cv2
import numpy as np


CALIBRATION_PATH = Path(__file__).resolve().parent / 'calibration_20261201_1546' / 'calibration.npz'


def load_calibration(path=CALIBRATION_PATH):
    """缺少参数时明确报错，避免误以为已经去畸变。"""
    with np.load(path, allow_pickle=False) as data:
        matrix = np.array(data['camera_matrix'], dtype=np.float64)
        distortion = np.array(data['dist_coeffs'], dtype=np.float64).reshape(-1)
        size = tuple(int(v) for v in data['image_size'])
    if (matrix.shape != (3, 3) or distortion.size != 5 or len(size) != 2
            or min(size) <= 0 or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
        raise ValueError(f'无效的标定参数：{path}')
    return matrix, distortion, size


class FrameUndistorter:
    """按实际输入尺寸缓存映射表；等比例分辨率可缩放 K，畸变系数不变。"""

    def __init__(self, path=CALIBRATION_PATH):
        self.matrix, self.distortion, self.image_size = load_calibration(path)
        self._maps = {}

    def matrix_for_size(self, size):
        width, height = size
        if width <= 0 or height <= 0:
            raise ValueError('图像宽高必须大于 0')
        sx, sy = width / self.image_size[0], height / self.image_size[1]
        # 相机切换宽高比通常伴随裁剪，单凭图像尺寸无法推算新的主点。
        if not np.isclose(sx, sy, rtol=0.005):
            raise ValueError(f'输入 {width}×{height} 与标定 {self.image_size} 宽高比不同；'
                             '请采集 1280×720，或为该模式重新标定')
        matrix = self.matrix.copy()
        matrix[0, :] *= sx
        matrix[1, :] *= sy
        return matrix

    def apply(self, frame):
        if frame is None or frame.size == 0:
            raise ValueError('不能对空图像去畸变')
        size = (frame.shape[1], frame.shape[0])
        if size not in self._maps:
            matrix = self.matrix_for_size(size)
            if size != self.image_size:
                warnings.warn('正在缩放内参：仅在该采集模式与标定图像视野相同时有效；'
                              '裁剪或数码变焦需要重新标定。', stacklevel=2)
            self._maps[size] = cv2.initUndistortRectifyMap(
                matrix, self.distortion, None, matrix, size, cv2.CV_32FC1)
        mx, my = self._maps[size]
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR)
