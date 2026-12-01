"""离线验证标定几何、内参缩放及五个入口的配置，不打开摄像头。"""

import json
from pathlib import Path

import cv2
import numpy as np

from calibrate_camera import read_image
from camera_calibration import CALIBRATION_PATH, FrameUndistorter
from optical_config import get_parameters


def main():
    corrector = FrameUndistorter()
    k = corrector.matrix
    # 畸变投影再还原，应回到理想针孔投影坐标。
    xyz = np.array([[-0.30, -0.18, 1], [0.30, 0.18, 1], [0, 0, 1]], np.float64)
    distorted, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), k, corrector.distortion)
    restored = cv2.undistortPoints(distorted.reshape(-1, 1, 2), k, corrector.distortion, P=k)
    expected = xyz[:, :2] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    np.testing.assert_allclose(restored.reshape(-1, 2), expected, atol=0.02)
    half = corrector.matrix_for_size((640, 360))
    np.testing.assert_allclose(half[:2], k[:2] / 2)
    try:
        corrector.matrix_for_size((640, 480))
    except ValueError:
        pass
    else:
        raise AssertionError('不同宽高比应拒绝套用内参')
    parameters = get_parameters()
    np.testing.assert_allclose([parameters.fx, parameters.fy, parameters.cx, parameters.cy],
                               [k[0, 0], k[1, 1], k[0, 2], k[1, 2]])
    np.testing.assert_allclose(parameters.dist_coeffs, corrector.distortion)
    report = json.loads((CALIBRATION_PATH.parent / 'report.json').read_text(encoding='utf-8'))
    errors = np.array(list(report['per_image_rms_px'].values()))
    # 每张照片的角点数量相同，因此总体 RMS 等于逐张 RMS 的平方均值开根号。
    np.testing.assert_allclose(np.sqrt(np.mean(errors ** 2)), report['rms_px'], atol=1e-5)
    root = Path(report['source_images_dir'])
    paths = sorted(root.glob(report['source_pattern']))
    assert len(paths) == report['total_images'] and paths, '标定原图缺失，不能跳过图像检查'
    for path in paths:
        frame = read_image(path)
        actual = corrector.apply(frame)
        reference = cv2.undistort(frame, k, corrector.distortion, None, k)
        assert actual.shape == frame.shape
        assert np.abs(actual.astype(float) - reference.astype(float)).mean() < 0.1
        assert read_image(CALIBRATION_PATH.parent / 'undistorted' / path.name) is not None
    print(f'PASS: {len(errors)} calibration views, {len(paths)} images checked, geometry, RMS, scaled K, shared config, OpenCV reference')


if __name__ == '__main__':
    main()
