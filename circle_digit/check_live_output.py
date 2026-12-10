"""检查实际 main 循环：数字暂失时，移动圆的坐标仍逐帧输出。"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import circle_digit as app
from check_synthetic import scene


class RecordedCamera:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


def check_video_loop():
    base, _ = scene(5, 48)
    frames = [base.copy() for _ in range(3)]
    # 第一次移动仍有数字；之后擦去数字并继续移动。
    for shift in (30, 60, 90):
        frame = cv2.warpAffine(base, np.float32([[1, 0, shift], [0, 1, 0]]),
                               (480, 360), borderValue=(235, 235, 235))
        if shift >= 60:
            cv2.circle(frame, (243+shift, 177), 33, (235, 235, 235), -1)
        frames.append(frame)
    frames.append(np.full_like(base, 235))  # 完全丢圆后应停止输出。
    capture = RecordedCamera(frames)
    output = io.StringIO()
    argv = ['circle_digit.py', '--mode', 'video', '--source', 'recorded', '--no-gui', '--raw']
    with patch.object(sys, 'argv', argv), patch.object(app.cv2, 'VideoCapture', return_value=capture), contextlib.redirect_stdout(output):
        app.main()
    records = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(records) == 6, records
    for record, x in zip(records, (243, 243, 243, 273, 303, 333)):
        assert np.linalg.norm(np.subtract(record['center'], (x, 177))) < 5, record
    assert records[2]['number'] == 5 and records[3]['number'] == 5, records
    assert 'number' not in records[4] and 'number' not in records[5], records
    assert 'null' not in output.getvalue()
    assert capture.released
    print('PASS: 每帧最新坐标、数字丢失仍更新、无圆静默、资源释放')


def check_photo(path):
    image = app.read_image(path)
    if image is None:
        raise ValueError('无法读取实拍照片')
    d = app.CircleDigitRecognizer()
    initial = d.detect(image)
    assert initial is not None and initial['number'] == 2, initial
    # 整图平移，验证输出使用新检测位置，不缓存初次圆心。
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 40], [0, 1, -20]]),
                            (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    moved = d.detect(shifted)
    assert moved is not None and moved['number'] == 2, moved
    assert np.linalg.norm(np.subtract(moved['center'], np.array(initial['center'])+(40, -20))) < 15, moved
    # 逐个裁出 1、2、3：检查真实字体与倾斜几何，坐标为各裁剪图的局部坐标。
    for number, (x0, y0, x1, y1) in ((1, (150, 1400, 1100, 2300)),
                                    (2, (1450, 1400, 2450, 2300)),
                                    (3, (2800, 1400, 3900, 2400))):
        result = d.detect(image[y0:y1, x0:x1])
        assert result is not None and result['number'] == number, result
    print('PASS: 实拍整图最大靶标 2、平移坐标更新、裁剪后的印刷数字 1/2/3')
    print('原始照片输入结果:', initial, '平移后:', moved)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--photo', help='本次提供的 4096x3072 实拍照片路径')
    args = parser.parse_args()
    check_video_loop()
    if args.photo:
        check_photo(args.photo)
