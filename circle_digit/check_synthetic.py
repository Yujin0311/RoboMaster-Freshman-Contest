"""可复现的合成集回归检查；不代表真实场景准确率。"""
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from circle_digit import CircleDigitRecognizer


def scene(number, radius, inverse=False, shadow=False):
    image = np.full((360, 480, 3), 235, np.uint8)
    center = (243, 177)
    cv2.circle(image, center, radius, (20, 20, 20), max(2, radius//25), cv2.LINE_AA)
    scale = radius / 40
    thickness = max(1, round(radius / 22))
    (w, h), baseline = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX,
                                     scale, thickness)
    cv2.putText(image, str(number), (center[0]-w//2, center[1]+h//2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thickness, cv2.LINE_AA)
    # 圆外背景干扰。
    cv2.rectangle(image, (12, 20), (85, 80), (100, 100, 100), 3)
    if inverse:
        image = 255-image
    if shadow:
        gradient = np.linspace(0.5, 1, image.shape[1])[None, :, None]
        image = np.uint8(image * gradient)
    return image, center


def main():
    detector = CircleDigitRecognizer()
    start = time.perf_counter()
    failed = []
    errors = []
    cases = [(r, inv, shadow) for r in (24, 48, 100)
             for inv, shadow in ((False, False), (True, False), (False, True))]
    for radius, inverse, shadow in cases:
        for digit in range(10):
            image, center = scene(digit, radius, inverse, shadow)
            result = detector.detect(image)
            error = (np.linalg.norm(np.subtract(result['center'], center))
                     if result is not None else float('inf'))
            if result is None or result['number'] != digit or error > 5:
                failed.append((digit, radius, inverse, shadow, result))
            else:
                errors.append(float(error))
    assert detector.detect(np.full((360, 480, 3), 235, np.uint8)) is None
    no_digit = np.full((360, 480, 3), 235, np.uint8)
    cv2.circle(no_digit, (243, 177), 70, (20, 20, 20), 3)
    assert detector.detect(no_digit) is None
    # 大圆优先：较小圆的数字不能抢占目标；大圆无数字也不能回退。
    multiple = np.full((360, 640, 3), 235, np.uint8)
    for digit, center, radius in ((7, (180, 180), 90), (5, (490, 180), 42)):
        cv2.circle(multiple, center, radius, (20, 20, 20), 3, cv2.LINE_AA)
        scale, thickness = radius / 40, max(1, round(radius / 22))
        (w, h), _ = cv2.getTextSize(str(digit), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.putText(multiple, str(digit), (center[0]-w//2, center[1]+h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), thickness, cv2.LINE_AA)
    result = detector.detect(multiple)
    assert result is not None and result['number'] == 7, result
    assert np.linalg.norm(np.subtract(result['center'], (180, 180))) < 5
    cv2.circle(multiple, (180, 180), 75, (235, 235, 235), -1)
    assert detector.detect(multiple) is None, '最大圆无数字时不能识别较小圆'
    assert detector.target_circle is not None
    assert detector.target_circle['radius'] > 80
    assert detector.detect(np.full_like(multiple, 235)) is None
    assert detector.target_circle is None, '空白帧不能沿用上帧目标圆'
    for i in range(detector.cfg.min_votes):
        item = dict(number=5, center=(243+i, 177), radius=48, confidence=0.9)
        stable = detector.stabilize(item)
        assert (stable is not None) == (i == detector.cfg.min_votes - 1)
    # 已确认后，即使位移超过原关联距离，也应立即返回当前帧坐标。
    for center in ((310, 177), (380, 190), (390, 200)):
        moved = dict(number=5, center=center, radius=48, confidence=0.9)
        stable = detector.stabilize(moved)
        assert stable is moved and stable['center'] == center
    # 数字改变要重新确认，不能沿用旧数字；确认后继续输出新坐标。
    for i in range(detector.cfg.min_votes):
        changed = dict(number=7, center=(390+i, 200), radius=48, confidence=0.9)
        stable = detector.stabilize(changed)
        assert (stable is not None) == (i == detector.cfg.min_votes - 1)
    moved = dict(number=7, center=(470, 200), radius=48, confidence=0.9)
    assert detector.stabilize(moved) is moved
    assert detector.stabilize(None) is None
    assert detector.stabilize(item) is None
    # 触发 max_side 预缩放，确认返回的是原图坐标。
    large, center = scene(7, 48)
    large = cv2.resize(large, None, fx=4, fy=4)
    result = detector.detect(large)
    assert result is not None and result['number'] == 7, result
    assert np.linalg.norm(np.subtract(result['center'], np.array(center)*4)) < 10
    image, _ = scene(5, 48)
    cv2.imencode('.png', image)[1].tofile(str(Path(__file__).with_name('example.png')))
    print(f'{len(errors)}/90 passed; max center error={max(errors, default=0):.2f}px; '
          f'elapsed={time.perf_counter()-start:.1f}s')
    for case in failed:
        print('FAIL', case)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
