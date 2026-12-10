"""使用 LAB 颜色分割的测距诊断程序。

运行：python lab_diagnostic_main.py
按 m 查看红黄掩膜，按 s 保存读数，按 q 退出。
依赖同目录的 main.py、diagnostic_main.py 和 optical_config.py。
允许红黄矩形和画面边缘的裁切目标；红黄分别使用 LAB 专用实测修正。
LAB 阈值为初始参考值，现场通过滑条调整；不会写回 HSV 版。
"""

from collections import deque
import os
from datetime import datetime
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

import main as vision
from diagnostic_main import (
    STABILITY_WINDOW,
    measure as measure_base,
    save_readings,
)
from optical_config import get_parameters
from camera_calibration import FrameUndistorter


VIDEO_WINDOW = "LAB Distance Diagnostics"
MASK_WINDOW = "LAB Masks: Red | Yellow"
LAB_WINDOW = "LAB Controls"
# 1080p 画面上的字号和粗细；视频缩放到 1280×720 后仍便于阅读。
TEXT_SCALE = 1.4
TEXT_THICKNESS = 2
# 仅降低画面和数字刷新频率，持续采集并计算，避免等待导致摄像头缓冲积压。
DISPLAY_FPS = 5.0
LAB_MIN_ASPECT_RATIO = 0.15  # 允许只露出一部分的窄矩形，仍排除细线。
LAB_MIN_RECT_FILL = 0.80


def detect_with_sides(mask):
    """LAB 独立筛选矩形；裁切后的凸多边形也可被检测。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < vision.MIN_CONTOUR_AREA:
            break
        rect = cv2.minAreaRect(contour)
        short_side, long_side = sorted(rect[1])
        if short_side <= 0 or short_side / long_side < LAB_MIN_ASPECT_RATIO:
            continue
        if area / (short_side * long_side) < LAB_MIN_RECT_FILL:
            continue
        polygon = cv2.approxPolyDP(
            contour, vision.POLYGON_EPSILON_RATIO * cv2.arcLength(contour, True), True
        )
        box = np.rint(cv2.boxPoints(rect)).astype(np.int32)
        clipped = touches_frame_border(box, mask.shape)
        if not cv2.isContourConvex(polygon) or not (4 <= len(polygon) <= (6 if clipped else 4)):
            continue
        # 完整正方形沿用两边平均；俯视呈矩形时用长边，避免短边缩短放大距离。
        width_px = ((short_side + long_side) / 2.0
                    if short_side / long_side >= vision.MIN_ASPECT_RATIO else long_side)
        return vision.Detection(area, width_px, box), short_side, long_side
    return None


def touches_frame_border(box, shape):
    """外接框碰到画面边界时，保守地认为完整尺寸未知。"""
    height, width = shape[:2]
    margin = vision.FRAME_BORDER_MARGIN
    return bool(np.any(box[:, 0] <= margin) or np.any(box[:, 1] <= margin)
                or np.any(box[:, 0] >= width - 1 - margin)
                or np.any(box[:, 1] >= height - 1 - margin))

# LAB 红色专用表：（本次修改前的最终显示，实际距离），单位 cm。
# 边界锚点保留原显示 80 cm 及以内、98.5 cm 及以外的结果。
# 按端点间比例插值，避免使用统一系数破坏两端原本准确的距离。
LAB_RED_DISTANCE_CALIBRATION = (
    (80.0, 80.0),
    (83.0, 80.0),
    (88.0, 84.0),
    (94.0, 90.0),
    (97.0, 95.0),
    (98.5, 98.5),
)

# LAB 黄色专用表：（本次修改前的最终显示，实际距离），单位 cm。
# 70 cm 及以内保持原值，按最新样本校正至实际 98 cm。
# 超过最后一个输入点只保持末端 -5 cm 偏移，不外推插值斜率；该段未验证。
LAB_YELLOW_DISTANCE_CALIBRATION = (
    (70.0, 70.0),
    (73.0, 71.0),
    (76.0, 73.0),
    (77.0, 75.0),
    (83.0, 80.0),
    (95.0, 90.0),
    (103.0, 98.0),
)

# OpenCV 对 uint8 图像的 LAB 三个通道都编码为 0～255。
# a、b 的中性值约为 128；a 越大越偏红，b 越大越偏黄。
# 每项为（滑条名称，初始下限，初始上限）。
# 红色和黄色分别参考已提供的方块样图。
# L 保留较宽范围，主要通过 a、b 区分颜色，但这不保证光照完全无影响。
LAB_CONTROLS = (
    ("R L", 40, 255),
    ("R a", 165, 255),
    ("R b", 140, 220),
    ("Y L", 40, 255),
    # 黄色样图内部 a 约 121～130、b 约 195～206，保留光照变化余量。
    # 收紧 a 并提高 b 下限，排除与方块相连的手指和偏黄背景。
    ("Y a", 100, 145),
    ("Y b", 175, 255),
)


def create_lab_controls():
    cv2.namedWindow(LAB_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(LAB_WINDOW, 480, 650)
    for name, low, high in LAB_CONTROLS:
        cv2.createTrackbar(f"{name} min", LAB_WINDOW, low, 255, vision.ignore_trackbar_change)
        cv2.createTrackbar(f"{name} max", LAB_WINDOW, high, 255, vision.ignore_trackbar_change)


def get_lab_bounds():
    """交换颠倒的上下限，每帧只读取一份阈值快照。"""
    bounds = {}
    for name, _, _ in LAB_CONTROLS:
        low = cv2.getTrackbarPos(f"{name} min", LAB_WINDOW)
        high = cv2.getTrackbarPos(f"{name} max", LAB_WINDOW)
        bounds[name] = (min(low, high), max(low, high))
    return bounds


def get_lab_masks(frame, kernel, bounds):
    """在 LAB 空间筛选红黄颜色，再使用与 HSV 版相同的形态学处理。"""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    masks = {}
    for color, prefix in (("Red", "R"), ("Yellow", "Y")):
        channels = [bounds[f"{prefix} {channel}"] for channel in ("L", "a", "b")]
        lower = tuple(channel[0] for channel in channels)
        upper = tuple(channel[1] for channel in channels)
        mask = cv2.inRange(lab, lower, upper)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        masks[color] = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return masks


def correct_lab_red_distance(distance_cm):
    """仅修正已测区间，不修改 Raw 距离，也不向区间外推算。"""
    if not 80.0 < distance_cm < 98.5:
        return distance_cm
    shown, actual = zip(*LAB_RED_DISTANCE_CALIBRATION)
    return float(np.interp(distance_cm, shown, actual))


def correct_lab_yellow_distance(distance_cm):
    """校正黄色距离，近距离不变，最远实测点为 98 cm。"""
    if distance_cm <= LAB_YELLOW_DISTANCE_CALIBRATION[0][0]:
        return distance_cm
    shown = [point[0] for point in LAB_YELLOW_DISTANCE_CALIBRATION]
    offsets = [actual - before for before, actual in LAB_YELLOW_DISTANCE_CALIBRATION]
    return distance_cm + float(np.interp(distance_cm, shown, offsets))


def measure(frame, color, result, parameters, final_history, raw_history, widths):
    """分别完成红黄 LAB 修正，再做平滑；Raw 始终保持原始测距结果。"""
    detection, short_side, long_side = result
    if touches_frame_border(detection.box, frame.shape):
        for history in (final_history, raw_history, widths):
            history.clear()
        cv2.polylines(frame, [detection.box], True, vision.BOX_COLORS[color], 2, cv2.LINE_AA)
        return {
            "color": color, "short_px": short_side, "long_px": long_side,
            "mean_px": detection.width_px, "width_std_px": 0.0,
            "stability_samples": 0, "raw_now_cm": None, "raw_avg_cm": None,
            "final_now_cm": None, "final_avg_cm": None,
        }
    if color not in ("Red", "Yellow"):
        return measure_base(
            frame, color, result, parameters, final_history, raw_history, widths
        )
    # 使用单帧历史获取原补偿结果，不混入上一帧的 LAB 修正值。
    # 临时画面接收原主程序的旧距离标签，实际画面只显示修正后的诊断数据。
    reading = measure_base(
        frame.copy(), color, result, parameters, deque(maxlen=1), raw_history, widths
    )
    before = reading["final_now_cm"]
    correction = correct_lab_red_distance if color == "Red" else correct_lab_yellow_distance
    corrected = correction(before) if before is not None else None
    if corrected is not None and parameters.min_distance_cm <= corrected <= parameters.max_distance_cm:
        final_history.append(corrected)
        reading["final_now_cm"] = corrected
        reading["final_avg_cm"] = sum(final_history) / len(final_history)
    else:
        final_history.clear()
        reading["final_now_cm"] = None
        reading["final_avg_cm"] = None
    cv2.polylines(frame, [result[0].box], True, vision.BOX_COLORS[color], 2, cv2.LINE_AA)
    return reading


def draw_text(frame, message, x, y, color=(255, 255, 255)):
    """诊断版独立使用大号粗体，不改变主程序的字体。"""
    height, width = frame.shape[:2]
    scale = TEXT_SCALE * min(width / 1920, height / 1080)
    (text_width, _), _ = cv2.getTextSize(message, vision.FONT, scale, TEXT_THICKNESS)
    if text_width > width - 32:
        scale *= (width - 32) / text_width
    (text_width, text_height), baseline = cv2.getTextSize(
        message, vision.FONT, scale, TEXT_THICKNESS
    )
    x = max(8, min(x, width - text_width - 12))
    y = max(text_height + 8, min(int(y), height - baseline - 8))
    cv2.rectangle(
        frame, (x - 6, y - text_height - 6),
        (x + text_width + 6, y + baseline + 4), (0, 0, 0), cv2.FILLED,
    )
    cv2.putText(frame, message, (x, y), vision.FONT, scale, color,
                TEXT_THICKNESS, cv2.LINE_AA)


def draw_measurement(frame, color, reading, y):
    """放大诊断数据，并增加行距。"""
    ink = vision.BOX_COLORS[color]
    if reading is None:
        draw_text(frame, f"{color}: Target Not Found", 16, y, ink)
        return
    if reading["raw_now_cm"] is None:
        draw_text(frame, f"{color}: Partial target detected | Distance unavailable", 16, y, ink)
        return
    final_now = reading["final_now_cm"]
    final_avg = reading["final_avg_cm"]
    final_text = (
        f"Final now/avg: {final_now:.2f}/{final_avg:.2f} cm"
        if final_now is not None else "Final: outside configured range"
    )
    lines = (
        f"{color} | Raw now/avg: {reading['raw_now_cm']:.2f}/{reading['raw_avg_cm']:.2f} cm",
        final_text,
        f"Sides: {reading['short_px']:.2f}, {reading['long_px']:.2f} px"
        f" | Used: {reading['mean_px']:.2f} px",
        f"Width std ({reading['stability_samples']} frames): {reading['width_std_px']:.3f} px",
    )
    for index, line in enumerate(lines):
        draw_text(frame, line, 16, y + index * 58 * frame.shape[0] / 1080, ink)


def main():
    parameters = get_parameters()
    calibration = FrameUndistorter()
    # 与 Windows 设备枚举保持一致，默认使用 Integrated Webcam。
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(parameters.camera_index, backend)
    log_path = Path(__file__).resolve().parent / (
        f"lab_diagnostic_readings_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    )
    expected_size = (parameters.frame_width, parameters.frame_height)
    frame_size = None
    previous_bounds = None
    show_masks = False
    save_status = ""
    last_display_time = None
    displayed_readings = {}
    displayed_size = None
    raw_histories = {color: deque(maxlen=vision.SMOOTHING_WINDOW) for color in vision.COLORS}
    final_histories = {color: deque(maxlen=vision.SMOOTHING_WINDOW) for color in vision.COLORS}
    widths = {color: deque(maxlen=STABILITY_WINDOW) for color in vision.COLORS}

    try:
        if not camera.isOpened():
            raise RuntimeError(f"无法打开摄像头 {parameters.camera_index}。")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, parameters.frame_width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, parameters.frame_height)
        cv2.namedWindow(VIDEO_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(VIDEO_WINDOW, 1280, 720)
        create_lab_controls()
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (vision.MORPH_KERNEL_SIZE, vision.MORPH_KERNEL_SIZE)
        )
        print("LAB 诊断模式：Raw 无经验补偿，Final 包含主程序补偿和红黄 LAB 专用修正。")
        print("黄色 LAB 修正最远实测点为 98 cm，超过该距离的精度未经验证。")
        print("按 m 查看掩膜，按 s 保存读数，按 q 退出。")
        print("红黄阈值分别参考已提供样图，请按 m 检查现场掩膜是否贴合真实边缘。")
        print("支持红黄矩形和边缘裁切目标；裁切目标只显示检测框，不输出距离。")
        print("完整矩形按俯视正方体假设使用长边测距；倾斜明显时需重新验证精度。")
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("无法读取摄像头画面。")
            height, width = frame.shape[:2]
            current_size = (width, height)
            bounds = get_lab_bounds()
            # 改阈值后清空历史，避免新旧掩膜的读数混在同一个平滑窗口里。
            if current_size != frame_size or bounds != previous_bounds:
                last_display_time = None
                for histories in (raw_histories, final_histories, widths):
                    for history in histories.values():
                        history.clear()
            if current_size != frame_size:
                print(f"实际采集尺寸：{width}×{height}，请求尺寸：{expected_size}")
                matrix = calibration.matrix_for_size(current_size)
                parameters = get_parameters({
                    'frame_width': width, 'frame_height': height,
                    'fx': float(matrix[0, 0]), 'fy': float(matrix[1, 1]),
                    'cx': float(matrix[0, 2]), 'cy': float(matrix[1, 2]),
                    'focal_length_px': float(matrix[1, 1]),
                }, base=parameters)
            frame_size = current_size
            previous_bounds = bounds

            frame = calibration.apply(frame)
            masks = get_lab_masks(frame, kernel, bounds)
            readings = {}
            for color, prefix in (("Red", "R"), ("Yellow", "Y")):
                result = detect_with_sides(masks[color])
                if result is None:
                    for histories in (raw_histories, final_histories, widths):
                        histories[color].clear()
                    readings[color] = None
                else:
                    readings[color] = measure(
                        frame, color, result, parameters, final_histories[color],
                        raw_histories[color], widths[color],
                    )
                    # CSV 同时保存颜色空间和本帧阈值，便于与 HSV 版对比。
                    readings[color]["color_space"] = "LAB"
                    for channel in ("L", "a", "b"):
                        low, high = bounds[f"{prefix} {channel}"]
                        readings[color][f"lab_{channel}_min"] = low
                        readings[color][f"lab_{channel}_max"] = high

            status = "ON" if calibration is not None else "OFF (raw image)"
            layout_scale = height / 1080
            draw_text(frame, f"LAB | Actual: {width}x{height} | Undistort: {status}", 16, 50 * layout_scale)
            if current_size != expected_size:
                draw_text(frame, "SIZE MISMATCH: DISTANCE UNRELIABLE", 16, 108 * layout_scale, (0, 0, 255))
            else:
                draw_text(frame, f"f={parameters.focal_length_px:.2f} px | Side={parameters.target_side_mm:g} mm", 16, 108 * layout_scale)
            draw_measurement(frame, "Red", readings["Red"], 180 * layout_scale)
            draw_measurement(frame, "Yellow", readings["Yellow"], 440 * layout_scale)
            draw_text(frame, "Q: quit | M: masks | S: save LAB readings", 16, height - 90 * layout_scale)
            if save_status:
                draw_text(frame, save_status, 16, height - 32 * layout_scale)
            now = monotonic()
            if last_display_time is None or now - last_display_time >= 1.0 / DISPLAY_FPS:
                if show_masks:
                    cv2.imshow(MASK_WINDOW, np.hstack([masks[color] for color in vision.COLORS]))
                cv2.imshow(VIDEO_WINDOW, frame)
                last_display_time = now
                # 保存按键对应屏幕上正在显示的数据，而非尚未刷新的后台读数。
                displayed_readings = readings
                displayed_size = current_size
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("m"), ord("M")):
                show_masks = not show_masks
                if show_masks:
                    cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(MASK_WINDOW, 1280, 360)
                else:
                    cv2.destroyWindow(MASK_WINDOW)
            if key in (ord("s"), ord("S")):
                if save_readings(log_path, displayed_readings, displayed_size, calibration is not None, parameters):
                    save_status = "LAB readings saved to CSV"
                    print(f"LAB 读数已保存：{log_path}")
                    for reading in displayed_readings.values():
                        if reading is not None:
                            print(reading)
                else:
                    save_status = "Nothing saved: Target Not Found"
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
