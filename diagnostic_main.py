"""单目测距诊断入口，不修改 main.py 和 optical_config.py。

运行：python diagnostic_main.py
按 q 退出，按 m 显示或隐藏红黄掩膜，按 s 将当前读数追加到 CSV。
Raw 是去畸变后、不加任何经验补偿的测距；Final 是现有主程序的结果。
固定摄像头与方块，在已知距离处等待读数稳定，再记录或截图。
"""

import csv
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import main as vision
from optical_config import get_parameters


VIDEO_WINDOW = "Distance Diagnostics"
MASK_WINDOW = "Masks: Red | Yellow"
STABILITY_WINDOW = 30


def detect_with_sides(mask):
    """复用主程序筛选结果，再从同一轮廓读取未取整的两条边长。"""
    detection = vision.largest_square(mask)
    if detection is None:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if abs(cv2.contourArea(contour) - detection.area) > 1e-6:
            continue
        rect = cv2.minAreaRect(contour)
        box = np.rint(cv2.boxPoints(rect)).astype(np.int32)
        if np.array_equal(box, detection.box):
            short_side, long_side = sorted(rect[1])
            return detection, short_side, long_side
    raise RuntimeError("未能匹配主程序检测轮廓，无法读取精确边长。")


def measure(frame, color, result, parameters, final_history, raw_history, widths):
    """最终结果直接由主程序计算，保证诊断版沿用相同的全部补偿。"""
    detection, short_side, long_side = result
    raw_cm = parameters.target_side_cm * parameters.focal_length_px / detection.width_px
    raw_history.append(raw_cm)
    widths.append(detection.width_px)

    # 主程序负责画检测框、显示最终距离、范围判断和五帧平滑。
    vision.label_detection(frame, color, detection, parameters, final_history)
    return {
        "color": color,
        "short_px": short_side,
        "long_px": long_side,
        "mean_px": detection.width_px,
        "width_std_px": float(np.std(widths)),
        "stability_samples": len(widths),
        "raw_now_cm": raw_cm,
        "raw_avg_cm": sum(raw_history) / len(raw_history),
        "final_now_cm": final_history[-1] if final_history else None,
        "final_avg_cm": sum(final_history) / len(final_history) if final_history else None,
    }


def draw_measurement(frame, color, reading, y):
    """使用英文叠字，避免 OpenCV 默认字体无法显示中文。"""
    ink = vision.BOX_COLORS[color]
    if reading is None:
        vision.draw_text(frame, f"{color}: Target Not Found", 10, y, ink)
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
        f" | Mean: {reading['mean_px']:.2f} px",
        f"Width std ({reading['stability_samples']} frames): {reading['width_std_px']:.3f} px",
    )
    for index, line in enumerate(lines):
        vision.draw_text(frame, line, 10, y + index * 25, ink)


def save_readings(path, readings, size, undistorted, parameters):
    """只在按 s 时写文件；实际距离留空，方便按尺子读数补记。"""
    rows = []
    for reading in readings.values():
        if reading is not None:
            rows.append({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "actual_distance_cm": "",
                "frame_width": size[0],
                "frame_height": size[1],
                "undistorted": undistorted,
                "target_side_mm": parameters.target_side_mm,
                "focal_length_px": parameters.focal_length_px,
                **reading,
            })
    if not rows:
        return False
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)
    return True


def main():
    parameters = get_parameters()
    calibration = vision.load_calibration()
    camera = cv2.VideoCapture(parameters.camera_index)
    log_path = Path(__file__).resolve().parent / (
        f"diagnostic_readings_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
    )
    expected_size = (parameters.frame_width, parameters.frame_height)
    frame_size = None
    show_masks = False
    save_status = ""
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
        vision.create_hsv_controls()
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (vision.MORPH_KERNEL_SIZE, vision.MORPH_KERNEL_SIZE)
        )
        print("诊断模式：Raw 为无经验补偿距离，Final 为现有程序结果。")
        print("按 m 查看掩膜，按 s 保存读数，按 q 退出。")
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("无法读取摄像头画面。")
            height, width = frame.shape[:2]
            current_size = (width, height)
            if current_size != frame_size:
                for histories in (raw_histories, final_histories, widths):
                    for history in histories.values():
                        history.clear()
                print(f"实际采集尺寸：{width}×{height}，请求尺寸：{expected_size}")
                if current_size != expected_size:
                    print("[警告] 实际尺寸与配置不一致，当前距离不能用于验证标定精度。")
                frame_size = current_size

            if calibration is not None:
                matrix, distortion = calibration
                frame = cv2.undistort(frame, matrix, distortion, None, matrix)
            masks = vision.get_masks(frame, kernel)
            readings = {}
            for color in vision.COLORS:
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

            status = "ON" if calibration is not None else "OFF (raw image)"
            vision.draw_text(frame, f"Actual: {width}x{height} | Undistort: {status}", 10, 24)
            if current_size != expected_size:
                vision.draw_text(frame, "SIZE MISMATCH: DISTANCE UNRELIABLE", 10, 49, (0, 0, 255))
            else:
                vision.draw_text(frame, f"f={parameters.focal_length_px:.2f} px | Side={parameters.target_side_mm:g} mm", 10, 49)
            draw_measurement(frame, "Red", readings["Red"], 90)
            draw_measurement(frame, "Yellow", readings["Yellow"], 205)
            vision.draw_text(frame, "Q: quit | M: masks | S: save readings", 10, height - 40)
            if save_status:
                vision.draw_text(frame, save_status, 10, height - 15)
            if show_masks:
                cv2.imshow(MASK_WINDOW, np.hstack([masks[color] for color in vision.COLORS]))
            cv2.imshow(VIDEO_WINDOW, frame)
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
                if save_readings(log_path, readings, current_size, calibration is not None, parameters):
                    save_status = "Readings saved to CSV"
                    print(f"读数已保存：{log_path}")
                    for reading in readings.values():
                        if reading is not None:
                            print(reading)
                else:
                    save_status = "Nothing saved: Target Not Found"
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
