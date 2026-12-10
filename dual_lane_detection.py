"""USB 摄像头双黑线检测：python dual_lane_detection.py。

依赖：opencv-python、numpy；复用本项目相机配置和标定文件。
绿色为左线，橙色为右线；TRACKED=本帧检测，PREDICTED=短暂沿用历史，
LOST=丢失。q / Esc 退出，r 清除历史，w 显示滑动窗口。
参数集中在 LaneConfig；所有像素参数均针对缩放后的处理画面。
"""

import argparse
import os
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from camera_calibration import FrameUndistorter
from optical_config import get_parameters


@dataclass
class LaneConfig:
    process_width: int = 640       # 降采样处理，降低 1080p 视频的计算量
    roi_top: float = 0.45         # 只处理画面下部；比例范围 0~1
    # ROI 多边形坐标为整幅处理图像的比例，可按实际路面改成梯形。
    roi_left_top: float = 0.0
    roi_right_top: float = 1.0
    roi_left_bottom: float = 0.0
    roi_right_bottom: float = 1.0
    threshold: int = 85           # 固定阈值：灰度 <= 此值视为黑色
    threshold_mode: str = "fixed" # fixed / otsu / adaptive
    adaptive_block: int = 51      # 自适应邻域，奇数；大于黑线宽度
    adaptive_c: int = 12          # 越大越严格，阴影干扰通常越少
    blur_size: int = 5
    morph_size: int = 3           # 开闭运算；细线易被抹掉时改为 1
    windows: int = 12
    margin: int = 45              # 每条线滑窗的左右半宽，单位 px
    min_window_pixels: int = 12
    max_line_width: int = 32      # 单行黑线宽度上限，排除大片黑色物体/全黑画面
    min_fit_windows: int = 5      # 至少多少个窗口检出才接受拟合
    min_y_coverage: float = 0.45  # 有效观测须覆盖 ROI 高度的比例
    max_fit_error: float = 12.0   # 窗口中心拟合残差上限，单位 px
    histogram_bottom: float = 0.35 # 用 ROI 底部多少比例寻找起点
    min_peak_rows: int = 6        # 直方图峰值下限，避免无黑线时硬找峰
    min_lane_width: float = 0.18  # 底部左右线最小间距 / 图宽
    max_lane_width: float = 0.90
    expected_lane_width: float = 0.50 # 初始化有多组候选时的间距先验
    min_top_width: float = 0.025  # 透视下远处允许更小间距
    smoothing: float = 0.65       # 当前帧权重；越小越平滑、延迟越大
    max_jump: float = 0.15        # 单帧横向位移上限 / 图宽
    hold_frames: int = 3          # 最多沿用历史多少帧；历史不算新检测


@dataclass
class Lane:
    fit: object = None            # x = a*t²+b*t+c，t 是 ROI 归一化纵坐标
    misses: int = 0
    observed: bool = False


class DualLaneDetector:
    def __init__(self, config=None):
        self.cfg = config or LaneConfig()
        self.reset()

    def reset(self):
        self.lanes = [Lane(), Lane()]
        self.shape = None

    def preprocess(self, frame):
        c = self.cfg
        h, w = frame.shape[:2]
        width = min(c.process_width, w)
        image = cv2.resize(frame, (width, round(h * width / w)))
        h, w = image.shape[:2]
        y0 = round(c.roi_top * (h - 1))
        polygon = np.array([
            [round(c.roi_left_top * (w - 1)), y0],
            [round(c.roi_right_top * (w - 1)), y0],
            [round(c.roi_right_bottom * (w - 1)), h - 1],
            [round(c.roi_left_bottom * (w - 1)), h - 1],
        ], dtype=np.int32)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (c.blur_size, c.blur_size), 0)
        # 仅对路面 ROI 求 Otsu 阈值，避免天空等区域影响阈值。
        roi = np.zeros_like(gray)
        cv2.fillPoly(roi, [polygon], 255)
        if c.threshold_mode == "otsu":
            threshold, _ = cv2.threshold(gray[roi > 0].reshape(-1, 1), 0, 255,
                                         cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
        elif c.threshold_mode == "adaptive":
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV,
                                           c.adaptive_block, c.adaptive_c)
        else:
            _, binary = cv2.threshold(gray, c.threshold, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((c.morph_size, c.morph_size), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        return image, cv2.bitwise_and(binary, roi), polygon, y0

    def find_seeds(self, mask, y0):
        """全图找峰再成对评分，允许两条线同时偏离图像中心。"""
        c = self.cfg
        h, w = mask.shape
        start = h - max(1, round((h - y0) * c.histogram_bottom))
        histogram = np.count_nonzero(mask[start:], axis=0).astype(np.float32)
        histogram = np.convolve(histogram, np.ones(9) / 9, mode="same")
        working = histogram.copy()
        peaks = []
        # 非极大值抑制，避免把同一根粗黑线的相邻像素当作两条车道线。
        for _ in range(12):
            x = int(np.argmax(working))
            if working[x] < c.min_peak_rows:
                break
            peaks.append(x)
            radius = max(12, round(c.min_lane_width * w * 0.6))
            working[max(0, x - radius):min(w, x + radius + 1)] = 0
        peaks.sort()
        best, score = None, -np.inf
        for i, left in enumerate(peaks):
            for right in peaks[i + 1:]:
                gap = (right - left) / w
                if not c.min_lane_width <= gap <= c.max_lane_width:
                    continue
                value = (histogram[left] + histogram[right]) / max(histogram.max(), 1)
                value -= abs(gap - c.expected_lane_width)
                value -= 0.3 * abs((left + right) / (2 * w) - 0.5)
                for index, x in enumerate((left, right)):
                    if self.lanes[index].fit is not None:
                        value -= 3 * abs(x - np.polyval(self.lanes[index].fit, 1)) / w
                if value > score:
                    best, score = (left, right), value
        if best is not None:
            return list(best)
        # 没有成对峰时，只允许已有轨迹独立重捕获，不凭空猜一条缺失线。
        seeds = [None, None]
        used = set()
        for index, lane in enumerate(self.lanes):
            if lane.fit is None:
                continue
            expected = np.polyval(lane.fit, 1)
            available = [x for x in peaks if x not in used and abs(x - expected) < c.margin]
            if available:
                seeds[index] = min(available, key=lambda x: abs(x - expected))
                used.add(seeds[index])
        return seeds

    def fit_lines(self, mask, y0, seeds):
        c = self.cfg
        h, w = mask.shape
        ys, xs = mask.nonzero()
        centers = list(seeds)
        samples = [[], []]
        boxes = []
        edges = np.linspace(h, y0, c.windows + 1).astype(int)
        for bottom, top in zip(edges[:-1], edges[1:]):
            in_row = (ys >= top) & (ys < bottom)
            distances = np.full((2, xs.size), np.inf)
            for index, center in enumerate(centers):
                if center is not None:
                    distances[index] = np.abs(xs - center)
                    boxes.append((index, max(0, round(center - c.margin)), top,
                                  min(w - 1, round(center + c.margin)), bottom - 1))
            owner = distances.argmin(axis=0)
            for index in range(2):
                # 重叠窗口按距离唯一分配像素，不能让两根拟合线重复使用一条黑线。
                selected = in_row & (owner == index) & (distances[index] < c.margin)
                if np.count_nonzero(selected) < c.min_window_pixels:
                    continue
                _, row_counts = np.unique(ys[selected], return_counts=True)
                if np.median(row_counts) > c.max_line_width:
                    continue
                center = float(np.median(xs[selected]))
                centers[index] = center
                samples[index].append((float(np.median(ys[selected])), center))
        fits = []
        for points in samples:
            if len(points) < c.min_fit_windows:
                fits.append(None)
                continue
            points = np.array(points)
            t = (points[:, 0] - y0) / max(h - 1 - y0, 1)
            if np.ptp(t) < c.min_y_coverage:
                fits.append(None)
                continue
            # 以窗口中位数拟合并剔除离群窗口，降低噪点和横向标记的干扰。
            fit = np.polyfit(t, points[:, 1], 2)
            residual = np.abs(np.polyval(fit, t) - points[:, 1])
            keep = residual <= c.max_fit_error
            if np.count_nonzero(keep) < c.min_fit_windows or np.ptp(t[keep]) < c.min_y_coverage:
                fits.append(None)
                continue
            fit = np.polyfit(t[keep], points[keep, 1], 2)
            fits.append(fit)
        return fits, boxes

    def valid_pair(self, left, right, width):
        if left is None or right is None:
            return True
        t = np.linspace(0, 1, 20)
        lx, rx = np.polyval(left, t), np.polyval(right, t)
        gap = (rx - lx) / width
        c = self.cfg
        return bool(np.all(gap >= c.min_top_width) and np.all(gap <= c.max_lane_width)
                    and c.min_lane_width <= gap[-1]
                    and np.all(lx >= -0.1 * width) and np.all(rx <= 1.1 * width))

    def process(self, frame, show_windows=False):
        image, mask, polygon, y0 = self.preprocess(frame)
        h, w = mask.shape
        if self.shape != mask.shape:
            self.reset()
            self.shape = mask.shape
        fits, boxes = self.fit_lines(mask, y0, self.find_seeds(mask, y0))
        t = np.linspace(0, 1, 20)
        for index, fit in enumerate(fits):
            old = self.lanes[index].fit
            if fit is not None and old is not None:
                if np.max(np.abs(np.polyval(fit - old, t))) > self.cfg.max_jump * w:
                    fits[index] = None
                else:
                    fits[index] = self.cfg.smoothing * fit + (1 - self.cfg.smoothing) * old
        proposed = [fit if fit is not None else lane.fit
                    for fit, lane in zip(fits, self.lanes)]
        if not self.valid_pair(*proposed, w):
            fits = [None, None]
        for lane, fit in zip(self.lanes, fits):
            lane.observed = fit is not None
            if lane.observed:
                lane.fit, lane.misses = fit, 0
            else:
                lane.misses += 1
                if lane.misses > self.cfg.hold_frames:
                    lane.fit = None
        colors = [(0, 220, 0), (0, 165, 255)]
        cv2.polylines(image, [polygon], True, (255, 180, 0), 1)
        if show_windows:
            for index, x1, y1, x2, y2 in boxes:
                cv2.rectangle(image, (x1, y1), (x2, y2), colors[index], 1)
        for index, lane in enumerate(self.lanes):
            status = "TRACKED" if lane.observed else "PREDICTED" if lane.fit is not None else "LOST"
            name = ("LEFT", "RIGHT")[index]
            cv2.putText(image, f"{name}: {status}", (12, 25 + index * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[index], 2)
            if lane.fit is None:
                continue
            yy = np.arange(y0, h)
            xx = np.polyval(lane.fit, (yy - y0) / max(h - 1 - y0, 1))
            points = np.column_stack((np.clip(xx, 0, w - 1), yy)).astype(np.int32)
            # 历史预测用虚线绘制，避免误认为当前帧确实检测到黑线。
            if lane.observed:
                cv2.polylines(image, [points], False, colors[index], 3)
            else:
                for start in range(0, len(points), 20):
                    cv2.polylines(image, [points[start:start + 10]], False, colors[index], 2)
        return image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=85, choices=range(256), metavar="0..255")
    parser.add_argument("--mode", choices=("fixed", "otsu", "adaptive"), default="fixed")
    parser.add_argument("--roi-top", type=float, default=0.45)
    parser.add_argument("--raw", action="store_true", help="跳过去畸变，便于诊断")
    args = parser.parse_args()
    if not 0 <= args.roi_top <= 0.85:
        parser.error("--roi-top 必须在 0~0.85 之间")
    config = LaneConfig(threshold=args.threshold, threshold_mode=args.mode, roi_top=args.roi_top)
    detector = DualLaneDetector(config)
    parameters = get_parameters()
    undistorter = None if args.raw else FrameUndistorter()
    # 与 QRcode.py 等脚本一致：Windows 优先 DirectShow，失败后回退默认后端。
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(parameters.camera_index, backend)
    if not camera.isOpened() and backend != cv2.CAP_ANY:
        camera.release()
        camera = cv2.VideoCapture(parameters.camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"无法打开摄像头 {parameters.camera_index}，请检查占用、连接和权限。")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, parameters.frame_width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, parameters.frame_height)
        # 项目未指定采集帧率，沿用设备协商值，不额外设置 FPS。
        print(f"摄像头 {parameters.camera_index}，请求 {parameters.frame_width}x{parameters.frame_height}，"
              f"实际 {camera.get(cv2.CAP_PROP_FRAME_WIDTH):g}x{camera.get(cv2.CAP_PROP_FRAME_HEIGHT):g}，"
              f"FPS={camera.get(cv2.CAP_PROP_FPS):g}")
        print("绿色 LEFT / 橙色 RIGHT；q/Esc 退出，r 重置，w 切换滑动窗口。")
        cv2.namedWindow("Dual Black Lanes", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Lane Mask", cv2.WINDOW_NORMAL)
        show_windows = False
        while True:
            start = perf_counter()
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("读取摄像头失败，请检查 USB 连接。")
            if undistorter is not None:
                frame = undistorter.apply(frame)
            image, mask = detector.process(frame, show_windows)
            cv2.putText(image, f"FPS: {1 / max(perf_counter() - start, 1e-6):.1f}",
                        (12, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
            cv2.imshow("Dual Black Lanes", image)
            cv2.imshow("Lane Mask", mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                detector.reset()
            if key in (ord("w"), ord("W")):
                show_windows = not show_windows
            if cv2.getWindowProperty("Dual Black Lanes", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
