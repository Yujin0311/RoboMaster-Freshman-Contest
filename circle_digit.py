"""圆内单个数字识别：Python 3.10+，仅依赖 OpenCV 和 NumPy。"""
import argparse
import json
import os
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Config:
    # 圆检测参数均以金字塔当前层的像素为单位。
    scales: tuple = (0.5, 1.0, 1.5)
    max_side: int = 960
    min_radius: int = 14
    max_radius: int = 180
    hough_dp: float = 1.2
    hough_min_dist: int = 24
    hough_param1: float = 120
    hough_param2: float = 30
    use_contours: bool = True
    circularity: float = 0.72
    edge_support: float = 0.55
    max_candidates: int = 32
    inner_ratio: float = 0.68  # 保守去除圆周及其局部阈值光晕；大字可调高。
    patch_size: int = 160
    template_size: tuple = (48, 64)  # 宽、高
    threshold: float = 0.60  # 相似度下限；调低更容易通过，非统计概率。
    margin: float = 0.015  # 第一名与第二名“不同数字”的分数差。
    rotations: tuple = (-10, 0, 10)
    history: int = 5
    min_votes: int = 2


def read_image(path):
    """兼容 Windows 中文路径。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def normalize(binary, size):
    """紧致裁剪、保持长宽比缩放、居中；消除数字本身的尺度差异。"""
    points = cv2.findNonZero(binary)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    width, height = size
    factor = min((width - 10) / w, (height - 10) / h)
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    glyph = cv2.resize(binary[y:y+h, x:x+w], (nw, nh),
                       interpolation=cv2.INTER_AREA)
    out = np.zeros((height, width), np.uint8)
    ox, oy = (width - nw) // 2, (height - nh) // 2
    out[oy:oy+nh, ox:ox+nw] = glyph
    return out


class CircleDigitRecognizer:
    def __init__(self, config=None, template_dir=None):
        self.cfg = config or Config()
        c = self.cfg
        if (not c.scales or min(c.scales) <= 0 or c.min_radius < 2
                or c.max_radius <= c.min_radius or c.max_side < 32
                or not 0.3 < c.inner_ratio < 0.95
                or min(c.template_size) < 16 or c.patch_size < 32
                or c.max_candidates < 1 or not c.rotations
                or not 1 <= c.min_votes <= c.history
                or not 0 <= c.threshold <= 1 or not 0 <= c.margin <= 1):
            raise ValueError("配置参数超出有效范围")
        self.templates = self._templates(template_dir)
        self.clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
        self.recent = deque(maxlen=c.history)

    def _templates(self, directory):
        """有真实字体样本时使用 templates/0/*.png ... templates/9/*.png。
        每张模板应只含一个紧致裁剪后的数字，不含圆框，背景纯净。
        未指定目录时生成 OpenCV 字体，方便开箱运行。
        """
        templates = []
        for digit in range(10):
            glyphs = []
            if directory:
                folder = Path(directory) / str(digit)
                for p in sorted(folder.glob("*")):
                    if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                        continue
                    img = read_image(p)
                    if img is None:
                        raise ValueError(f"无法读取模板: {p}")
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    border = np.concatenate((bw[0], bw[-1], bw[:, 0], bw[:, -1]))
                    if np.mean(border) > 127:
                        bw = 255 - bw
                    if cv2.countNonZero(bw) == 0:
                        raise ValueError(f"空白模板: {p}")
                    glyphs.append(bw)
                if not glyphs:
                    raise ValueError(f"缺少数字 {digit} 的模板: {folder}")
            else:
                for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                             cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX):
                    for thickness in (2, 4, 6):
                        bw = np.zeros((120, 100), np.uint8)
                        cv2.putText(bw, str(digit), (12, 92), font, 3,
                                    255, thickness, cv2.LINE_AA)
                        glyphs.append(bw)
            for bw in glyphs:
                base = normalize(bw, self.cfg.template_size)
                h, w = base.shape
                for angle in self.cfg.rotations:
                    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
                    rotated = cv2.warpAffine(base, matrix, (w, h))
                    templates.append((digit, normalize(rotated, self.cfg.template_size)))
        return templates

    def _circles(self, gray):
        """Hough 对小缺口较宽容；轮廓补充完整圆；圆周边缘支持度排除背景。"""
        c = self.cfg
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
        edges = cv2.Canny(blurred, c.hough_param1 / 2, c.hough_param1)
        near_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
        circles = []
        found = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=c.hough_dp,
            minDist=c.hough_min_dist, param1=c.hough_param1,
            param2=c.hough_param2, minRadius=c.min_radius,
            maxRadius=c.max_radius)
        if found is not None:
            circles.extend(found[0].tolist())
        if c.use_contours:
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if perimeter <= 0 or area < np.pi * c.min_radius ** 2 * 0.65:
                    continue
                if 4 * np.pi * area / perimeter ** 2 < c.circularity:
                    continue
                (x, y), r = cv2.minEnclosingCircle(contour)
                if c.min_radius <= r <= c.max_radius and area / (np.pi * r*r) > 0.78:
                    circles.append((x, y, r))
        angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        h, w = gray.shape
        verified = []
        for x, y, r in circles:
            # 不对画面截断的圆作可靠定位；避免补边制造假的圆内数字。
            if x-r < 0 or y-r < 0 or x+r >= w or y+r >= h:
                continue
            xx = np.rint(x + r * np.cos(angles)).astype(int)
            yy = np.rint(y + r * np.sin(angles)).astype(int)
            # 浮点坐标虽在图内，四舍五入后仍可能等于宽/高。
            xx = np.clip(xx, 0, w - 1)
            yy = np.clip(yy, 0, h - 1)
            support = float(np.mean(near_edges[yy, xx] > 0))
            if support >= c.edge_support:
                verified.append((float(x), float(y), float(r), support))
        return verified

    def _glyphs(self, gray, x, y, r):
        c = self.cfg
        side = max(8, round(2 * r))
        patch = cv2.getRectSubPix(gray, (side, side), (float(x), float(y)))
        patch = cv2.resize(patch, (c.patch_size, c.patch_size))
        patch = cv2.GaussianBlur(self.clahe.apply(patch), (3, 3), 0)
        n = c.patch_size
        yy, xx = np.ogrid[:n, :n]
        radius = n * c.inner_ratio / 2
        distance = np.hypot(xx - (n-1)/2, yy - (n-1)/2)
        mask = distance < radius
        # Otsu 适合均匀光；局部阈值补充阴影场景；两种极性兼容黑白底。
        _, otsu = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(patch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 31, 7)
        for thresholded in (otsu, adaptive):
            for invert in (False, True):
                bw = (255 - thresholded) if invert else thresholded.copy()
                bw[~mask] = 0
                bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                count, labels, stats, centers = cv2.connectedComponentsWithStats(bw)
                components = []
                for label in range(1, count):
                    bx, by, width, height, area = stats[label]
                    cx, cy = centers[label]
                    if area < n*n*0.003 or height < n*0.18:
                        continue
                    if np.hypot(cx-n/2, cy-n/2) > radius*0.6:
                        continue
                    # 背景或残余圆框会接触内圆边界，应拒绝。
                    if np.any((labels == label) & (distance > radius - 3)):
                        continue
                    components.append((int(area), label))
                if not components:
                    continue
                _, label = max(components)
                glyph = np.uint8(labels == label) * 255
                # 闭运算可接合轻微断笔，但不能恢复缺失的大块笔画。
                yield normalize(glyph, c.template_size)

    def _match(self, glyph):
        scores = np.full(10, -1.0)
        padded = cv2.copyMakeBorder(glyph, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
        for digit, template in self.templates:
            # 留 3 像素平移余量；相关性加重叠率，降低残缺轮廓的误匹配。
            response = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
            _, corr, _, (x, y) = cv2.minMaxLoc(response)
            h, w = template.shape
            a, b = padded[y:y+h, x:x+w] > 100, template > 100
            union = np.count_nonzero(a | b)
            iou = np.count_nonzero(a & b) / max(1, union)
            scores[digit] = max(scores[digit], 0.75 * corr + 0.25 * iou)
        order = np.argsort(scores)
        best, second = int(order[-1]), int(order[-2])
        return best, float(scores[best]), float(scores[best] - scores[second])

    def detect_all(self, frame):
        """返回通过验证的候选，center/radius 均为原始输入图像坐标。"""
        if frame is None or frame.size == 0:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.dtype != np.uint8:
            raise ValueError("输入图像须为 uint8")
        h, w = gray.shape
        base_scale = min(1.0, self.cfg.max_side / max(h, w))
        candidates = []
        for scale in self.cfg.scales:
            factor = base_scale * scale
            sw, sh = max(8, round(w*factor)), max(8, round(h*factor))
            layer = cv2.resize(gray, (sw, sh), interpolation=(
                cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR))
            # 用实际宽高比还原，避免 resize 四舍五入造成坐标误差。
            sx, sy = sw / w, sh / h
            for x, y, r, support in self._circles(layer):
                candidates.append((x/sx, y/sy, r/np.sqrt(sx*sy), support))
        # 跨尺度去重，限制识别开销，避免一个圆重复投票。
        unique = []
        for item in sorted(candidates, key=lambda z: z[3], reverse=True):
            x, y, r, _ = item
            if any(np.hypot(x-a, y-b) < 0.3*min(r, q)
                   and abs(r-q) < 0.3*max(r, q) for a, b, q, _ in unique):
                continue
            unique.append(item)
            if len(unique) >= self.cfg.max_candidates:
                break
        results = []
        for x, y, r, support in unique:
            matches = [self._match(g) for g in self._glyphs(gray, x, y, r)]
            # 阈值/极性分支若相互矛盾且分数接近，宁可返回未识别。
            by_digit = {}
            for digit, score, gap in matches:
                if digit not in by_digit or score > by_digit[digit][0]:
                    by_digit[digit] = (score, gap)
            ranked = sorted(by_digit.items(), key=lambda z: z[1][0], reverse=True)
            if not ranked:
                continue
            number, (score, gap) = ranked[0]
            competing = ranked[1][1][0] if len(ranked) > 1 else -1
            if (score >= self.cfg.threshold and gap >= self.cfg.margin
                    and score - competing >= self.cfg.margin):
                results.append(dict(number=number, center=(round(x), round(y)),
                                    radius=float(r), confidence=score,
                                    circle_support=support))
        return sorted(results, key=lambda z: z['confidence'], reverse=True)

    def detect(self, frame):
        """单帧接口：返回 {number: int, center: (x, y)} 或 None。"""
        results = self.detect_all(frame)
        return self.public(results[0]) if results else None

    @staticmethod
    def public(result):
        return None if result is None else dict(number=result['number'], center=result['center'])

    def stabilize(self, result):
        """关联当前最高分圆，滑窗投票；无检测立即返回 None，不沿用旧坐标。"""
        if result is None:
            self.recent.clear()
            return None
        if self.recent:
            last = self.recent[-1]
            distance = np.linalg.norm(np.subtract(result['center'], last['center']))
            ratio = result['radius'] / last['radius']
            if distance > max(20, 0.65*result['radius']) or not 0.65 < ratio < 1.55:
                self.recent.clear()
        self.recent.append(result)
        number, votes = Counter(v['number'] for v in self.recent).most_common(1)[0]
        if votes < self.cfg.min_votes or number != result['number']:
            return None
        return result  # 使用当前帧圆心，避免运动时平滑引入延迟。


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('camera', 'image', 'video'), default='camera',
                        help='默认 camera：直接打开摄像头和识别窗口')
    parser.add_argument('--source', help='图片/视频路径；摄像头模式为整数设备编号，默认 0')
    parser.add_argument('--camera', type=int, default=0, help='摄像头编号，默认 0')
    parser.add_argument('--width', type=int, default=640, help='请求的摄像头画面宽度')
    parser.add_argument('--height', type=int, default=480, help='请求的摄像头画面高度')
    parser.add_argument('--templates', help='真实数字模板目录，包含 0 到 9 子目录')
    parser.add_argument('--scales', default='0.5,1.0,1.5')
    parser.add_argument('--threshold', type=float, default=Config.threshold)
    parser.add_argument('--margin', type=float, default=Config.margin)
    parser.add_argument('--min-radius', type=int, default=14)
    parser.add_argument('--max-radius', type=int, default=180)
    parser.add_argument('--param2', type=float, default=30)
    parser.add_argument('--votes', type=int, default=Config.min_votes)
    parser.add_argument('--no-gui', action='store_true')
    parser.add_argument('--output', help='保存最后一帧的标注图片，如 result.png')
    args = parser.parse_args()
    if args.mode != 'camera' and not args.source:
        parser.error('图片/视频模式必须提供 --source')
    if args.width <= 0 or args.height <= 0:
        parser.error('--width 和 --height 必须大于 0')
    cfg = Config(scales=tuple(float(v) for v in args.scales.split(',')),
                 threshold=args.threshold, margin=args.margin,
                 min_radius=args.min_radius, max_radius=args.max_radius,
                 hough_param2=args.param2, min_votes=args.votes)
    recognizer = CircleDigitRecognizer(cfg, args.templates)
    capture, annotated = None, None
    window = 'Live digit and circle center - Q / ESC to quit'
    try:
        if not args.no_gui:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, args.width, args.height)
            startup = np.zeros((args.height, args.width, 3), np.uint8)
            cv2.putText(startup, 'Opening camera...' if args.mode == 'camera' else 'Loading...',
                        (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow(window, startup)
            cv2.waitKey(1)
        if args.mode != 'image':
            source = (int(args.source) if args.source is not None else args.camera
                      ) if args.mode == 'camera' else args.source
            # Windows 优先 DirectShow；失败再使用 OpenCV 默认后端。
            backend = cv2.CAP_DSHOW if os.name == 'nt' and args.mode == 'camera' else cv2.CAP_ANY
            capture = cv2.VideoCapture(source, backend)
            if not capture.isOpened() and backend != cv2.CAP_ANY:
                capture.release()
                capture = cv2.VideoCapture(source)
            if not capture.isOpened():
                raise RuntimeError(f'无法打开输入: {source}。请检查摄像头连接、占用和系统相机权限。')
            if args.mode == 'camera':
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame_index = 0
        while True:
            started = time.perf_counter()
            if args.mode == 'image':
                frame = read_image(args.source)
                if frame is None:
                    raise RuntimeError(f'无法解码图片: {args.source}')
            else:
                ok, frame = capture.read()
                if not ok:
                    if args.mode == 'camera' or frame_index == 0:
                        raise RuntimeError('无法读取输入帧')
                    break
            detections = recognizer.detect_all(frame)
            best = detections[0] if detections else None
            result = best if args.mode == 'image' else recognizer.stabilize(best)
            # JSON 中 tuple 会显示为数组；Python 接口仍返回 tuple。
            if result is not None:
                print(json.dumps(recognizer.public(result), ensure_ascii=False), flush=True)
            annotated = frame.copy()
            for d in detections:
                center, r = d['center'], round(d['radius'])
                color = (0, 255, 0) if d is result else (0, 190, 255)
                cv2.circle(annotated, center, r, color, 2)
                cv2.drawMarker(annotated, center, color, cv2.MARKER_CROSS, 14, 2)
                cv2.putText(annotated, f"{d['number']} {d['confidence']:.2f} {center}",
                            (max(0, center[0]-r), max(20, center[1]-r-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if result is None:
                cv2.putText(annotated, 'No confirmed digit', (15, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                x, y = result['center']
                cv2.putText(annotated, f"Number: {result['number']}  Center: ({x}, {y})",
                            (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            fps = 1.0 / max(time.perf_counter() - started, 1e-6)
            cv2.putText(annotated, f'FPS: {fps:.1f} | Q / ESC: quit',
                        (15, annotated.shape[0]-15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 180, 0), 2)
            if not args.no_gui:
                cv2.imshow(window, annotated)
                key = cv2.waitKey(0 if args.mode == 'image' else 1) & 0xFF
                if key in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            frame_index += 1
            if args.mode == 'image':
                break
        if args.output and annotated is not None:
            suffix = Path(args.output).suffix or '.png'
            ok, encoded = cv2.imencode(suffix, annotated)
            if not ok:
                raise RuntimeError('标注图编码失败')
            encoded.tofile(args.output)
    finally:
        if capture is not None:
            capture.release()
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
