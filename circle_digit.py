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
from PIL import Image, ImageDraw, ImageFont

from camera_calibration import FrameUndistorter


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
    unfitted_support: float = 0.80  # 无完整椭圆轮廓佐证的霍夫圆要求更高覆盖率。
    max_candidates: int = 32
    inner_ratio: float = 0.68  # 保守去除圆周及其局部阈值光晕；大字可调高。
    patch_size: int = 160
    template_size: tuple = (48, 64)  # 宽、高
    threshold: float = 0.67  # 相似度下限；在易识别与少误识别之间折中，非概率。
    margin: float = 0.025  # 第一名与第二名“不同数字”的分数差。
    rotations: tuple = (-10, 0, 10)
    font_paths: tuple = ()  # 可指定真实印刷字体；为空时使用系统常见无衬线字体。
    history: int = 5
    min_votes: int = 3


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
        self.target_circle = None  # 当前帧最大候选圆；数字不通过时也可显示目标。
        self.confirmed_number = None

    def _templates(self, directory):
        """有真实字体样本时使用 templates/0/*.png ... templates/9/*.png。
        每张模板应只含一个紧致裁剪后的数字，不含圆框，背景纯净。
        未指定目录时生成 OpenCV 字体，方便开箱运行。
        """
        templates = []
        font_paths = list(self.cfg.font_paths)
        if not directory and not font_paths:
            system_fonts = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts'
            font_paths = [p for p in (
                system_fonts/'arial.ttf', system_fonts/'arialbd.ttf', system_fonts/'arialn.ttf',
                Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
                Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'),
            ) if p.is_file()]
        printed_fonts = [ImageFont.truetype(str(p), 96) for p in font_paths] if not directory else []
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
                # OpenCV 字体与打印出来的 Arial 等字体差别明显，直接补充
                # 系统字体模板，不通过降低阈值来强行接受不相似的数字。
                for font in printed_fonts:
                    for stroke in (0, 1):
                        canvas = Image.new('L', (160, 160), 0)
                        draw = ImageDraw.Draw(canvas)
                        left, top, right, bottom = draw.textbbox((0, 0), str(digit), font=font, stroke_width=stroke)
                        draw.text(((160-right-left)/2, (160-bottom-top)/2), str(digit),
                                  fill=255, font=font, stroke_width=stroke)
                        glyphs.append(np.array(canvas))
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
        gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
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
            # 背景杂物的边缘可能碰巧落在大圆上；真实圆周的梯度应指向径向。
            aligned = np.zeros(len(angles), dtype=bool)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    px, py = np.clip(xx+dx, 0, w-1), np.clip(yy+dy, 0, h-1)
                    vx, vy = gx[py, px], gy[py, px]
                    cosine = np.abs(vx*np.cos(angles) + vy*np.sin(angles)) / (np.hypot(vx, vy)+1e-6)
                    aligned |= (edges[py, px] > 0) & (cosine > 0.85)
            support = min(support, float(np.mean(aligned)))
            if support >= c.edge_support:
                verified.append((float(x), float(y), float(r), support))
        return verified

    def _ellipses(self, gray):
        """倾斜拍摄的圆呈椭圆：拟合完整轮廓并验证面积和径向残差。"""
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        edges = cv2.Canny(blur, self.cfg.hough_param1/2, self.cfg.hough_param1)
        found = []
        for mask in (binary, edges):
            contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if len(contour) < 20 or cv2.contourArea(contour) < np.pi*self.cfg.min_radius**2*0.65:
                    continue
                (x, y), (width, height), angle = cv2.fitEllipse(contour)
                a, b = width/2, height/2
                r = np.sqrt(a*b)
                if not self.cfg.min_radius <= r <= self.cfg.max_radius or min(a, b)/max(a, b) < 0.5:
                    continue
                if not 0.86 < cv2.contourArea(contour)/(np.pi*a*b) < 1.10:
                    continue
                theta = np.deg2rad(angle)
                co, si = np.cos(theta), np.sin(theta)
                pts = contour[:, 0].astype(float) - (x, y)
                u = (co*pts[:, 0]+si*pts[:, 1])/a
                v = (-si*pts[:, 0]+co*pts[:, 1])/b
                if np.quantile(np.abs(np.hypot(u, v)-1), 0.9) > 0.06:
                    continue
                ext_x = np.hypot(a*co, b*si)
                ext_y = np.hypot(a*si, b*co)
                if x-ext_x < 0 or y-ext_y < 0 or x+ext_x >= gray.shape[1] or y+ext_y >= gray.shape[0]:
                    continue
                found.append(dict(center=(x, y), radius=float(r), axes=(a, b),
                                  angle=angle, circle_support=1.0))
        return found

    def _glyphs(self, gray, x, y, r, geometry=None, inner_ratio=None):
        c = self.cfg
        side = max(8, round(2 * r))
        if geometry is not None and 'axes' in geometry:
            # 用椭圆形状矩阵做对称拉伸，保留数字朝向，避免 fitEllipse 的
            # 90 度轴交换把数字旋转成横向。该仿射近似改善轻度透视压缩。
            a, b = geometry['axes']
            theta = np.deg2rad(geometry['angle'])
            co, si = np.cos(theta), np.sin(theta)
            rotation = np.array([[co, -si], [si, co]])
            shape = rotation @ np.diag([a, b]) @ rotation.T
            uu, vv = np.meshgrid(np.linspace(-1, 1, c.patch_size), np.linspace(-1, 1, c.patch_size))
            map_x = (x + shape[0, 0]*uu + shape[0, 1]*vv).astype(np.float32)
            map_y = (y + shape[1, 0]*uu + shape[1, 1]*vv).astype(np.float32)
            patch = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR)
        else:
            patch = cv2.getRectSubPix(gray, (side, side), (float(x), float(y)))
            patch = cv2.resize(patch, (c.patch_size, c.patch_size))
        patch = cv2.GaussianBlur(self.clahe.apply(patch), (3, 3), 0)
        n = c.patch_size
        yy, xx = np.ogrid[:n, :n]
        radius = n * (c.inner_ratio if inner_ratio is None else inner_ratio) / 2
        distance = np.hypot(xx - (n-1)/2, yy - (n-1)/2)
        mask = distance < radius
        # Otsu 适合均匀光；局部阈值补充阴影场景；两种极性兼容黑白底。
        _, otsu = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(patch, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 31, 7)
        generated = False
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
                    # 多层靶环可能完整落在内圆内，不能当作数字 0。
                    component = np.uint8(labels == label)*255
                    outlines, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                    if hierarchy is not None and 0.8 < width/height < 1.25:
                        holes = [cv2.contourArea(outlines[j]) for j, node in enumerate(hierarchy[0]) if node[3] >= 0]
                        if holes and max(holes)/(width*height) > 0.48:
                            continue
                    components.append((int(area), label))
                if not components:
                    continue
                _, label = max(components)
                glyph = np.uint8(labels == label) * 255
                # 闭运算可接合轻微断笔，但不能恢复缺失的大块笔画。
                generated = True
                yield normalize(glyph, c.template_size)
        if not generated and inner_ratio is None and c.inner_ratio < 0.86:
            # 多层靶环只拟合到内圈时，大数字可能超出默认内掩膜。
            # 仅在没有可用字形时扩大掩膜，仍保留圆环/背景过滤。
            yield from self._glyphs(gray, x, y, r, geometry, inner_ratio=0.86)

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

    def ring_geometries(self, frame):
        """只找圆环几何（不认数字），按半径从大到小、同心去重；坐标对应输入图像。
        抓放前单目标对准用：夹着物料时数字可能被挡住，但外环仍看得到。"""
        if frame is None or frame.size == 0:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.dtype != np.uint8:
            raise ValueError("输入图像须为 uint8")
        return self._geometries(gray)

    def detect_all(self, frame, all_targets=False):
        """默认只识别最大圆；all_targets=True 用于比赛三圆环，坐标对应输入图像。"""
        self.target_circle = None
        if frame is None or frame.size == 0:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if gray.dtype != np.uint8:
            raise ValueError("输入图像须为 uint8")
        unique = self._geometries(gray)
        return self._read_digits(gray, unique if all_targets else unique[:1])

    def _geometries(self, gray):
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
            for item in self._ellipses(layer):
                x, y = item['center']
                a, b = item['axes']
                candidates.append(dict(item, center=(x/sx, y/sy),
                                       radius=item['radius']/np.sqrt(sx*sy),
                                       axes=(a/np.sqrt(sx*sy), b/np.sqrt(sx*sy))))
            for x, y, r, support in self._circles(layer):
                candidates.append(dict(center=(x/sx, y/sy), radius=r/np.sqrt(sx*sy),
                                       circle_support=support))
        # 必须先按原图半径排序，再去重/截断；不能先筛数字置信度，
        # 否则最大圆识别失败时会错误地选中更小但更易识别的圆。
        ellipses = [item for item in candidates if 'axes' in item]
        validated = list(ellipses)
        for item in candidates:
            if 'axes' in item:
                continue
            # 倾斜靶环的 Hough 圆可能偏心且半径过大，有完整拟合轮廓时
            # 使用轮廓几何；不能让错误的大圆覆盖几个真实靶标。
            nearby = [e for e in ellipses
                      if np.linalg.norm(np.subtract(e['center'], item['center'])) < 0.7*item['radius']
                      and 0.5 < e['radius']/item['radius'] < 1.8]
            if not nearby and item['circle_support'] >= self.cfg.unfitted_support:
                validated.append(item)
        unique = []
        for item in sorted(validated, key=lambda z: (z['radius'], z['circle_support']), reverse=True):
            x, y = item['center']
            r = item['radius']
            if any(np.linalg.norm(np.subtract(item['center'], other['center'])) < 0.3*min(r, other['radius'])
                   and abs(r-other['radius']) < 0.3*max(r, other['radius']) for other in unique):
                continue
            unique.append(item)
            if len(unique) >= self.cfg.max_candidates:
                break
        return unique

    def _read_digits(self, gray, geometries):
        results = []
        for geometry in geometries:
            x, y = geometry['center']
            r, support = geometry['radius'], geometry['circle_support']
            self.target_circle = dict(geometry, center=(round(x), round(y)))
            matches = [self._match(g) for g in self._glyphs(gray, x, y, r, geometry)]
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
                results.append(dict(geometry, number=number, center=(round(x), round(y)),
                                    radius=float(r), confidence=score,
                                    circle_support=support))
        return results

    def detect(self, frame):
        """单帧接口：返回 {number: int, center: (x, y)} 或 None。"""
        results = self.detect_all(frame)
        return self.public(results[0]) if results else None

    @staticmethod
    def public(result):
        return None if result is None else dict(number=result['number'], center=result['center'])

    def current_output(self, confirmed):
        """坐标来自本帧最大圆，独立于数字确认；绝不复用上帧坐标或数字。"""
        if self.target_circle is None:
            return None
        output = dict(center=self.target_circle['center'])
        if confirmed is not None:
            output['number'] = confirmed['number']
        return output

    def stabilize(self, result):
        """先确认数字，之后同数字立即返回当前帧圆心；丢失/换数字重新确认。"""
        if result is None:
            self.recent.clear()
            self.confirmed_number = None
            return None
        if self.confirmed_number is not None:
            if result['number'] == self.confirmed_number:
                # result 已由本帧最大圆检测和模板阈值验证。
                # 数字已确认后，移动不再触发投票等待，直接使用最新圆心。
                self.recent.clear()
                self.recent.append(result)
                return result
            # 最大圆的数字变了，先清除旧确认状态，避免沿用旧数字。
            self.confirmed_number = None
            self.recent.clear()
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
        self.confirmed_number = number
        return result  # 使用当前帧圆心，避免运动时平滑引入延迟。


def draw_target(frame, target, color):
    """显示本帧检测几何；倾斜圆使用拟合椭圆，不画成错误的正圆。"""
    if 'axes' in target:
        cv2.ellipse(frame, target['center'], tuple(round(v) for v in target['axes']),
                    float(target['angle']), 0, 360, color, 2)
    else:
        cv2.circle(frame, target['center'], round(target['radius']), color, 2)
    cv2.drawMarker(frame, target['center'], color, cv2.MARKER_CROSS, 14, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('camera', 'image', 'video'), default='camera',
                        help='默认 camera：直接打开摄像头和识别窗口')
    parser.add_argument('--source', help='图片/视频路径；摄像头模式为整数设备编号，默认 1（Integrated Webcam）')
    parser.add_argument('--camera', type=int, default=1, help='摄像头编号，默认 1（USB 摄像头 Integrated Webcam）')
    parser.add_argument('--width', type=int, default=1280, help='请求的摄像头画面宽度')
    parser.add_argument('--height', type=int, default=720, help='请求的摄像头画面高度')
    parser.add_argument('--raw', action='store_true', help='跳过去畸变（用于合成图或已经去畸变的输入）')
    parser.add_argument('--templates', help='真实数字模板目录，包含 0 到 9 子目录')
    parser.add_argument('--font', action='append', help='额外印刷字体路径，可多次指定')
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
                 hough_param2=args.param2, min_votes=args.votes,
                 font_paths=tuple(args.font or ()))
    recognizer = CircleDigitRecognizer(cfg, args.templates)
    undistorter = None if args.raw else FrameUndistorter()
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
            # 所有检测和返回坐标都以去畸变后的图像为准。
            if undistorter is not None:
                frame = undistorter.apply(frame)
            detections = recognizer.detect_all(frame)
            best = detections[0] if detections else None
            result = best if args.mode == 'image' else recognizer.stabilize(best)
            # 最大圆坐标每帧输出；数字识别失败/等待确认时只输出 center，
            # 不是输出 null，也不把第一次识别的坐标或数字冒充为当前结果。
            output = recognizer.current_output(result)
            if output is not None:
                print(json.dumps(output, ensure_ascii=False), flush=True)
            annotated = frame.copy()
            if not detections and recognizer.target_circle is not None:
                target = recognizer.target_circle
                draw_target(annotated, target, (0, 190, 255))
            for d in detections:
                center, r = d['center'], round(d['radius'])
                color = (0, 255, 0) if d is result else (0, 190, 255)
                draw_target(annotated, d, color)
                cv2.putText(annotated, f"{d['number']} {d['confidence']:.2f} {center}",
                            (max(0, center[0]-r), max(20, center[1]-r-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            if result is None:
                message = (f"Center: {recognizer.target_circle['center']}  Number: ?" if recognizer.target_circle
                           is not None else 'No circle detected')
                cv2.putText(annotated, message, (15, 28),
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
