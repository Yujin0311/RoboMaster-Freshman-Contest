"""LAB 三色哑铃物块摄像头实时识别及三维投影模拟。依赖：opencv-python、numpy。

运行：python color_recognition_demo.py
指定摄像头：python color_recognition_demo.py --camera 1
模拟测试：python color_recognition_demo.py --simulate --no-gui
坐标单位为 mm；OpenCV LAB 范围为 L/a/b:0~255（a、b 中性值为 128）。
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from camera_calibration import FrameUndistorter


class ColorDetector:
    LABELS = {"A": "深蓝色", "B": "浅蓝色", "C": "绿色"}
    DRAW_COLORS = {"A": (0, 180, 255), "B": (0, 255, 0), "C": (255, 0, 255)}

    def __init__(self, min_area=30):
        # OpenCV uint8 LAB：L 为明度，a/b 以 128 为中性点。
        # 蓝色 b 偏低，绿色 a 偏低；蓝色再按 L 分成深蓝和标准蓝。
        # 默认值仅作起点，应在固定曝光和白平衡下对实物取样校准。
        self.lab_ranges = {
            "A": (np.array([15, 135, 35], np.uint8),
                  np.array([89, 205, 115], np.uint8)),
            "B": (np.array([90, 130, 20], np.uint8),
                  np.array([230, 210, 115], np.uint8)),
            "C": (np.array([35, 25, 135], np.uint8),
                  np.array([245, 115, 235], np.uint8)),
        }
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.min_area = min_area

    def classify_color(self, lab_value):
        value = np.asarray(lab_value, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("lab_value 必须是包含 L、a、b 的三个有限数值")
        for label, (lower, upper) in self.lab_ranges.items():
            if np.all(value >= lower) and np.all(value <= upper):
                return label
        return "Unknown"

    def detect(self, image):
        if (image is None or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or image.size == 0):
            raise ValueError("image 必须是非空 uint8 BGR 三通道图像")
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        results = {}
        for label, (lower, upper) in self.lab_ranges.items():
            mask = cv2.inRange(lab, lower, upper)
            # 开运算：先腐蚀后膨胀，去掉孤立噪声；闭运算填小孔。
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours
                        if cv2.contourArea(c) >= self.min_area and self.is_dumbbell(c)]
            results[label] = {"mask": mask, "contours": contours}
        return results

    @staticmethod
    def is_dumbbell(contour):
        """沿最小外接矩形长轴测量轮廓：两端宽、中间窄，允许旋转和透视。

        适用于图片所示侧视物块；端面朝向相机或严重遮挡时可能无法识别。
        """
        (_, _), (w, h), _ = cv2.minAreaRect(contour)
        if min(w, h) < 4 or not 1.25 <= max(w, h) / min(w, h) <= 4.5:
            return False
        # 填充后再投影，避免轮廓点密度影响宽度统计。
        x, y, bw, bh = cv2.boundingRect(contour)
        local = contour - np.array([[[x, y]]], dtype=contour.dtype)
        silhouette = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(silhouette, [local], -1, 255, cv2.FILLED)
        yy, xx = np.nonzero(silhouette)
        points = np.column_stack((xx, yy)).astype(float)
        centered = points - points.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        along = centered @ axes[:, 1]
        across = centered @ axes[:, 0]
        span = np.ptp(along)
        if span < 8:
            return False
        widths = []
        for low, high in ((0.06, 0.28), (0.38, 0.62), (0.72, 0.94)):
            strip = across[(along >= along.min() + low * span)
                           & (along <= along.min() + high * span)]
            if len(strip) < 3:
                return False
            widths.append(np.ptp(strip) + 1)
        left, middle, right = widths
        return min(left, right) >= 1.08 * middle and min(left, right) / max(left, right) >= 0.5

    def visualize(self, image, results=None):
        output = image.copy()
        if results is None:
            results = self.detect(image)
        for label, item in results.items():
            color = self.DRAW_COLORS[label]
            for contour in item["contours"]:
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
                cv2.putText(output, label, (x, max(18, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return output


class RobustnessTester:
    def __init__(self, detector, camera_matrix, dist_coeffs=None,
                 rvec=None, tvec=None, seed=42):
        self.detector = detector
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = (np.zeros(5) if dist_coeffs is None
                            else np.asarray(dist_coeffs, dtype=np.float64))
        self.rvec = np.asarray(rvec if rvec is not None else [0, 0, 0],
                               dtype=np.float64).reshape(3, 1)
        # 世界坐标允许负 Z，通过外参把测试空间放到相机前方。
        self.tvec = np.asarray(tvec if tvec is not None else [0, 0, 3000],
                               dtype=np.float64).reshape(3, 1)
        self.rng = np.random.default_rng(seed)

    def generate_random_3d_points(self, n_points, space_bounds):
        """space_bounds 可为 (-1000,1000)，或每轴一组上下界的 (3,2) 数组。"""
        bounds = np.asarray(space_bounds, dtype=float)
        if bounds.shape == (2,):
            bounds = np.tile(bounds, (3, 1))
        if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1])):
            raise ValueError("space_bounds 应为有限且下界小于上界的 (2,) 或 (3,2) 数组")
        if not isinstance(n_points, (int, np.integer)) or n_points < 1:
            raise ValueError("n_points 必须为正整数")
        return self.rng.uniform(bounds[:, 0], bounds[:, 1], (n_points, 3))

    def project_to_2d(self, points_3d, camera_matrix, dist_coeffs, rvec, tvec):
        """应用相机内参、旋转、平移和畸变；相机后方点返回 NaN 坐标。"""
        points = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError("3D 坐标必须为有限数值")
        rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
        camera_points = points @ rotation.T + np.asarray(tvec).reshape(1, 3)
        projected = np.full((len(points), 2), np.nan)
        valid = camera_points[:, 2] > 1e-6
        if np.any(valid):
            uv, _ = cv2.projectPoints(
                points[valid], np.asarray(rvec, dtype=np.float64),
                np.asarray(tvec, dtype=np.float64),
                np.asarray(camera_matrix, dtype=np.float64), dist_coeffs)
            projected[valid] = uv.reshape(-1, 2)
        return projected

    def test_robustness(self, image, points_3d):
        """从参考图提取材质，每种材质依次放到每个 3D 点，避免位置与类别混淆。

        每次生成独立帧；真值来自指定材质，不由检测结果反推。
        角度是视线与相机光轴夹角，材质假定朝向相机；不是任意表面姿态。
        """
        references = self.detector.detect(image)
        reference_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        materials = {}
        for label, item in references.items():
            pixels = reference_lab[item["mask"] > 0]
            if len(pixels) == 0:
                raise ValueError(f"参考图中未找到类别 {label} 的材质样本")
            materials[label] = np.median(pixels, axis=0)

        points = np.asarray(points_3d, dtype=np.float64).reshape(-1, 3)
        projected = self.project_to_2d(points, self.camera_matrix, self.dist_coeffs,
                                       self.rvec, self.tvec)
        rotation, _ = cv2.Rodrigues(self.rvec)
        camera_points = points @ rotation.T + self.tvec.reshape(1, 3)
        height, width = image.shape[:2]
        records, panels = [], []
        for index, (point, uv, cam) in enumerate(zip(points, projected, camera_points)):
            print(f"\n点 {index + 1}: 世界坐标(mm)={point.round(2).tolist()}")
            print(f"  相机深度={cam[2]:.2f} mm, 投影像素={uv.round(2).tolist()}")
            # 检查浮点坐标后仍须检查取整结果，避免宽/高边界越界。
            visible = np.isfinite(uv).all() and 0 <= uv[0] < width and 0 <= uv[1] < height
            if visible:
                x, y = np.rint(uv).astype(int)
                visible = 0 <= x < width and 0 <= y < height
            if not visible:
                print("  提示：点在相机后方或投影到图像外，跳过三个材质测试。")
                for label in materials:
                    records.append(dict(point=index + 1, xyz=point.tolist(),
                                        uv=uv.tolist(), expected=label,
                                        predicted=None, status="skipped", consistent=None))
                continue

            angle = np.arctan2(np.linalg.norm(cam[:2]), cam[2])
            # 人工近似光照模型：深度增加稍微变暗，斜视降低亮度。
            # 此模型用于可复现实验，不表示真实成像系统的光度定律。
            gain = np.clip((1 - 0.06 * (cam[2] - 3000) / 1000)
                           * (0.96 + 0.04 * np.cos(angle)), 0.82, 1.10)
            radius = max(5, int(self.camera_matrix[0, 0] * 90 / cam[2]))
            print(f"  离轴角={np.degrees(angle):.2f} 度, 光照系数={gain:.3f}")
            for label, base_lab in materials.items():
                frame = np.full_like(image, 38)
                # 固定物理尺寸对应的像素尺寸随深度变化。
                half_w = max(4, int(radius * 0.55 * np.cos(angle)))
                x0, x1 = max(0, x - half_w), min(width, x + half_w + 1)
                y0, y1 = max(0, y - radius), min(height, y + radius + 1)
                patch = np.empty((y1 - y0, x1 - x0, 3), np.float32)
                patch[:] = base_lab
                noise = self.rng.normal(0, 2.0, patch.shape[:2])
                gradient = np.linspace(-3, 3, patch.shape[1])[None, :]
                patch[:, :, 0] = base_lab[0] * gain + noise + gradient
                patch[:, :, 1:] += self.rng.normal(0, 1.0, patch[:, :, 1:].shape)
                patch = np.clip(patch, 0, 255).astype(np.uint8)
                material = cv2.cvtColor(patch, cv2.COLOR_LAB2BGR)
                silhouette = dumbbell_mask(y1 - y0, x1 - x0)
                region = frame[y0:y1, x0:x1]
                region[silhouette > 0] = material[silhouette > 0]
                detections = self.detector.detect(frame)
                # 用投影中心附近区域内的掩码占比投票，而非单个噪声像素。
                roi = (slice(max(y0, y - 3), min(y1, y + 4)),
                       slice(max(x0, x - 3), min(x1, x + 4)))
                scores = {key: float(np.mean(item["mask"][roi] > 0))
                          for key, item in detections.items()}
                predicted = max(scores, key=scores.get)
                if scores[predicted] < 0.5 or not any(
                        cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0
                        for c in detections[predicted]["contours"]):
                    predicted = "Unknown"
                consistent = predicted == label
                measured = np.median(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[roi],
                                     axis=(0, 1))
                records.append(dict(point=index + 1, xyz=point.tolist(), uv=uv.tolist(),
                                    expected=label, predicted=predicted, status="tested",
                                    consistent=consistent, lab=measured.tolist()))
                print(f"  真值={label}({self.detector.LABELS[label]}), "
                      f"识别={predicted}, LAB={measured.round(1).tolist()}, "
                      f"是否一致={'是' if consistent else '否'}")
                panel = self.detector.visualize(frame)
                cv2.drawMarker(panel, (x, y), (255, 255, 255),
                               cv2.MARKER_CROSS, 14, 1)
                cv2.putText(panel, f"P{index + 1} truth:{label} result:{predicted}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                panels.append(cv2.resize(panel, (320, 240)))

        tested = [r for r in records if r["status"] == "tested"]
        correct = sum(r["consistent"] for r in tested)
        accuracy = correct / len(tested) if tested else None
        print(f"\n有效测试 {len(tested)}/{len(records)}，正确 {correct}，"
              + (f"准确率 {accuracy:.2%}" if accuracy is not None else "准确率 N/A（无有效样本）"))
        for label in materials:
            samples = [r for r in tested if r["expected"] == label]
            print(f"类别 {label} 跨位置全部正确："
                  + (str(all(r["consistent"] for r in samples)) if samples else "N/A")
                  + f"（有效位置 {len(samples)}/{len(points)}）")
        montage = None
        if panels:
            while len(panels) % 3:
                panels.append(np.zeros_like(panels[0]))
            montage = np.vstack([np.hstack(panels[i:i + 3])
                                 for i in range(0, len(panels), 3)])
        return {"records": records, "accuracy": accuracy, "montage": montage}


def dumbbell_mask(height, width):
    """生成两端宽、中间窄的侧视哑铃轮廓。"""
    mask = np.zeros((height, width), np.uint8)
    end = max(1, int(height * 0.22))
    inset = max(1, int(width * 0.20))
    mask[:end] = 255
    mask[-end:] = 255
    mask[:, inset:width - inset] = 255
    return mask


def create_test_image(seed=7):
    rng = np.random.default_rng(seed)
    image = np.full((720, 960, 3), 38, dtype=np.uint8)
    # 独立指定 BGR 材质，测试图不由检测阈值反推。
    for label, bgr, x in [("A", (95, 30, 15), 100),
                           ("B", (220, 95, 25), 400),
                           ("C", (40, 185, 45), 700)]:
        patch = np.empty((300, 150, 3), np.float32)
        patch[:] = bgr
        patch += rng.normal(0, 1.5, patch.shape)
        patch = np.clip(patch, 0, 255).astype(np.uint8)
        region = image[230:530, x:x + 150]
        mask = dumbbell_mask(300, 150)
        region[mask > 0] = patch[mask > 0]
        cv2.putText(image, label, (x + 55, 205), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2)
    for x, y in rng.integers([0, 0], [960, 720], size=(180, 2)):
        image[y, x] = (255, 0, 0)
    return image


def run_camera(detector, camera_index=1, width=1280, height=720,
               output_dir=Path("color_demo_output")):
    """实时采集；滑条调节当前类别，单击画面读取局部 LAB，S 保存参数。"""
    output_dir = Path(output_dir)
    undistorter = FrameUndistorter()
    settings_path = output_dir / "camera_lab.json"
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            ranges = {}
            for label in detector.LABELS:
                bounds = np.asarray(settings[label], dtype=float)
                if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                        or np.any(bounds[0] > bounds[1]) or np.any(bounds < 0)
                        or np.any(bounds > [255, 255, 255])):
                    raise ValueError(f"类别 {label} 的 LAB 范围无效")
                ranges[label] = tuple(bounds.astype(np.uint8))
            detector.lab_ranges = ranges
            print(f"已加载现场 LAB 参数：{settings_path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"无法加载 LAB 参数，使用默认值：{exc}")

    # Windows DirectShow 编号 1：USB 摄像头 Integrated Webcam。
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_index, backend)
    frame_state = {"lab": None, "sample": None}
    video_window, mask_window, controls = "Dumbbell Materials", "Color Masks", "LAB Controls"
    labels = list(detector.LABELS)
    slider_names = ("L min", "a min", "b min", "L max", "a max", "b max")

    def sample_lab(event, x, y, _flags, _param):
        lab = frame_state["lab"]
        if event == cv2.EVENT_LBUTTONDOWN and lab is not None:
            if 0 <= x < lab.shape[1] and 0 <= y < lab.shape[0]:
                region = lab[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
                value = np.median(region, axis=(0, 1)).astype(int)
                label = detector.classify_color(value)
                frame_state["sample"] = f"LAB={value.tolist()} class={label}"
                print(f"采样像素 ({x}, {y})：{frame_state['sample']}")

    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {camera_index}，请检查连接、占用情况或使用 --camera 1")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # 使用原始像素尺寸显示，保证鼠标坐标对应原始图像坐标。
        cv2.namedWindow(video_window, cv2.WINDOW_AUTOSIZE)
        cv2.namedWindow(mask_window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window, 960, 240)
        cv2.namedWindow(controls, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(controls, 480, 420)
        cv2.setMouseCallback(video_window, sample_lab)
        cv2.createTrackbar("Class A=0 B=1 C=2", controls, 0, 2, lambda _: None)
        for name, value, maximum in zip(slider_names,
                                        np.concatenate(detector.lab_ranges["A"]),
                                        (255, 255, 255, 255, 255, 255)):
            cv2.createTrackbar(name, controls, int(value), maximum, lambda _: None)
        active_class = 0
        print("摄像头实时检测：A=深蓝，B=标准蓝，C=标准绿。")
        print("LAB Controls 选择类别并调节阈值；单击画面查看局部 LAB。")
        print("按 S 保存当前画面和 LAB 参数（下次自动加载）；按 Q / Esc 退出。")
        print("建议在稳定光源下固定相机曝光与白平衡，再用实物调整三个类别的阈值。")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("摄像头读取失败，请检查设备是否断开或被其他程序占用")
            # 实拍先去畸变，LAB 取样、检测和保存均使用校正后的坐标。
            frame = undistorter.apply(frame)
            chosen = cv2.getTrackbarPos("Class A=0 B=1 C=2", controls)
            if chosen != active_class:
                # 将上一类别最后一次滑条编辑写回，然后显示新类别参数。
                values = [cv2.getTrackbarPos(name, controls) for name in slider_names]
                low, high = np.array(values[:3]), np.array(values[3:])
                detector.lab_ranges[labels[active_class]] = (
                    np.minimum(low, high).astype(np.uint8),
                    np.maximum(low, high).astype(np.uint8))
                for name, value in zip(slider_names,
                                       np.concatenate(detector.lab_ranges[labels[chosen]])):
                    cv2.setTrackbarPos(name, controls, int(value))
                active_class = chosen
            values = [cv2.getTrackbarPos(name, controls) for name in slider_names]
            low, high = np.array(values[:3]), np.array(values[3:])
            detector.lab_ranges[labels[active_class]] = (
                np.minimum(low, high).astype(np.uint8),
                np.maximum(low, high).astype(np.uint8))
            frame_state["lab"] = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            results = detector.detect(frame)
            annotated = detector.visualize(frame, results)
            counts = "  ".join(f"{label}: {len(results[label]['contours'])}"
                               for label in labels)
            cv2.putText(annotated, counts + "  Q:quit S:save", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if frame_state["sample"]:
                cv2.putText(annotated, frame_state["sample"], (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            masks = []
            for label in labels:
                panel = cv2.cvtColor(results[label]["mask"], cv2.COLOR_GRAY2BGR)
                cv2.putText(panel, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, detector.DRAW_COLORS[label], 2)
                masks.append(cv2.resize(panel, (320, 240)))
            cv2.imshow(video_window, annotated)
            cv2.imshow(mask_window, np.hstack(masks))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                output_dir.mkdir(parents=True, exist_ok=True)
                for name, output in (("camera_original.png", frame),
                                     ("camera_detected.png", annotated)):
                    success, encoded = cv2.imencode(".png", output)
                    if not success:
                        raise RuntimeError(f"无法编码 {name}")
                    encoded.tofile(str(output_dir / name))
                settings_path.write_text(json.dumps(
                    {label: [low.tolist(), high.tolist()]
                     for label, (low, high) in detector.lab_ranges.items()},
                    indent=2), encoding="utf-8")
                print(f"已保存画面及 LAB 参数：{output_dir.resolve()}")
            if any(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
                   for name in (video_window, mask_window, controls)):
                break
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="运行模拟测试；默认打开摄像头")
    parser.add_argument("--camera", type=int, default=1, help="摄像头编号，默认 1（USB 摄像头 Integrated Webcam）")
    parser.add_argument("--width", type=int, default=1280, help="请求采集宽度")
    parser.add_argument("--height", type=int, default=720, help="请求采集高度")
    parser.add_argument("--min-area", type=float, default=300, help="最小物料轮廓面积(px²)")
    parser.add_argument("--no-gui", action="store_true", help="只保存结果，不打开窗口")
    parser.add_argument("--seed", type=int, default=42, help="三维点与噪声随机种子")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "color_demo_output")
    args = parser.parse_args()
    if args.camera < 0 or args.width <= 0 or args.height <= 0 or args.min_area <= 0:
        parser.error("摄像头编号必须非负，宽、高、最小面积必须为正数")
    if not args.simulate:
        if args.no_gui:
            parser.error("摄像头模式需要窗口；无窗口模拟请使用 --simulate --no-gui")
        try:
            run_camera(ColorDetector(min_area=args.min_area), args.camera,
                       args.width, args.height, args.output_dir)
        except (RuntimeError, ValueError, cv2.error, OSError) as exc:
            parser.exit(1, f"摄像头检测停止：{exc}\n")
        return
    image = create_test_image()
    detector = ColorDetector()
    # K；外参对应 P=K[R|t]，非零畸变时再使用 OpenCV 畸变模型。
    camera_matrix = np.array([[620, 0, 480], [0, 620, 360], [0, 0, 1]], dtype=float)
    tester = RobustnessTester(detector, camera_matrix, dist_coeffs=np.zeros(5),
                              rvec=[0.06, -0.08, 0.02], tvec=[0, 0, 3000], seed=args.seed)
    points = tester.generate_random_3d_points(3, (-1000, 1000))
    results = tester.test_robustness(image, points)
    annotated = detector.visualize(image)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"original.png": image, "detected.png": annotated,
               "robustness.png": results["montage"]}
    for name, output in outputs.items():
        if output is not None:
            # imencode + tofile 支持 Windows 中文路径。
            ok, encoded = cv2.imencode(".png", output)
            if not ok:
                raise RuntimeError(f"无法编码图像：{name}")
            encoded.tofile(str(args.output_dir / name))
    print(f"\n结果图已保存至：{args.output_dir.resolve()}")
    print("注意：这是固定阈值的受控模拟测试，不能代替真实工业数据验证。")
    if not args.no_gui:
        try:
            for name, output in outputs.items():
                if output is not None:
                    cv2.imshow(name, output)
            print("按任意键关闭图像窗口。")
            cv2.waitKey(0)
        except cv2.error as exc:
            print(f"无法打开图像窗口，请使用 --no-gui 并查看保存图片：{exc}")
        finally:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()
