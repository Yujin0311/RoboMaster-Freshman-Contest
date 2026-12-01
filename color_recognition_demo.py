"""HSV 蓝色物料摄像头实时识别及三维投影模拟。依赖：opencv-python、numpy。

运行：python color_recognition_demo.py
指定摄像头：python color_recognition_demo.py --camera 1
模拟测试：python color_recognition_demo.py --simulate --no-gui
坐标单位为 mm；OpenCV HSV 范围为 H:0~179，S/V:0~255。
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


class ColorDetector:
    LABELS = {"A": "深蓝色", "B": "标准蓝", "C": "浅蓝色"}
    DRAW_COLORS = {"A": (0, 180, 255), "B": (0, 255, 0), "C": (255, 0, 255)}

    def __init__(self, min_area=30):
        # V 分段互不重叠，避免一个像素被同时归入多个类别。
        # 浅蓝通常具有更高 V；S 不必比标准蓝高，因此允许中等饱和度。
        self.hsv_ranges = {
            "A": (np.array([100, 100, 25], np.uint8),
                  np.array([130, 255, 100], np.uint8)),
            "B": (np.array([100, 100, 101], np.uint8),
                  np.array([130, 255, 190], np.uint8)),
            "C": (np.array([100, 70, 191], np.uint8),
                  np.array([130, 255, 255], np.uint8)),
        }
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.min_area = min_area

    def classify_color(self, hsv_value):
        value = np.asarray(hsv_value, dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("hsv_value 必须是包含 H、S、V 的三个有限数值")
        for label, (lower, upper) in self.hsv_ranges.items():
            if np.all(value >= lower) and np.all(value <= upper):
                return label
        return "Unknown"

    def detect(self, image):
        if (image is None or image.dtype != np.uint8 or image.ndim != 3
                or image.shape[2] != 3 or image.size == 0):
            raise ValueError("image 必须是非空 uint8 BGR 三通道图像")
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        results = {}
        for label, (lower, upper) in self.hsv_ranges.items():
            mask = cv2.inRange(hsv, lower, upper)
            # 开运算：先腐蚀后膨胀，去掉孤立噪声；闭运算填小孔。
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours if cv2.contourArea(c) >= self.min_area]
            results[label] = {"mask": mask, "contours": contours}
        return results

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
        reference_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        materials = {}
        for label, item in references.items():
            pixels = reference_hsv[item["mask"] > 0]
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
            for label, base_hsv in materials.items():
                frame = np.full_like(image, 38)
                # 固定物理尺寸对应的像素尺寸随深度变化。
                half_w = max(4, int(radius * np.cos(angle)))
                x0, x1 = max(0, x - half_w), min(width, x + half_w + 1)
                y0, y1 = max(0, y - radius), min(height, y + radius + 1)
                patch = np.empty((y1 - y0, x1 - x0, 3), np.float32)
                patch[:] = base_hsv
                noise = self.rng.normal(0, 2.0, patch.shape[:2])
                gradient = np.linspace(-3, 3, patch.shape[1])[None, :]
                patch[:, :, 2] = base_hsv[2] * gain + noise + gradient
                patch[:, :, 1] += self.rng.normal(0, 1.5, patch.shape[:2])
                patch = np.clip(patch, 0, 255).astype(np.uint8)
                frame[y0:y1, x0:x1] = cv2.cvtColor(patch, cv2.COLOR_HSV2BGR)
                detections = self.detector.detect(frame)
                # 用投影中心附近区域内的掩码占比投票，而非单个噪声像素。
                roi = (slice(max(y0, y - 3), min(y1, y + 4)),
                       slice(max(x0, x - 3), min(x1, x + 4)))
                scores = {key: float(np.mean(item["mask"][roi] > 0))
                          for key, item in detections.items()}
                predicted = max(scores, key=scores.get)
                if scores[predicted] < 0.5:
                    predicted = "Unknown"
                consistent = predicted == label
                measured = np.median(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[roi],
                                     axis=(0, 1))
                records.append(dict(point=index + 1, xyz=point.tolist(), uv=uv.tolist(),
                                    expected=label, predicted=predicted, status="tested",
                                    consistent=consistent, hsv=measured.tolist()))
                print(f"  真值={label}({self.detector.LABELS[label]}), "
                      f"识别={predicted}, HSV={measured.round(1).tolist()}, "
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


def create_test_image(seed=7):
    rng = np.random.default_rng(seed)
    image = np.full((720, 960, 3), 38, dtype=np.uint8)
    for label, hsv, x in [("A", (115, 220, 65), 65),
                           ("B", (115, 230, 145), 365),
                           ("C", (110, 170, 230), 665)]:
        patch = np.empty((240, 230, 3), np.float32)
        patch[:] = hsv
        patch[:, :, 2] += (np.linspace(-8, 8, 230)[None, :]
                           + rng.normal(0, 2, (240, 230)))
        image[240:480, x:x + 230] = cv2.cvtColor(
            np.clip(patch, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        cv2.putText(image, label, (x + 90, 215), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (255, 255, 255), 2)
    # 孤立彩色噪声用于展示形态学去噪。
    for x, y in rng.integers([0, 0], [960, 720], size=(180, 2)):
        image[y, x] = (255, 0, 0)
    return image


def run_camera(detector, camera_index=0, width=1280, height=720,
               output_dir=Path("color_demo_output")):
    """实时采集；滑条调节当前类别，单击画面读取局部 HSV，S 保存参数。"""
    output_dir = Path(output_dir)
    settings_path = output_dir / "camera_hsv.json"
    if settings_path.exists():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            ranges = {}
            for label in detector.LABELS:
                bounds = np.asarray(settings[label], dtype=float)
                if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                        or np.any(bounds[0] > bounds[1]) or np.any(bounds < 0)
                        or np.any(bounds > [179, 255, 255])):
                    raise ValueError(f"类别 {label} 的 HSV 范围无效")
                ranges[label] = tuple(bounds.astype(np.uint8))
            detector.hsv_ranges = ranges
            print(f"已加载现场 HSV 参数：{settings_path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"无法加载 HSV 参数，使用默认值：{exc}")

    capture = cv2.VideoCapture(camera_index)
    frame_state = {"hsv": None, "sample": None}
    video_window, mask_window, controls = "Blue Materials", "Color Masks", "HSV Controls"
    labels = list(detector.LABELS)
    slider_names = ("H min", "S min", "V min", "H max", "S max", "V max")

    def sample_hsv(event, x, y, _flags, _param):
        hsv = frame_state["hsv"]
        if event == cv2.EVENT_LBUTTONDOWN and hsv is not None:
            if 0 <= x < hsv.shape[1] and 0 <= y < hsv.shape[0]:
                region = hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
                value = np.median(region, axis=(0, 1)).astype(int)
                label = detector.classify_color(value)
                frame_state["sample"] = f"HSV={value.tolist()} class={label}"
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
        cv2.setMouseCallback(video_window, sample_hsv)
        cv2.createTrackbar("Class A=0 B=1 C=2", controls, 0, 2, lambda _: None)
        for name, value, maximum in zip(slider_names,
                                        np.concatenate(detector.hsv_ranges["A"]),
                                        (179, 255, 255, 179, 255, 255)):
            cv2.createTrackbar(name, controls, int(value), maximum, lambda _: None)
        active_class = 0
        print("摄像头实时检测：A=深蓝，B=标准蓝，C=浅蓝。")
        print("HSV Controls 选择类别并调节阈值；单击画面查看局部 HSV。")
        print("按 S 保存当前画面和 HSV 参数（下次自动加载）；按 Q / Esc 退出。")
        print("建议在稳定光源下固定相机曝光与白平衡，再用实物调整三个类别的阈值。")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError("摄像头读取失败，请检查设备是否断开或被其他程序占用")
            chosen = cv2.getTrackbarPos("Class A=0 B=1 C=2", controls)
            if chosen != active_class:
                # 将上一类别最后一次滑条编辑写回，然后显示新类别参数。
                values = [cv2.getTrackbarPos(name, controls) for name in slider_names]
                low, high = np.array(values[:3]), np.array(values[3:])
                detector.hsv_ranges[labels[active_class]] = (
                    np.minimum(low, high).astype(np.uint8),
                    np.maximum(low, high).astype(np.uint8))
                for name, value in zip(slider_names,
                                       np.concatenate(detector.hsv_ranges[labels[chosen]])):
                    cv2.setTrackbarPos(name, controls, int(value))
                active_class = chosen
            values = [cv2.getTrackbarPos(name, controls) for name in slider_names]
            low, high = np.array(values[:3]), np.array(values[3:])
            detector.hsv_ranges[labels[active_class]] = (
                np.minimum(low, high).astype(np.uint8),
                np.maximum(low, high).astype(np.uint8))
            frame_state["hsv"] = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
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
                     for label, (low, high) in detector.hsv_ranges.items()},
                    indent=2), encoding="utf-8")
                print(f"已保存画面及 HSV 参数：{output_dir.resolve()}")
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
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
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
        except (RuntimeError, cv2.error, OSError) as exc:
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
