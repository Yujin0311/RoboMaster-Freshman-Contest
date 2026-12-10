"""统一比赛入口。默认无界面；python race_main.py --preview 开启预览。"""
import argparse
from collections import deque
import json
from pathlib import Path
import time
import threading

import cv2
import numpy as np

from pi_link import PiLink, parse_task, pixel_offset, CommandRejected
from QRcode import open_camera, detect_qr_codes
from camera_calibration import FrameUndistorter
from optical_config import get_parameters
import main as square
import lab_diagnostic_main as lab_obstacle
from color_recognition_demo import ColorDetector
from circle_digit import CircleDigitRecognizer, Config
from dual_lane_detection import DualLaneDetector, LaneConfig


def load_config(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        config = json.load(stream)
    if config['obstacle']['near_mm'] <= 0:
        raise ValueError('near_mm 必须为正数')
    if config['obstacle'].get('color_space', 'LAB') not in ('LAB', 'HSV'):
        raise ValueError('obstacle.color_space 必须为 LAB 或 HSV')
    mapping = config['materials']['protocol_ids']
    if mapping is not None and (set(mapping) != {'A', 'B', 'C'}
                               or sorted(mapping.values()) != [1, 2, 3]):
        raise ValueError('protocol_ids 必须为 A/B/C 到 1/2/3 的一一映射，或 null')
    for zone in config['zones'].values():
        rect = zone['stop_window']
        if rect is not None and (len(rect) != 4 or not
                (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)):
            raise ValueError('stop_window 必须为归一化 [左,上,右,下] 或 null')
    return config


class Vision:
    def __init__(self, config):
        self.config = config
        self.undistorter = FrameUndistorter()
        self.colors = ColorDetector(config['materials']['min_area'])
        self.colors.lab_ranges = {k: (np.array(v[0], np.uint8), np.array(v[1], np.uint8))
                                  for k, v in config['materials']['lab'].items()}
        self.digits = None  # 扫码阶段不生成数字模板，缩短启动时间。
        self.lanes = DualLaneDetector(LaneConfig(**config['lane']))
        self.kernel = np.ones((3, 3), np.uint8)

    def obstacle(self, frame):
        cfg = self.config['obstacle']
        use_lab = cfg.get('color_space', 'LAB') == 'LAB'
        if use_lab:
            bounds = {}
            for name, prefix in [('Red', 'R'), ('Yellow', 'Y')]:
                low, high = cfg['lab'][name][0]
                for i, channel in enumerate(('L', 'a', 'b')):
                    bounds[f'{prefix} {channel}'] = (low[i], high[i])
            masks = lab_obstacle.get_lab_masks(frame, self.kernel, bounds)
        else:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            masks = {}
            for name, ranges in cfg['hsv'].items():
                mask = np.zeros(image.shape[:2], np.uint8)
                for low, high in ranges:
                    mask |= cv2.inRange(image, tuple(low), tuple(high))
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
                masks[name] = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        matrix = self.undistorter.matrix_for_size((frame.shape[1], frame.shape[0]))
        params = get_parameters({'focal_length_px': float(matrix[1, 1]),
                                 **cfg['optical']})
        found = []
        for name, mask in masks.items():
            if use_lab:
                result = lab_obstacle.detect_with_sides(mask)
                if result is None:
                    continue
                detection = result[0]
                # 使用LAB程序的完整测距与专用补偿；每帧独立，禁止复用旧结果。
                reading = lab_obstacle.measure(frame, name, result, params,
                                               deque(maxlen=1), deque(maxlen=1), deque(maxlen=1))
                cm = reading['final_now_cm']
            else:
                detection = square.largest_square(mask)
                if detection is None:
                    continue
                history = deque(maxlen=1)
                square.label_detection(frame, name, detection, params, history)
                cm = history[0] if history else None
            if cm is not None and cfg['camera_to_front_mm'] is not None:
                distance = round(cm * 10 - cfg['camera_to_front_mm'])
                if 0 <= distance <= 65535:
                    x, _ = pixel_offset(*detection.box.mean(axis=0), frame.shape[1], frame.shape[0])
                    found.append((1 if name == 'Red' else 2,
                                  distance <= cfg['near_mm'], distance, x))
        return min(found, key=lambda item: item[2]) if found else None

    def tray(self, frame, kind):
        points, values, confidence = [], [], 0
        if kind == 1:
            candidates = []
            for label, result in self.colors.detect(frame).items():
                for contour in result['contours']:
                    x, y, w, h = cv2.boundingRect(contour)
                    candidates.append((x + w / 2, y + h / 2, label))
            candidates.sort()
            # 多余目标/缺失目标时不猜料盘整体位置。
            if len(candidates) == 3 and {c[2] for c in candidates} == {'A', 'B', 'C'}:
                points = [(x, y) for x, y, _ in candidates]
                mapping = self.config['materials']['protocol_ids']
                values = [mapping[c[2]] for c in candidates] if mapping else []
                confidence = 100
        else:
            if self.digits is None:
                self.digits = CircleDigitRecognizer(Config(**self.config['digits']))
            # 三层同心环属于同一靶位，按中心聚合，避免一靶被计为多个目标。
            candidates = []
            for result in sorted(self.digits.detect_all(frame, all_targets=True),
                                 key=lambda r: r['confidence'], reverse=True):
                if any(np.linalg.norm(np.subtract(result['center'], c['center']))
                       < 0.3 * min(result['radius'], c['radius']) for c in candidates):
                    continue
                candidates.append(result)
            candidates.sort(key=lambda result: result['center'][0])
            if len(candidates) == 3 and {c['number'] for c in candidates} == {1, 2, 3}:
                points = [c['center'] for c in candidates]
                values = [c['number'] for c in candidates]
                confidence = round(min(c['confidence'] for c in candidates) * 100)
        center = tuple(np.mean(points, axis=0)) if points else None
        return values, center, confidence


class RaceController:
    def __init__(self, link, vision, config):
        self.link, self.vision, self.config = link, vision, config
        self.started = False
        self.next_due = {}
        self.warning_at = 0
        self.qr = cv2.QRCodeDetector()

    def status(self):
        with self.link.condition:
            if time.monotonic() - self.link.status_time >= 0.5:
                return None
            status = dict(self.link.status) if self.link.status else None
        if not status or status['emergency'] or not status['pi_online']:
            return None
        return status

    def current(self, request, captured_at, max_age=0.2):
        status = self.status()
        return (status and status['request'] == request
                and (max_age is None or 0 <= time.monotonic() - captured_at < max_age))

    def due(self, key, period):
        now = time.monotonic()
        if now < self.next_due.get(key, 0):
            return False
        self.next_due[key] = now + period
        return True

    def process(self, frame, captured_at):
        status = self.status()
        if status is None:
            return
        self.started |= bool(status['flags'] & 1)
        request = status['request']
        if request == 1 and not self.started:
            try:
                texts, _ = detect_qr_codes(self.qr, frame)
            except (cv2.error, UnicodeDecodeError):
                return
            for text in texts:
                try:
                    parse_task(text)
                except ValueError:
                    continue
                if self.current(1, captured_at, max_age=None):
                    # ACK 丢失时不盲目重复 START，由新 STATUS 判断任务是否已接收。
                    try:
                        self.link.start(text)
                        self.started = True
                    except (TimeoutError, CommandRejected) as exc:
                        self.link.log(str(exc))
                        self.started = True
                break
        elif request == 2:
            result = self.vision.obstacle(frame)
            if result and self.current(request, captured_at) and self.due('obstacle', 0.1):
                self.link.obstacle(*result)
        elif request in (3, 4):
            kind = request - 2
            values, center, confidence = self.vision.tray(frame, kind)
            if not self.current(request, captured_at):
                now = time.monotonic()
                if now - captured_at >= 0.2 and now - self.warning_at >= 5:
                    self.link.log(f'VISION request={request} 识别耗时超过200ms，丢弃旧帧；请调整识别配置')
                    self.warning_at = now
                return
            if self.link.bc_ready(kind):
                if len(values) == 3:
                    self.link.map(kind, values, captured_at=captured_at)
                dx, dy = pixel_offset(*center, frame.shape[1], frame.shape[0]) if center else (0, 0)
                self.link.target(kind, dx, dy, confidence if center else 0, captured_at=captured_at)
            elif center:
                rect = self.config['zones'][str(kind + 1)]['stop_window']
                x, y = center[0] / frame.shape[1], center[1] / frame.shape[0]
                if rect and rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3] and self.due('zone', 0.1):
                    self.link.zone(kind + 1, True)
        elif request == 5:
            # 固件自行循迹；接入双线检测用于预览，不猜未提供的 LANE 载荷。
            preview, _ = self.vision.lanes.process(frame)
            frame[:] = cv2.resize(preview, (frame.shape[1], frame.shape[0]))


class LatestCamera:
    """持续排空摄像头，只交付最新一帧；识别耗时不会积压图像。"""
    def __init__(self, camera):
        self.camera = camera
        self.condition = threading.Condition()
        self.stopping = threading.Event()
        self.latest = None
        self.error = None
        self.thread = threading.Thread(target=self.capture, name='vision-camera', daemon=True)
        self.thread.start()

    def capture(self):
        try:
            while not self.stopping.is_set():
                captured_at = time.monotonic()
                ok, frame = self.camera.read()
                if not ok or frame is None:
                    raise RuntimeError('摄像头读取失败')
                with self.condition:
                    self.latest = (captured_at, frame)
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def read(self):
        deadline = time.monotonic() + 3
        with self.condition:
            while self.latest is None:
                if self.error:
                    raise self.error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('摄像头3秒无新画面')
                self.condition.wait(remaining)
            if self.error:
                raise self.error
            result, self.latest = self.latest, None
            return result

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('race_config.json')))
    parser.add_argument('--camera', help='摄像头编号或 /dev/v4l/by-id/...')
    parser.add_argument('--port')
    parser.add_argument('--preview', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--log', help='可选 TX/RX 日志；只读系统请指向 /run 或可写分区')
    args = parser.parse_args()
    config = load_config(args.config)
    camera_id = args.camera if args.camera is not None else config['camera']
    if isinstance(camera_id, str) and camera_id.isdecimal():
        camera_id = int(camera_id)
    stream = open(args.log, 'a', encoding='utf-8', buffering=1) if args.log else None
    def logger(message):
        print(message, flush=True)
        if stream:
            stream.write(message + '\n')
    camera = None
    capture = None
    try:
        with PiLink(port=args.port or config['port'], logger=logger) as link:
            vision = Vision(config)
            for label, value in [('车头偏移', config['obstacle']['camera_to_front_mm']),
                                 ('物料编号映射', config['materials']['protocol_ids']),
                                 ('B 停车窗口', config['zones']['2']['stop_window']),
                                 ('C 停车窗口', config['zones']['3']['stop_window'])]:
                if value is None:
                    link.log(f'CONFIG 尚未标定：{label}；对应发送功能未启用')
            camera = open_camera(camera_id)
            width, height = config['frame_size']
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture = LatestCamera(camera)
            controller = RaceController(link, vision, config)
            while True:
                link.check()
                captured_at, frame = capture.read()
                frame = vision.undistorter.apply(frame)
                controller.process(frame, captured_at)
                if args.preview and not args.headless:
                    cv2.imshow('Race vision', frame)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if capture is not None:
            capture.close()
        if camera is not None:
            camera.release()
        if args.preview and not args.headless:
            cv2.destroyAllWindows()
        if stream:
            stream.close()


if __name__ == '__main__':
    main()
