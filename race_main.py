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
from apriltag_zone import TagDetector, zone_reached

# STATUS.flags：bit0 已收到任务；bit5 正在对准单个目标；bit6 机械臂在前视姿态，用前置摄像头
FLAG_TASK, FLAG_ALIGN_ONE, FLAG_FRONT = 0x01, 0x20, 0x40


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
    config['obstacle'].setdefault('x_max', None)
    config.setdefault('front_camera', None)          # null = 只有朝下摄像头，忽略 bit6
    config.setdefault('front_frame_size', [640, 480])
    config.setdefault('front_focal_px', None)        # 前置摄像头焦距（像素），A 区测距用；null = 粗略估算
    tag_cfg = config.setdefault('apriltag', None)
    if tag_cfg is not None:
        tag_cfg.setdefault('family', 'tag36h11')
        tag_cfg.setdefault('lead', 0.02)
        for key, zone in tag_cfg['zones'].items():
            if key not in ('2', '3'):
                raise ValueError('apriltag.zones 只能是 "2"（B 区）或 "3"（C 区）')
            zone.setdefault('stop_y', None)
            zone.setdefault('x_range', [0.0, 1.0])
            if zone['stop_y'] is not None and not 0 < zone['stop_y'] < 1:
                raise ValueError('apriltag stop_y 必须是 0~1 的归一化坐标或 null')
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
        tag_cfg = config.get('apriltag')
        self.tags = TagDetector(tag_cfg['family']) if tag_cfg else None

    def obstacle(self, frame, focal_px=None):
        """focal_px：这一帧摄像头的焦距（像素）。None = 用朝下摄像头标定按尺寸换算。"""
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
        if focal_px is None:
            try:
                focal_px = float(self.undistorter.matrix_for_size((frame.shape[1], frame.shape[0]))[1, 1])
            except ValueError:
                # 宽高比和标定不同（如前置 640x480）：按宽度粗略缩放，测距只作参考，请在配置里填 front_focal_px
                focal_px = float(self.undistorter.matrix[0, 0]) * frame.shape[1] / self.undistorter.image_size[0]
        params = get_parameters({'focal_length_px': focal_px, **cfg['optical']})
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
                    # 推到路边的方块仍在画面里且离得近，只报赛道正前方的。
                    if cfg['x_max'] is not None and abs(x) > cfg['x_max']:
                        continue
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

    def single(self, frame, kind):
        """抓 / 放前单目标对准：离画面中心最近的一个物料（kind 1）或圆环（kind 2）。
        画面中心就是夹爪中心。返回 (像素 x, 像素 y, 置信度) 或 None。"""
        h, w = frame.shape[:2]
        points = []
        if kind == 1:
            for result in self.colors.detect(frame).values():
                for contour in result['contours']:
                    x, y, cw, ch = cv2.boundingRect(contour)
                    points.append((x + cw / 2, y + ch / 2, 100))
        else:
            if self.digits is None:
                self.digits = CircleDigitRecognizer(Config(**self.config['digits']))
            for result in self.digits.detect_all(frame, all_targets=True):
                points.append((*result['center'], round(result['confidence'] * 100)))
            if not points:
                # 夹着物料时数字常被挡住，只用圆环几何；置信度给 70（固件 <60 当没看到）。
                for geometry in self.digits.ring_geometries(frame):
                    points.append((*geometry['center'], 70))
        if not points:
            return None
        return min(points, key=lambda p: (p[0] - w / 2) ** 2 + (p[1] - h / 2) ** 2)

    def zone_tags(self, frame):
        return self.tags.detect(frame) if self.tags is not None and self.tags.available else {}


class RaceController:
    def __init__(self, link, vision, config):
        self.link, self.vision, self.config = link, vision, config
        self.started = False
        self.start_sent_at = float('-inf')
        self.frame_front = False      # 正在处理的这一帧来自前置摄像头
        self.qr_toggle = False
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
                and (request == 1 or self.camera_matches(status))
                and (max_age is None or 0 <= time.monotonic() - captured_at < max_age))

    def camera_matches(self, status):
        """识别期间机械臂升降、换了摄像头：这一帧的坐标系已不对，结果作废。"""
        if self.config.get('front_camera') is None:
            return True
        return bool(status['flags'] & FLAG_FRONT) == self.frame_front

    def use_front(self):
        """下一帧取哪个摄像头：按 STATUS.flags bit6；扫码时两个轮流看。"""
        if self.config.get('front_camera') is None:
            return False
        status = self.status()
        if status is None:
            return False
        if status['request'] == 1:
            self.qr_toggle = not self.qr_toggle
            return self.qr_toggle
        return bool(status['flags'] & FLAG_FRONT)

    def due(self, key, period):
        now = time.monotonic()
        if now < self.next_due.get(key, 0):
            return False
        self.next_due[key] = now + period
        return True

    def process(self, frame, captured_at, front=False):
        self.frame_front = front
        status = self.status()
        if status is None:
            return
        if status['request'] != 1 and not self.camera_matches(status):
            return
        self.started |= bool(status['flags'] & FLAG_TASK)
        request = status['request']
        if (request == 1 and self.started and not status['flags'] & FLAG_TASK
                and time.monotonic() - self.start_sent_at > 1.5):
            # 台架 VT1 会清掉任务（flags bit0 回 0），允许扫下一张；
            # 刚发 START 后 1.5s 内 STATUS 可能还没更新，不复位，避免重复 START。
            self.started = False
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
                        self.start_sent_at = time.monotonic()
                        self.link.start(text)
                        self.started = True
                    except (TimeoutError, CommandRejected) as exc:
                        self.link.log(str(exc))
                        self.started = True
                break
        elif request == 2:
            result = self.vision.obstacle(
                frame, self.config.get('front_focal_px') if self.frame_front else None)
            if result and self.current(request, captured_at) and self.due('obstacle', 0.1):
                self.link.obstacle(*result)
        elif request in (3, 4):
            self.process_tray(frame, captured_at, request, status)
        elif request == 5:
            # 固件自行循迹；接入双线检测用于预览，不猜未提供的 LANE 载荷。
            preview, _ = self.vision.lanes.process(frame)
            frame[:] = cv2.resize(preview, (frame.shape[1], frame.shape[0]))


    def stale(self, request, captured_at):
        if self.current(request, captured_at):
            return False
        now = time.monotonic()
        if now - captured_at >= 0.2 and now - self.warning_at >= 5:
            self.link.log(f'VISION request={request} 识别耗时超过200ms，丢弃旧帧；请调整识别配置')
            self.warning_at = now
        return True

    def tag_zone(self, kind):
        """该区用 AprilTag 停车且已标定时返回其配置，否则 None（退回料盘停车窗口）。"""
        tag_cfg = self.config.get('apriltag')
        zone = tag_cfg['zones'].get(str(kind + 1)) if tag_cfg else None
        if (zone is None or zone['stop_y'] is None or self.vision.tags is None
                or not self.vision.tags.available):
            return None
        return zone

    def process_tray(self, frame, captured_at, request, status):
        kind = request - 2
        height, width = frame.shape[:2]
        if self.link.bc_ready(kind):
            if status['flags'] & FLAG_ALIGN_ONE:
                found = self.vision.single(frame, kind)
                if self.stale(request, captured_at):
                    return
                if found is None:
                    self.link.target(kind, 0, 0, 0, target_id=0, captured_at=captured_at)
                else:
                    dx, dy = pixel_offset(found[0], found[1], width, height)
                    self.link.target(kind, dx, dy, found[2], target_id=0, captured_at=captured_at)
                return
            values, center, confidence = self.vision.tray(frame, kind)
            if self.stale(request, captured_at):
                return
            if len(values) == 3:
                self.link.map(kind, values, captured_at=captured_at)
            dx, dy = pixel_offset(*center, width, height) if center else (0, 0)
            self.link.target(kind, dx, dy, confidence if center else 0, captured_at=captured_at)
            return
        zone = self.tag_zone(kind)
        if zone is not None:
            tags = self.vision.zone_tags(frame)
            if self.stale(request, captured_at):
                return
            if (zone_reached(tags, zone, width, height, self.config['apriltag']['lead'])
                    and self.due('zone', 0.1)):
                self.link.zone(kind + 1, True)
            return
        values, center, confidence = self.vision.tray(frame, kind)
        if self.stale(request, captured_at) or center is None:
            return
        rect = self.config['zones'][str(kind + 1)]['stop_window']
        x, y = center[0] / width, center[1] / height
        if rect and rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3] and self.due('zone', 0.1):
            self.link.zone(kind + 1, True)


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
    parser.add_argument('--camera', help='朝下摄像头编号或 /dev/v4l/by-path/...')
    parser.add_argument('--front-camera', help='前置摄像头编号或 /dev/v4l/by-path/...（覆盖配置 front_camera）')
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
    front_camera = None
    front_capture = None
    try:
        with PiLink(port=args.port or config['port'], logger=logger) as link:
            vision = Vision(config)
            for label, value in [('车头偏移', config['obstacle']['camera_to_front_mm']),
                                 ('物料编号映射', config['materials']['protocol_ids']),
                                 ('B 停车窗口', config['zones']['2']['stop_window']),
                                 ('C 停车窗口', config['zones']['3']['stop_window'])]:
                if value is None:
                    link.log(f'CONFIG 尚未标定：{label}；对应发送功能未启用')
            if vision.tags is not None:
                if not vision.tags.available:
                    link.log(f'APRILTAG 不可用：{vision.tags.error}；B/C 停车改用料盘停车窗口')
                for zone_id, zone in config['apriltag']['zones'].items():
                    if zone['stop_y'] is None:
                        link.log(f'CONFIG 尚未标定：区{zone_id} AprilTag stop_y（python3 calib_zone.py --zone {zone_id}）')
            camera = open_camera(camera_id)
            width, height = config['frame_size']
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            capture = LatestCamera(camera)
            front_id = args.front_camera if args.front_camera is not None else config['front_camera']
            if args.front_camera is not None:
                config['front_camera'] = front_id
            if front_id is not None:
                if isinstance(front_id, str) and front_id.isdecimal():
                    front_id = int(front_id)
                front_camera = open_camera(front_id)
                fw, fh = config['front_frame_size']
                front_camera.set(cv2.CAP_PROP_FRAME_WIDTH, fw)
                front_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, fh)
                front_camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                front_capture = LatestCamera(front_camera)
                link.log(f'CAMERA 前置摄像头 {front_id}，STATUS.flags bit6 时使用')
            controller = RaceController(link, vision, config)
            while True:
                link.check()
                front = front_capture is not None and controller.use_front()
                if front:
                    captured_at, frame = front_capture.read()   # 前置摄像头没有标定文件，不去畸变
                else:
                    captured_at, frame = capture.read()
                    frame = vision.undistorter.apply(frame)
                controller.process(frame, captured_at, front)
                if args.preview and not args.headless:
                    for tag_id, (x, y, side) in vision.zone_tags(frame).items():
                        cv2.circle(frame, (round(x), round(y)), max(4, round(side / 2)), (0, 255, 255), 2)
                        cv2.putText(frame, 'tag%d y=%.3f' % (tag_id, y / frame.shape[0]),
                                    (round(x) + 8, round(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    h, w = frame.shape[:2]
                    cv2.drawMarker(frame, (w // 2, h // 2), (0, 0, 255), cv2.MARKER_CROSS, 40, 2)
                    cv2.putText(frame, 'FRONT' if front else 'DOWN', (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    cv2.imshow('Race vision', frame)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        for cap in (capture, front_capture):
            if cap is not None:
                cap.close()
        for cam in (camera, front_camera):
            if cam is not None:
                cam.release()
        if args.preview and not args.headless:
            cv2.destroyAllWindows()
        if stream:
            stream.close()


if __name__ == '__main__':
    main()
