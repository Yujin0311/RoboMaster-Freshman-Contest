"""树莓派 ↔ STM32 v2.2：二进制串口、心跳、就位握手和技评演示。

仅使用标准库实现协议；连接硬件时需要 pyserial。
"""

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
import re
import struct
import sys
import threading
import time


HEARTBEAT, START, STOP = 0x01, 0x02, 0x03
ZONE, OBSTACLE, MAP, TARGET, LANE = 0x10, 0x11, 0x12, 0x13, 0x14
CMD_MOVE, CMD_DIST, CMD_ACTION = 0x20, 0x21, 0x22
ACK, STATUS, DONE, EVENT = 0x81, 0x82, 0x83, 0x84
NAMES = {value: name for name, value in list(globals().items())
         if name.isupper() and isinstance(value, int)}
STATES = ['IDLE', 'LINE', 'AVOID', 'B-WORK', 'C-WORK', 'FINISH',
          'ABORT', 'LINETEST', 'CMD']
REQUESTS = ['NONE', 'QR', 'OBSTACLE', 'B_TRAY', 'C_RINGS', 'D_LANE', 'FINISH']
RESULTS = ['OK', 'BUSY', 'BAD_PARAM', 'BAD_STATE', 'NOT_IMPL', 'FAIL']


def crc8(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x07 if crc & 0x80 else 0)) & 0xFF
    return crc


def integer(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f'{name} 必须为 {low}..{high} 的整数')
    return value


def encode_frame(msg_type, seq, payload=b''):
    payload = bytes(payload)
    integer(msg_type, 0, 255, 'type')
    integer(seq, 0, 255, 'seq')
    if len(payload) > 24:
        raise ValueError('PAYLOAD 不能超过 24 字节')
    body = bytes([len(payload), msg_type, seq]) + payload
    return b'\xaa\x55' + body + bytes([crc8(body)])


@dataclass(frozen=True)
class Frame:
    msg_type: int
    seq: int
    payload: bytes


class FrameParser:
    """支持分包、粘包、噪声、CRC 错误后的重新同步。"""

    def __init__(self):
        self.buffer = bytearray()
        self.bad_crc = 0

    def feed(self, data):
        self.buffer.extend(data)
        frames = []
        while True:
            start = self.buffer.find(b'\xaa\x55')
            if start < 0:
                self.buffer[:] = b'\xaa' if self.buffer[-1:] == b'\xaa' else b''
                break
            del self.buffer[:start]
            if len(self.buffer) < 3:
                break
            length = self.buffer[2]
            if length > 24:
                del self.buffer[0]
                continue
            size = length + 6
            if len(self.buffer) < size:
                break
            packet = bytes(self.buffer[:size])
            if crc8(packet[2:-1]) != packet[-1]:
                self.bad_crc += 1
                del self.buffer[0]
                continue
            frames.append(Frame(packet[3], packet[4], packet[5:-1]))
            del self.buffer[:size]
        return frames


def name_at(names, index):
    return names[index] if index < len(names) else f'UNKNOWN({index})'


def decode_reply(frame):
    p = frame.payload
    if frame.msg_type == STATUS and len(p) == 8:
        state, zone, request, flags, last_seq, odom, batt = struct.unpack('<BBBBBhB', p)
        return dict(state=state, state_name=name_at(STATES, state), zone=zone,
                    request=request, request_name=name_at(REQUESTS, request),
                    flags=flags, pi_online=bool(flags & 8), emergency=bool(flags & 16),
                    last_seq=last_seq, odom_mm=odom, battery_v=batt / 10)
    if frame.msg_type in (ACK, DONE) and len(p) == 3:
        return dict(type=p[0], **({'ack_seq': p[1]} if frame.msg_type == ACK else {'arg': p[1]}),
                    result=p[2], result_name=name_at(RESULTS, p[2]))
    if frame.msg_type == EVENT and len(p) == 2:
        reply = dict(code=p[0], arg=p[1])
        if p[0] == 12:
            reply.update(event_name='DOCKED', zone=p[1])
        elif p[0] == 13:
            reply.update(event_name='ARM_STOWED')
        return reply
    return dict(raw=p.hex(' '), warning='未知消息或载荷长度不符')


def parse_task(text):
    text = text.strip()
    if not re.fullmatch(r'[123]{3}\+[123]{3}', text):
        raise ValueError('二维码任务格式必须为 123+321（每位只能为 1/2/3）')
    if any(set(part) != set('123') for part in text.split('+')):
        raise ValueError('二维码两段必须分别包含且仅包含一次 1、2、3')
    return bytes(int(c) for c in text if c != '+')


def pixel_offset(x, y, width, height):
    """沿用 v1：相对半幅宽/高的百分比 ×100，中心右/下为正。"""
    if not all(math.isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
        raise ValueError('坐标必须有限，画面尺寸必须为正')
    if not (0 <= x <= width and 0 <= y <= height):
        raise ValueError('目标中心必须在画面内')
    return round((x - width / 2) / (width / 2) * 10000), round((y - height / 2) / (height / 2) * 10000)


class CommandRejected(RuntimeError):
    """收到匹配 ACK，且电控明确拒绝指令。"""


class BCSession:
    """B/C 发送门控。所有方法由 PiLink.condition 保护；now 为单调时钟。

    不缓存或自动重发检测结果；每次发送都必须提供原图采集时间。
    MAP 目标 10Hz、TARGET 目标 25Hz；识别慢时不补发旧帧。
    """

    def __init__(self):
        self.zone = None
        self.docked_at = None
        self.status = None
        self.status_at = None
        self.next_due = {}

    def reset(self):
        self.zone = None
        self.docked_at = None
        self.next_due.clear()

    def on_status(self, status, now):
        if (self.status_at is not None and now - self.status_at >= 0.5
                and (self.docked_at is None or now - self.docked_at >= 0.5)):
            self.reset()  # 串口中断后，不能沿用旧的就位许可。
        self.status, self.status_at = status, now
        if self.zone is not None:
            kind = self.zone - 1
            if (status['request'] != kind + 2 or status['state'] != kind + 2
                    or not status['pi_online'] or status['emergency']):
                self.reset()

    def on_event(self, code, arg, now):
        if code == 12 and arg in (2, 3):
            if self.zone != arg:
                self.reset()
                self.zone, self.docked_at = arg, now
        elif code in (1, 5, 6, 7, 8, 11, 13):
            self.reset()

    def ready(self, kind, now):
        if self.status_at is None or now - self.status_at >= 0.5:
            # 新就位事件可能早于首条/恢复后的 STATUS；暂存事件但不放行。
            if self.docked_at is None or now - self.docked_at >= 0.5:
                self.reset()
            return False
        return (self.zone == kind + 1 and self.docked_at is not None
                and self.status['request'] == kind + 2
                and self.status['state'] == kind + 2
                and self.status['pi_online'] and not self.status['emergency'])

    def allows(self, msg_type, kind, captured_at, now):
        if not self.ready(kind, now):
            return False
        # 采集于就位前、处理太慢或未来时间戳的结果都不发；0.2s 为本机时效策略。
        if not self.docked_at <= captured_at <= now or now - captured_at > 0.2:
            return False
        return now >= self.next_due.get(msg_type, float('-inf'))

    def sent(self, msg_type, now):
        period = 0.1 if msg_type == MAP else 0.04
        due = self.next_due.get(msg_type)
        # 保持周期，错过的周期跳过；每次调用最多发一帧，不集中补发。
        self.next_due[msg_type] = (now + period if due is None else
                                  due + (math.floor((now - due) / period) + 1) * period)


class PiLink:
    def __init__(self, port='/dev/serial0', transport=None, logger=print):
        if transport is None:
            import serial
            # 先设 DTR/RTS，再打开端口；GPIO 串口不依赖这两个信号。
            transport = serial.Serial(port=None, baudrate=115200, bytesize=8,
                                      parity='N', stopbits=1, timeout=0.02,
                                      write_timeout=0.3, rtscts=False, dsrdtr=False)
            transport.dtr = False
            transport.rts = False
            transport.port = port
            transport.open()
        self.serial = transport
        self.logger = logger
        self.parser = FrameParser()
        self.seq = 0
        self.tx_lock = threading.Lock()
        self.condition = threading.Condition()
        self.status = None
        self.status_time = 0.0
        self.acks = {}
        self.done = deque(maxlen=32)
        self.events = deque(maxlen=32)
        self.bc = BCSession()
        self.error = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._io_loop, name='pi-uart', daemon=True)
        self.thread.start()

    def log(self, text):
        self.logger(f'{datetime.now().isoformat(timespec="milliseconds")} {text}')

    def check(self):
        if self.error is not None:
            raise ConnectionError(f'串口通信失败：{self.error}') from self.error
        if self.stopping.is_set():
            raise ConnectionError('串口已关闭')

    def send(self, msg_type, payload=b'', *, captured_at=None):
        with self.tx_lock:
            self.check()
            seq = self.seq
            packet = encode_frame(msg_type, seq, payload)
            with self.condition:
                now = time.monotonic()
                if msg_type in (MAP, TARGET):
                    if captured_at is None or not math.isfinite(captured_at):
                        raise ValueError('MAP/TARGET 必须提供原图采集时间 captured_at=time.monotonic()')
                    if not payload or payload[0] not in (1, 2):
                        raise ValueError('MAP/TARGET kind 必须为 1/2')
                    if not self.bc.allows(msg_type, payload[0], captured_at, now):
                        return None
                self.acks.pop((msg_type, seq), None)
                # 检查与写入使用同一把锁，避免收到暂停事件后仍写入已通过检查的结果。
                if self.serial.write(packet) != len(packet):
                    raise ConnectionError('串口未完整写入帧')
                self.seq = (seq + 1) & 0xFF
                if msg_type in (MAP, TARGET):
                    self.bc.sent(msg_type, now)
                elif msg_type in (START, STOP):
                    self.bc.reset()
            self.log(f'TX {NAMES.get(msg_type, hex(msg_type))} seq={seq} HEX={packet.hex(" ")}')
            return seq

    def command(self, msg_type, payload, timeout=1.5):
        seq = self.send(msg_type, payload)
        deadline = time.monotonic() + timeout
        with self.condition:
            while (msg_type, seq) not in self.acks:
                self.check()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'{NAMES.get(msg_type)} seq={seq} 未收到匹配 ACK；不自动重发运动指令')
                self.condition.wait(min(remaining, 0.1))
            reply = self.acks.pop((msg_type, seq))
        if reply['result'] != 0:
            raise CommandRejected(f'电控拒绝 {NAMES.get(msg_type)}：{reply["result_name"]}')
        return reply

    def _io_loop(self):
        heartbeat_at = 0.0
        try:
            while not self.stopping.is_set():
                now = time.monotonic()
                if now >= heartbeat_at:
                    self.send(HEARTBEAT, b'\x00')
                    heartbeat_at = now + 0.1
                data = self.serial.read(256)
                for frame in self.parser.feed(data):
                    reply = decode_reply(frame)
                    with self.condition:
                        if frame.msg_type == STATUS and len(frame.payload) == 8:
                            self.status, self.status_time = reply, time.monotonic()
                            self.bc.on_status(reply, self.status_time)
                        elif frame.msg_type == ACK and len(frame.payload) == 3:
                            self.acks[(reply['type'], reply['ack_seq'])] = reply
                            # 防止长期无人取回的 ACK 无限增长。
                            if len(self.acks) > 256:
                                del self.acks[next(iter(self.acks))]
                        elif frame.msg_type == DONE and len(frame.payload) == 3:
                            self.done.append(reply)
                        elif frame.msg_type == EVENT and len(frame.payload) == 2:
                            received_at = time.monotonic()
                            self.events.append(dict(reply, received_at=received_at))
                            self.bc.on_event(reply['code'], reply['arg'], received_at)
                        self.condition.notify_all()
                    self.log(f'RX {NAMES.get(frame.msg_type, hex(frame.msg_type))} seq={frame.seq} '
                             f'{reply} HEX={encode_frame(frame.msg_type, frame.seq, frame.payload).hex(" ")}')
        except Exception as exc:
            self.error = exc
            self.log(f'ERROR {exc}')
        finally:
            with self.condition:
                self.condition.notify_all()

    def wait_status(self, timeout=3.0, idle=False):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                self.check()
                if self.status and time.monotonic() - self.status_time < 0.5:
                    if not idle or (self.status['state'] in (0, 5, 6)
                                    and self.status['pi_online'] and not self.status['emergency']):
                        return dict(self.status)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('没有新鲜 STATUS / 电控未处于允许调试的空闲状态')
                self.condition.wait(min(remaining, 0.1))

    def start(self, qr_text):
        return self.command(START, parse_task(qr_text))

    def stop(self, reason=0):
        return self.command(STOP, bytes([integer(reason, 0, 255, 'reason')]))

    def move(self, vx=30, vy=0, w=0, duration_ms=1000):
        for name, value in [('vx', vx), ('vy', vy), ('w', w)]:
            integer(value, -300, 300, name)
        integer(duration_ms, 1, 3000, 'duration_ms')
        self.wait_status(idle=True)
        return self.command(CMD_MOVE, struct.pack('<hhhH', vx, vy, w, duration_ms))

    def zone(self, zone, near=True):
        return self.send(ZONE, bytes([integer(zone, 0, 5, 'zone'), integer(int(near), 0, 1, 'near')]))

    def obstacle(self, color, near, distance_mm=0, x=0):
        integer(color, 1, 2, 'color')
        integer(int(near), 0, 1, 'near')
        integer(distance_mm, 0, 65535, 'distance_mm')
        integer(x, -32768, 32767, 'x')
        return self.send(OBSTACLE, struct.pack('<BBHh', color, int(near), distance_mm, x))

    def bc_ready(self, kind):
        """可发送时为 True；没有 EVENT 12、状态过期或暂停时为 False。"""
        integer(kind, 1, 2, 'kind')
        self.check()
        with self.condition:
            return self.bc.ready(kind, time.monotonic())

    def map(self, kind, values, *, captured_at):
        """传入本帧采集时间；被门控或限频时返回 None，发出时返回 seq（可能为 0）。"""
        integer(kind, 1, 2, 'kind')
        values = list(values)
        if len(values) != 3:
            raise ValueError('MAP 需要从左到右的三个值')
        for value in values:
            integer(value, 1, 3, 'map value')
        return self.send(MAP, bytes([kind] + values), captured_at=captured_at)

    def target(self, kind, dx, dy, confidence, target_id=0xFF, *, captured_at):
        integer(kind, 1, 2, 'kind')
        if target_id not in (0, 1, 2, 0xFF):
            raise ValueError('target_id 必须为 0/1/2/255')
        integer(dx, -32768, 32767, 'dx')
        integer(dy, -32768, 32767, 'dy')
        integer(confidence, 0, 100, 'confidence')
        return self.send(TARGET, struct.pack('<BBhhB', kind, target_id, dx, dy, confidence),
                         captured_at=captured_at)

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=2)
        self.serial.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def qr_camera(link, camera_index, headless=False):
    # 延迟导入，纯串口联调不需要安装 OpenCV。
    import cv2
    from QRcode import open_camera, detect_qr_codes, draw_preview
    from camera_calibration import FrameUndistorter
    camera = open_camera(camera_index)
    try:
        undistorter = FrameUndistorter()
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, undistorter.image_size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, undistorter.image_size[1])
        detector = cv2.QRCodeDetector()
        sent = False
        last_decode_warning = float('-inf')
        link.log(f'VISION QR camera={camera_index} headless={headless}')
        while True:
            link.check()
            if sent and headless:
                # 无预览时，任务交付后继续心跳/收包，不再占用 CPU 解码二维码。
                time.sleep(0.1)
                continue
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('摄像头读取失败')
            frame = undistorter.apply(frame)
            try:
                texts, outlines = detect_qr_codes(detector, frame)
            except (cv2.error, UnicodeDecodeError) as exc:
                if time.monotonic() - last_decode_warning >= 5:
                    link.log(f'VISION QR 当前帧无法解码，继续扫描：{exc}')
                    last_decode_warning = time.monotonic()
                texts, outlines = [], []
            if not headless:
                draw_preview(frame, outlines, len(texts))
            if not sent:
                for text in texts:
                    try:
                        parse_task(text)
                    except ValueError:
                        continue
                    status = link.wait_status()
                    if status['flags'] & 1:
                        # 服务崩溃重启后，电控可能已收任务但 ACK 未送达。
                        # 用电控状态避免重复发送 START。
                        link.log('VISION 电控已收到任务，跳过重复 START，继续心跳/收包')
                        sent = True
                        break
                    link.log(f'VISION QR={text} -> START（将触发发车）')
                    link.start(text)
                    sent = True
                    break
            if not headless:
                cv2.putText(frame, 'TASK RECEIVED' if sent else 'UART: scanning task QR',
                            (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow('QR UART', frame)
                if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                    break
    finally:
        camera.release()
        if not headless:
            cv2.destroyAllWindows()


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['listen', 'demo', 'stop', 'start', 'qr'])
    parser.add_argument('--port', default='/dev/serial0')
    parser.add_argument('--log', help='额外保存终端 TX/RX 数据到 UTF-8 文件')
    parser.add_argument('--task', default='123+321')
    parser.add_argument('--camera', type=int, default=1)
    parser.add_argument('--headless', action='store_true', help='不创建摄像头预览窗口，适用于 SSH/开机自启')
    args = parser.parse_args()
    if args.mode == 'start':
        parse_task(args.task)
    file = open(args.log, 'a', encoding='utf-8', buffering=1) if args.log else None
    log_lock = threading.Lock()

    def logger(message):
        with log_lock:
            print(message, flush=True)
            if file:
                file.write(message + '\n')

    try:
        with PiLink(args.port, logger=logger) as link:
            link.log(f'OPEN {args.port} 115200 8N1; HEARTBEAT=10Hz')
            if args.mode == 'stop':
                link.stop()
            elif args.mode == 'demo':
                link.log('DEMO 请先将车架空，车轮离地；准备 CMD_MOVE vx=30 dur=1000ms')
                link.wait_status(idle=True)
                rejected = False
                try:
                    link.command(CMD_MOVE, struct.pack('<hhhH', 30, 0, 0, 1000))
                    link.log('DEMO CMD_MOVE ACK OK：电控已接受，实际转动请现场观察')
                    deadline = time.monotonic() + 1.3
                    while time.monotonic() < deadline:
                        link.check()
                        time.sleep(0.02)
                except CommandRejected:
                    # 若车在状态检查后进入自主运行、拒绝了运动指令，
                    # 不再发 STOP 去中断它的自主任务。
                    rejected = True
                    raise
                finally:
                    if not rejected:
                        link.stop()
                link.log('DEMO STOP ACK OK；请核对 OLED 接收显示及车轮运动')
            elif args.mode == 'start':
                link.wait_status()
                link.start(args.task)
                while True:
                    link.check()
                    time.sleep(0.1)
            elif args.mode == 'qr':
                qr_camera(link, args.camera, headless=args.headless)
            else:
                link.wait_status()
                while True:
                    link.check()
                    time.sleep(0.1)
    except KeyboardInterrupt:
        logger('退出：心跳已停止。比赛/二维码模式退出不会自动急停；需要停车时运行 stop。')
    except Exception as exc:
        logger(f'失败：{exc}')
        return 1
    finally:
        if file:
            file.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
