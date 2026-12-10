"""不连接实车的协议及收发验证：python -m unittest -v test_pi_link.py。"""

import queue
import io
import struct
import threading
import time
import unittest
from unittest.mock import patch

import pi_link

from pi_link import (ACK, CMD_MOVE, HEARTBEAT, OBSTACLE, START, STATUS, STOP,
                     EVENT, MAP, TARGET, BCSession, Frame, FrameParser, PiLink, crc8, decode_reply,
                     encode_frame, parse_task, pixel_offset)


class FakeSTM32:
    """仅模拟协议响应，不代表真实固件或电机。"""

    def __init__(self):
        self.rx = queue.Queue()
        self.sent = []
        self.lock = threading.Lock()
        self.result = 0
        self.reply_ack = True
        self.closed = False
        self.state = 0
        self.flags = 8
        self.request = 1

    def write(self, packet):
        frame = FrameParser().feed(packet)[0]
        with self.lock:
            self.sent.append((time.monotonic(), frame))
        if frame.msg_type == HEARTBEAT:
            self.rx.put(encode_frame(STATUS, 0, struct.pack('<BBBBBhB', self.state, 0, self.request, self.flags, frame.seq, -123, 120)))
        elif frame.msg_type in (START, STOP, CMD_MOVE) and self.reply_ack:
            # 先送一个序号不符的 ACK，确保程序确实匹配 type+seq。
            self.rx.put(encode_frame(ACK, 1, bytes([frame.msg_type, (frame.seq + 1) & 255, 5])))
            self.rx.put(encode_frame(ACK, 2, bytes([frame.msg_type, frame.seq, self.result])))
        return len(packet)

    def read(self, _size):
        try:
            return self.rx.get(timeout=0.01)
        except queue.Empty:
            return b''

    def close(self):
        self.closed = True


class ProtocolTests(unittest.TestCase):
    def test_crc_known_check_value_and_golden_heartbeat(self):
        self.assertEqual(crc8(b'123456789'), 0xF4)
        self.assertEqual(encode_frame(HEARTBEAT, 0, b'\0').hex(), 'aa55010100007d')

    def test_fragment_noise_crc_and_resync(self):
        good = encode_frame(START, 255, parse_task('123+321'))
        bad = bytearray(good)
        bad[-1] ^= 1
        parser = FrameParser()
        result = []
        for byte in b'noise\xaa\x01\xff\xaa\x55\xff' + bad + good + good:
            result.extend(parser.feed(bytes([byte])))
        self.assertEqual(result, [Frame(START, 255, bytes([1, 2, 3, 3, 2, 1]))] * 2)
        self.assertEqual(parser.bad_crc, 1)

    def test_header_inside_payload_and_packet_batch(self):
        packet = encode_frame(0x30, 9, b'\xaa\x55\xaa\x01\xff')
        self.assertEqual(len(FrameParser().feed(packet * 3)), 3)

    def test_payload_length_and_task_validation(self):
        with self.assertRaises(ValueError):
            encode_frame(1, 0, bytes(25))
        self.assertEqual(parse_task(' 123+321\n'), bytes([1, 2, 3, 3, 2, 1]))
        for text in ['123321', '123+324', 'hello123+321', '123+321+123']:
            with self.assertRaises(ValueError):
                parse_task(text)

    def test_coordinate_units(self):
        self.assertEqual(pixel_offset(960, 540, 1920, 1080), (0, 0))
        self.assertEqual(pixel_offset(1440, 270, 1920, 1080), (5000, -5000))
        # v1 第 4.3 节给出的明确坐标例子，v2.1 声明沿用此约定。
        self.assertEqual(pixel_offset(480, 240, 640, 480), (5000, 0))
        self.assertEqual(pixel_offset(0, 0, 640, 480), (-10000, -10000))
        self.assertEqual(pixel_offset(640, 480, 640, 480), (10000, 10000))
        with self.assertRaises(ValueError):
            pixel_offset(0, 0, 0, 1080)

    def test_status_signed_odom_and_battery(self):
        reply = decode_reply(Frame(STATUS, 0, struct.pack('<BBBBBhB', 8, 2, 3, 8, 255, -450, 123)))
        self.assertEqual(reply['odom_mm'], -450)
        self.assertEqual(reply['battery_v'], 12.3)
        self.assertEqual(reply['request_name'], 'B_TRAY')
        self.assertTrue(reply['pi_online'])
        self.assertIn('warning', decode_reply(Frame(STATUS, 0, b'\0')))

    def test_docked_and_stowed_event_labels(self):
        self.assertEqual(decode_reply(Frame(EVENT, 0, bytes([12, 2])))['zone'], 2)
        self.assertEqual(decode_reply(Frame(EVENT, 1, bytes([13, 0])))['event_name'], 'ARM_STOWED')


class BCSessionTests(unittest.TestCase):
    @staticmethod
    def status(kind=1, request=None, state=None, flags=8):
        return dict(request=kind + 2 if request is None else request,
                    state=kind + 2 if state is None else state,
                    pi_online=bool(flags & 8), emergency=bool(flags & 16))

    def session(self, kind=1):
        session = BCSession()
        session.on_status(self.status(kind), 10.0)
        session.on_event(12, kind + 1, 10.01)
        return session

    def test_request_alone_does_not_authorize(self):
        session = BCSession()
        session.on_status(self.status(), 10.0)
        self.assertFalse(session.allows(MAP, 1, 10.1, 10.1))

    def test_both_event_status_orders(self):
        for event_first in (True, False):
            with self.subTest(event_first=event_first):
                session = BCSession()
                if event_first:
                    session.on_status(self.status(request=0), 9.9)
                    session.on_event(12, 2, 10.0)
                    self.assertFalse(session.ready(1, 10.01))
                    session.on_status(self.status(), 10.02)
                else:
                    session.on_status(self.status(), 10.0)
                    session.on_event(12, 2, 10.02)
                self.assertTrue(session.allows(MAP, 1, 10.03, 10.04))

    def test_event_before_first_or_recovered_status_is_retained(self):
        for previous_status in (None, 9.0):
            session = BCSession()
            if previous_status is not None:
                session.on_status(self.status(request=0), previous_status)
            session.on_event(12, 2, 10.0)
            self.assertFalse(session.ready(1, 10.01))
            session.on_status(self.status(), 10.02)
            self.assertTrue(session.allows(MAP, 1, 10.03, 10.04))

    def test_reject_pre_dock_expired_and_future_samples(self):
        session = self.session()
        for sample in (9.9, 10.005, 10.31):
            self.assertFalse(session.allows(TARGET, 1, sample, 10.3))
        self.assertTrue(session.allows(TARGET, 1, 10.29, 10.3))

    def test_zone_match_and_switch(self):
        session = self.session()
        self.assertFalse(session.allows(MAP, 2, 10.02, 10.03))
        session.on_status(self.status(2), 10.04)
        self.assertFalse(session.ready(2, 10.05))
        session.on_event(12, 3, 10.06)
        self.assertTrue(session.allows(TARGET, 2, 10.07, 10.08))
        self.assertFalse(session.ready(1, 10.08))

    def test_pause_state_offline_and_emergency_revoke_dock(self):
        for status in (self.status(request=0), self.status(state=1),
                       self.status(flags=0), self.status(flags=24)):
            with self.subTest(status=status):
                session = self.session()
                session.on_status(status, 10.03)
                session.on_status(self.status(), 10.04)
                self.assertFalse(session.ready(1, 10.05))
                session.on_event(12, 2, 10.06)
                self.assertTrue(session.ready(1, 10.07))

    def test_stale_status_and_reconnect_need_new_event(self):
        session = self.session()
        self.assertFalse(session.ready(1, 10.6))
        session.on_status(self.status(), 10.61)
        self.assertFalse(session.ready(1, 10.62))
        # 即使算法没调用 ready()，恢复的 STATUS 也不能延续旧许可。
        session = self.session()
        session.on_status(self.status(), 10.6)
        self.assertFalse(session.ready(1, 10.61))

    def test_completion_and_abort_revoke(self):
        for code in (1, 5, 6, 7, 8, 11, 13):
            session = self.session()
            session.on_event(code, 0, 10.02)
            self.assertFalse(session.ready(1, 10.03))

    def test_invalid_and_duplicate_docked_events(self):
        session = self.session()
        session.on_event(12, 9, 10.02)
        session.on_event(12, 2, 10.03)
        self.assertEqual(session.docked_at, 10.01)
        self.assertTrue(session.ready(1, 10.04))

    def test_map_target_rates_independent_and_no_catchup(self):
        session = self.session()
        counts = {MAP: 0, TARGET: 0}
        for index in range(100):
            now = 10.02 + index / 100
            session.on_status(self.status(), now)
            for msg_type in counts:
                if session.allows(msg_type, 1, now, now):
                    counts[msg_type] += 1
                    session.sent(msg_type, now)
                    self.assertFalse(session.allows(msg_type, 1, now, now))
        self.assertTrue(9 <= counts[MAP] <= 11, counts)
        self.assertTrue(24 <= counts[TARGET] <= 26, counts)
        session.on_status(self.status(), 11.2)
        self.assertTrue(session.allows(TARGET, 1, 11.2, 11.2))
        session.sent(TARGET, 11.2)
        self.assertFalse(session.allows(TARGET, 1, 11.2, 11.2))

    def test_camera_30hz_can_send_target_at_25hz_average(self):
        session = self.session()
        count = 0
        for index in range(60):
            now = 10.02 + index / 30
            session.on_status(self.status(), now)
            if session.allows(TARGET, 1, now, now):
                count += 1
                session.sent(TARGET, now)
        self.assertTrue(49 <= count <= 51, count)


class LinkTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeSTM32()
        self.logs = []
        self.link = PiLink(transport=self.fake, logger=self.logs.append)

    def tearDown(self):
        self.link.close()

    def dock(self, kind):
        self.fake.state = self.fake.request = kind + 2
        status = struct.pack('<BBBBBhB', kind + 2, kind + 1, kind + 2, 8, 0, 0, 120)
        self.fake.rx.put(encode_frame(STATUS, 10, status))
        self.fake.rx.put(encode_frame(EVENT, 11, bytes([12, kind + 1])))
        with self.link.condition:
            self.assertTrue(self.link.condition.wait_for(lambda: self.link.bc_ready(kind), timeout=1))

    def test_heartbeat_status_motion_ack_and_stop(self):
        self.assertEqual(self.link.wait_status()['state_name'], 'IDLE')
        self.link.move()
        time.sleep(0.35)
        self.link.stop()
        moves = [f for _, f in self.fake.sent if f.msg_type == CMD_MOVE]
        self.assertEqual(struct.unpack('<hhhH', moves[0].payload), (30, 0, 0, 1000))
        heartbeats = [stamp for stamp, f in self.fake.sent if f.msg_type == HEARTBEAT]
        self.assertGreaterEqual(len(heartbeats), 3)
        self.assertLess(max(b-a for a, b in zip(heartbeats, heartbeats[1:])), 0.25)
        self.assertTrue(any('RX ACK' in text for text in self.logs))
        self.assertTrue(any('HEX=' in text for text in self.logs))

    def test_rejected_and_timeout_commands_not_retried(self):
        self.fake.result = 3
        with self.assertRaisesRegex(RuntimeError, 'BAD_STATE'):
            self.link.start('123+321')
        self.fake.reply_ack = False
        with self.assertRaises(TimeoutError):
            self.link.command(STOP, b'\0', timeout=0.08)
        stops = [f for _, f in self.fake.sent if f.msg_type == STOP]
        self.assertEqual(len(stops), 1)

    def test_invalid_motion_not_sent(self):
        for values in [(301, 0, 0, 1000), (0, 0, 0, 0), (0, 0, 0, 3001)]:
            with self.assertRaises(ValueError):
                self.link.move(*values)
        self.assertFalse(any(f.msg_type == CMD_MOVE for _, f in self.fake.sent))

    def test_preflight_blocks_running_offline_and_emergency(self):
        for state, flags in [(1, 8), (0, 0), (0, 24)]:
            self.fake.state, self.fake.flags = state, flags
            # 等待下一次心跳带回当前模拟状态。
            with self.link.condition:
                self.link.status_time = 0
            with self.assertRaises(TimeoutError):
                self.link.wait_status(timeout=0.15, idle=True)
        self.assertFalse(any(f.msg_type == CMD_MOVE for _, f in self.fake.sent))

    def test_obstacle_map_target_bytes(self):
        self.link.obstacle(1, True, 230, -2500)
        self.dock(1)
        self.link.map(1, [3, 1, 2], captured_at=time.monotonic())
        self.dock(2)
        self.link.target(2, -125, 300, 90, captured_at=time.monotonic())
        frames = {f.msg_type: f for _, f in self.fake.sent}
        self.assertEqual(frames[OBSTACLE].payload, struct.pack('<BBHh', 1, 1, 230, -2500))
        self.assertEqual(frames[0x12].payload, bytes([1, 3, 1, 2]))
        self.assertEqual(frames[0x13].payload, struct.pack('<BBhhB', 2, 255, -125, 300, 90))

    def test_bc_api_blocks_old_unmatched_and_rapid_results(self):
        old_sample = time.monotonic()
        self.assertIsNone(self.link.map(1, [1, 2, 3], captured_at=old_sample))
        self.dock(1)
        self.assertIsNone(self.link.map(1, [1, 2, 3], captured_at=old_sample))
        self.assertIsNone(self.link.map(2, [1, 2, 3], captured_at=time.monotonic()))
        self.assertIsNotNone(self.link.map(1, [1, 2, 3], captured_at=time.monotonic()))
        self.assertIsNone(self.link.map(1, [1, 2, 3], captured_at=time.monotonic()))
        self.assertIsNotNone(self.link.target(1, 0, 0, 90, captured_at=time.monotonic()))
        self.assertIsNone(self.link.target(1, 0, 0, 90, captured_at=time.monotonic()))
        self.assertEqual(len([f for _, f in self.fake.sent if f.msg_type in (MAP, TARGET)]), 2)

    def test_bc_raw_send_cannot_bypass_required_capture_time(self):
        with self.assertRaises(ValueError):
            self.link.send(MAP, bytes([1, 1, 2, 3]))
        with self.assertRaises(ValueError):
            self.link.send(MAP, bytes([1, 1, 2, 3]), captured_at=float('nan'))

    def test_stop_clears_bc_permission(self):
        self.dock(1)
        self.link.stop()
        self.assertFalse(self.link.bc_ready(1))

    def test_received_pause_and_stow_are_saved_and_block_transmission(self):
        self.dock(1)
        self.fake.request = 0
        paused = struct.pack('<BBBBBhB', 3, 2, 0, 8, 0, 0, 120)
        self.fake.rx.put(encode_frame(STATUS, 12, paused))
        with self.link.condition:
            self.assertTrue(self.link.condition.wait_for(lambda: self.link.status['request'] == 0, timeout=1))
        self.assertIsNone(self.link.target(1, 0, 0, 90, captured_at=time.monotonic()))
        self.fake.rx.put(encode_frame(EVENT, 13, bytes([13, 0])))
        with self.link.condition:
            self.assertTrue(self.link.condition.wait_for(
                lambda: any(event.get('event_name') == 'ARM_STOWED' for event in self.link.events), timeout=1))

    def test_sequence_wrap_and_close(self):
        with self.link.tx_lock:
            self.link.seq = 255
        self.assertEqual(self.link.send(OBSTACLE, bytes(6)), 255)
        self.assertEqual(self.link.send(OBSTACLE, bytes(6)), 0)
        self.link.close()
        self.assertFalse(self.link.thread.is_alive())
        self.assertTrue(self.fake.closed)


class DemoTests(unittest.TestCase):
    def run_demo(self, result):
        fake = FakeSTM32()
        fake.result = result
        output = io.StringIO()
        with patch.object(pi_link, 'PiLink', side_effect=lambda port, logger: PiLink(transport=fake, logger=logger)), \
                patch('sys.argv', ['pi_link.py', 'demo']), patch('sys.stdout', output):
            code = pi_link.main()
        return code, [f.msg_type for _, f in fake.sent], output.getvalue()

    def test_cli_demo_motion_and_stop(self):
        code, types, output = self.run_demo(0)
        self.assertEqual(code, 0)
        self.assertEqual(types.count(CMD_MOVE), 1)
        self.assertEqual(types.count(STOP), 1)
        self.assertIn('STOP ACK OK', output)

    def test_cli_demo_rejected_motion_does_not_stop_autonomous_car(self):
        code, types, output = self.run_demo(3)
        self.assertEqual(code, 1)
        self.assertEqual(types.count(CMD_MOVE), 1)
        self.assertNotIn(STOP, types)
        self.assertIn('BAD_STATE', output)


if __name__ == '__main__':
    unittest.main()
