# -*- coding: utf-8 -*-
"""
功能：
    调用摄像头实时识别二维码，将完整文本输出到终端。
    在预览画面中绘制二维码矩形框。
    同一文本在冷却时间内不会重复输出。
    在预览窗口中按 q 键退出。

依赖：
    Python 3.9+
    opencv-python

安装：
    python -m pip install --upgrade opencv-python

运行：
    python qr_scanner.py
    python qr_scanner.py --camera 1 --cooldown 10

仅输出到终端，不创建文件，也不调用打印机。
"""

import argparse
import math
import os
import platform
import re
import sys
import time

import cv2

from camera_calibration import FrameUndistorter


def configure_console():
    """尽可能让终端正常显示中文等 Unicode 字符。"""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(
                encoding="utf-8", errors="backslashreplace"
            )
        except (OSError, ValueError):
            pass


def resolve_camera(index):
    """'0' -> 0；/dev/v4l/by-path/... 这类软链接解析成 /dev/videoN 的编号 N。
    OpenCV 用文件名打开时会先试 FFMPEG/GStreamer，按编号打开才走 V4L2。"""
    if isinstance(index, str):
        if index.isdecimal():
            return int(index)
        match = re.fullmatch(r'/dev/video(\d+)', os.path.realpath(index))
        if match:
            return int(match.group(1))
    return index


def open_camera(index):
    """打开指定摄像头，Windows 下提供备用后端。"""
    index = resolve_camera(index)
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    camera = cv2.VideoCapture(index, backend)
    if camera.isOpened():
        return camera

    camera.release()

    if platform.system() == "Windows":
        camera = cv2.VideoCapture(index)
        if camera.isOpened():
            return camera
        camera.release()

    raise RuntimeError(
        f"无法打开摄像头 {index}。"
        "请检查摄像头连接、系统权限以及是否被其他程序占用，"
        "也可以尝试 --camera 1。"
    )


def detect_qr_codes(detector, frame):
    """
    使用 OpenCV 内置 QRCodeDetector 检测、解码二维码。

    返回：
        texts：成功识别的文本列表
        outlines：检测到的二维码角点列表
    """
    texts = []
    outlines = []

    # 优先尝试同时识别多个二维码。
    if hasattr(detector, "detectAndDecodeMulti"):
        try:
            _, decoded, points, _ = detector.detectAndDecodeMulti(frame)

            if points is not None:
                outlines.extend(points)

            if decoded is not None:
                texts.extend(text for text in decoded if text != "")
        except cv2.error:
            # 多码识别失败时，继续尝试单码识别。
            pass

    if not texts:
        text, points, _ = detector.detectAndDecode(frame)

        if text != "":
            texts.append(text)

        if points is not None and not outlines:
            outlines.extend(points.reshape(-1, 4, 2))

    # 同一帧内相同文本只保留一次。
    return list(dict.fromkeys(texts)), outlines


def draw_preview(frame, outlines, decoded_count):
    """绘制二维码矩形框和扫描状态。"""
    for outline in outlines:
        points = outline.reshape(-1, 2).astype("float32")
        x, y, width, height = cv2.boundingRect(points)

        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2,
        )

    # OpenCV 内置字体不支持中文，画面提示使用英文。
    status = (
        f"Decoded: {decoded_count}"
        if decoded_count
        else "Scanning... No readable QR code"
    )

    cv2.putText(
        frame,
        status,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        "Press q to quit",
        (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )


def output_texts(texts, last_output, cooldown, now):
    """输出完整二维码文本，并更新冷却记录。"""
    expired = [
        text
        for text, timestamp in last_output.items()
        if now - timestamp >= cooldown
    ]
    for text in expired:
        del last_output[text]

    for text in texts:
        if text in last_output:
            continue

        print("\n========== 二维码内容开始 ==========", flush=True)
        print(text, flush=True)
        print("========== 二维码内容结束 ==========\n", flush=True)

        last_output[text] = now


def run(camera_index, cooldown):
    """持续采集、识别和预览，退出时释放资源。"""
    camera = None
    window_name = "QR Scanner"
    last_output = {}
    last_warning = float("-inf")

    try:
        undistorter = FrameUndistorter()
        camera = open_camera(camera_index)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, undistorter.image_size[0])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, undistorter.image_size[1])
        detector = cv2.QRCodeDetector()

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        print(f"[启动] 摄像头 {camera_index} 已打开。", flush=True)
        print(
            f"[提示] 相同内容输出冷却时间：{cooldown:g} 秒。"
            "无二维码时持续扫描，请在预览窗口中按 q 退出。",
            flush=True,
        )

        read_failures = 0

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                read_failures += 1

                if read_failures == 1:
                    print("[提示] 画面读取失败，正在重试……", flush=True)

                if read_failures >= 30:
                    raise RuntimeError(
                        "连续无法读取摄像头画面，请检查设备连接。"
                    )

                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
                continue

            read_failures = 0
            frame = undistorter.apply(frame)
            now = time.monotonic()
            texts, outlines = [], []

            try:
                texts, outlines = detect_qr_codes(detector, frame)
            except (cv2.error, UnicodeDecodeError) as exc:
                # OpenCV 可能无法解码模糊、损坏或包含非 UTF-8
                # 数据的二维码；限制提示频率，继续扫描后续画面。
                if now - last_warning >= 5:
                    print(
                        f"[识别提示] 当前二维码暂时无法解码：{exc}",
                        flush=True,
                    )
                    last_warning = now

            output_texts(texts, last_output, cooldown, now)
            draw_preview(frame, outlines, len(texts))
            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if cv2.getWindowProperty(
                window_name, cv2.WND_PROP_VISIBLE
            ) < 1:
                break

    except KeyboardInterrupt:
        print("\n[退出] 收到键盘中断。", flush=True)
    except cv2.error as exc:
        print(
            f"[OpenCV 错误] {exc}\n"
            "请确认已安装 opencv-python，"
            "并在支持图形界面的桌面环境中运行。",
            flush=True,
        )
    except Exception as exc:
        print(f"[错误] {exc}", flush=True)
    finally:
        if camera is not None:
            camera.release()

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

        print("[结束] 已释放摄像头并关闭预览窗口。", flush=True)


def main():
    configure_console()

    parser = argparse.ArgumentParser(
        description="实时识别二维码，并将内容输出到终端。"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=1,
        help="摄像头编号，默认 1（USB 摄像头 Integrated Webcam）。",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=10.0,
        help="相同内容重复输出的冷却秒数，默认 10。",
    )
    args = parser.parse_args()

    if args.camera < 0:
        parser.error("--camera 必须为非负整数。")

    if not math.isfinite(args.cooldown) or args.cooldown <= 0:
        parser.error("--cooldown 必须为有限的正数。")

    run(args.camera, args.cooldown)


if __name__ == "__main__":
    main()
