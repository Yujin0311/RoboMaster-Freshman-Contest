# -*- coding: utf-8 -*-
"""
实时识别二维码，并将二维码文本发送到系统默认打印机。

依赖：
    Python 3.9+
    opencv-python

安装命令：
    python -m pip install --upgrade opencv-python

运行示例：
    python qr_camera_print.py
    python qr_camera_print.py --camera 1 --cooldown 30

使用说明：
    摄像头预览窗口获得焦点后，按 q 键退出。
    Windows 使用 PowerShell 调用系统打印服务。
    macOS、Linux 使用系统 lp 或 lpr 命令。
    请先安装并配置系统默认打印机。

二维码识别、摄像头调用及画面绘制仅使用 OpenCV。
其他功能仅使用 Python 标准库。
"""

import argparse
import base64
import math
import os
import platform
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2


# Windows 通过 .NET 打印文本，支持分页及 Unicode。
# 二维码内容通过 UTF-8 文件传递，不拼接进命令或脚本。
WINDOWS_PRINT_SCRIPT = r"""
$ErrorActionPreference = "Stop"
$document = $null
$font = $null

try {
    Add-Type -AssemblyName System.Drawing

    $text = [System.IO.File]::ReadAllText(
        $env:QR_PRINT_TEXT_FILE,
        [System.Text.Encoding]::UTF8
    )

    $text = $text.Replace("`r`n", "`n").Replace("`r", "`n")
    $text = $text.Replace("`n", [Environment]::NewLine)

    $document = New-Object System.Drawing.Printing.PrintDocument

    if (-not $document.PrinterSettings.IsValid) {
        throw "No valid default printer is configured."
    }

    $document.DocumentName = "QR Code Text"
    $document.PrintController = New-Object `
        System.Drawing.Printing.StandardPrintController

    $document.DefaultPageSettings.Margins = New-Object `
        System.Drawing.Printing.Margins -ArgumentList 50, 50, 50, 50

    $font = New-Object System.Drawing.Font -ArgumentList "Microsoft YaHei", 10

    # 使用可变对象保存分页进度，供 PrintPage 回调更新。
    $state = @{
        Text = $text
        Position = 0
    }

    $handler = [System.Drawing.Printing.PrintPageEventHandler] {
        param($sender, $eventArgs)

        $remaining = $state.Text.Substring($state.Position)

        $bounds = [System.Drawing.RectangleF]::new(
            [single]$eventArgs.MarginBounds.X,
            [single]$eventArgs.MarginBounds.Y,
            [single]$eventArgs.MarginBounds.Width,
            [single]$eventArgs.MarginBounds.Height
        )

        if ($bounds.Width -le 0 -or $bounds.Height -le 0) {
            throw "Invalid printable page area."
        }

        $format = [System.Drawing.StringFormat]::GenericDefault.Clone()
        try {
            $format.FormatFlags = $format.FormatFlags -bor `
                [System.Drawing.StringFormatFlags]::LineLimit

            [int]$charactersFitted = 0
            [int]$linesFilled = 0

            $null = $eventArgs.Graphics.MeasureString(
                $remaining,
                $font,
                $bounds.Size,
                $format,
                [ref]$charactersFitted,
                [ref]$linesFilled
            )

            if ($charactersFitted -le 0) {
                throw "Unable to fit text onto the printed page."
            }

            $eventArgs.Graphics.DrawString(
                $remaining.Substring(0, $charactersFitted),
                $font,
                [System.Drawing.Brushes]::Black,
                $bounds,
                $format
            )

            $state.Position += $charactersFitted
            $eventArgs.HasMorePages = $state.Position -lt $state.Text.Length
        }
        finally {
            $format.Dispose()
        }
    }

    $document.add_PrintPage($handler)
    $document.Print()
    Write-Output "Submitted to the default printer."
}
catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
}
finally {
    if ($null -ne $font) {
        $font.Dispose()
    }
    if ($null -ne $document) {
        $document.Dispose()
    }
}
"""


def safe_console(message):
    """避免终端编码不支持部分字符时导致程序崩溃。"""
    try:
        print(message, flush=True)
    except UnicodeEncodeError:
        import sys

        encoding = sys.stdout.encoding or "utf-8"
        escaped = str(message).encode(
            encoding, errors="backslashreplace"
        ).decode(encoding)
        print(escaped, flush=True)


def print_text(text):
    """将完整文本提交到默认打印机；失败时抛出异常。"""
    system = platform.system()

    if system == "Windows":
        command = shutil.which("powershell.exe") or shutil.which("pwsh.exe")
        if command is None:
            raise RuntimeError("未找到 PowerShell，无法调用 Windows 打印服务。")
    elif system in ("Darwin", "Linux"):
        command = shutil.which("lp") or shutil.which("lpr")
        if command is None:
            raise RuntimeError(
                "未找到 lp 或 lpr。请安装系统打印客户端，并配置默认打印机。"
            )
    else:
        raise RuntimeError(f"暂不支持当前操作系统：{system}")

    # 临时文件退出 with 后已关闭，Windows 打印进程可以正常读取。
    file_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".txt",
            prefix="qr_print_",
            delete=False,
        ) as file:
            file_path = file.name
            file.write(text)

        environment = os.environ.copy()
        run_options = {}

        if system == "Windows":
            environment["QR_PRINT_TEXT_FILE"] = file_path
            encoded_script = base64.b64encode(
                WINDOWS_PRINT_SCRIPT.encode("utf-16le")
            ).decode("ascii")

            arguments = [
                command,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                encoded_script,
            ]
            run_options["creationflags"] = subprocess.CREATE_NO_WINDOW
        else:
            # 临时文件使用绝对路径，不会被 lp/lpr 当作命令选项。
            arguments = [command, str(Path(file_path).resolve())]

        result = subprocess.run(
            arguments,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
            shell=False,
            **run_options,
        )

        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise RuntimeError(detail or f"打印命令退出码：{result.returncode}")

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "打印命令超过 60 秒未完成；请检查打印队列后再扫描，避免重复提交。"
        ) from exc
    finally:
        if file_path:
            try:
                Path(file_path).unlink(missing_ok=True)
            except OSError as exc:
                safe_console(f"[提示] 临时打印文件清理失败：{exc}")


class PrintService:
    """后台串行打印，避免打印命令阻塞摄像头预览。"""

    def __init__(self):
        self.jobs = queue.Queue(maxsize=16)
        self.worker = threading.Thread(
            target=self._run,
            name="qr-print-worker",
            daemon=True,
        )
        self.worker.start()

    def submit(self, text):
        """队列已满时返回 False，不阻塞视频线程。"""
        try:
            self.jobs.put_nowait(text)
            return True
        except queue.Full:
            return False

    def _run(self):
        while True:
            text = self.jobs.get()
            try:
                if text is None:
                    return

                print_text(text)
                safe_console(
                    "[打印] 已提交到系统默认打印机。"
                    "实际出纸状态请查看系统打印队列。"
                )
            except Exception as exc:
                safe_console(
                    f"[打印失败] {exc}\n"
                    "请检查默认打印机、连接及纸张；冷却结束后可重新扫描。"
                )
            finally:
                self.jobs.task_done()

    def close(self):
        """取消尚未开始的任务，并等待当前打印命令结束。"""
        cancelled = 0
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                break
            else:
                self.jobs.task_done()
                cancelled += 1

        if cancelled:
            safe_console(f"[退出] 已取消 {cancelled} 个尚未开始的打印任务。")

        self.jobs.put_nowait(None)
        if self.worker.is_alive():
            safe_console("[退出] 正在结束打印线程，请稍候……")
            self.worker.join()


class Cooldown:
    """按完整文本分别计时，使用单调时钟避免系统时间调整的影响。"""

    def __init__(self, seconds):
        self.seconds = seconds
        self.last_submitted = {}

    def ready(self, text, now):
        previous = self.last_submitted.get(text)
        return previous is None or now - previous >= self.seconds

    def record(self, text, now):
        self.last_submitted[text] = now

    def cleanup(self, now):
        expired = [
            text
            for text, timestamp in self.last_submitted.items()
            if now - timestamp >= self.seconds
        ]
        for text in expired:
            del self.last_submitted[text]


def detect_qr_codes(detector, frame):
    """
    返回：
        texts：成功解码的全部非空文本
        outlines：二维码角点，用于绘制位置标记

    优先识别多个二维码，必要时回退到单码识别。
    """
    texts = []
    outlines = []

    if hasattr(detector, "detectAndDecodeMulti"):
        try:
            _, decoded, points, _ = detector.detectAndDecodeMulti(frame)
            if points is not None:
                outlines.extend(points)

            if decoded is not None:
                texts.extend(text for text in decoded if text != "")
        except cv2.error:
            # 个别图像可能导致多码检测失败，继续尝试单码检测。
            pass

    if not texts:
        text, points, _ = detector.detectAndDecode(frame)
        if text != "":
            texts.append(text)
        if points is not None and not outlines:
            outlines.extend(points.reshape(-1, 4, 2))

    # 同一帧中相同内容只提交一次，保留首次出现的顺序。
    return list(dict.fromkeys(texts)), outlines


def draw_preview(frame, outlines, decoded_count):
    """OpenCV 默认字体不支持中文，因此画面状态使用英文。"""
    for outline in outlines:
        points = outline.reshape(-1, 2)
        x, y, width, height = cv2.boundingRect(points.astype("float32"))

        cv2.rectangle(
            frame,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2,
        )

    status = (
        f"Decoded: {decoded_count}"
        if decoded_count
        else "Scanning... No readable QR code"
    )

    cv2.putText(
        frame, status, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2,
    )
    cv2.putText(
        frame, "Press q to quit", (15, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
    )


def open_camera(index):
    """先使用系统默认后端，Windows 打开失败时尝试 DirectShow。"""
    camera = cv2.VideoCapture(index)
    if camera.isOpened():
        return camera

    camera.release()

    if platform.system() == "Windows":
        camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera
        camera.release()

    raise RuntimeError(
        f"无法打开摄像头 {index}。"
        "请检查设备连接、摄像头权限及是否被其他程序占用；"
        "也可尝试 --camera 1 或其他编号。"
    )


def run(camera_index, cooldown_seconds):
    camera = None
    printer = None
    window_name = "QR Scanner - q to quit"

    try:
        camera = open_camera(camera_index)
        detector = cv2.QRCodeDetector()
        cooldown = Cooldown(cooldown_seconds)
        printer = PrintService()

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        safe_console(
            f"[启动] 摄像头已打开，同一文本打印冷却时间：{cooldown_seconds:g} 秒。"
        )
        safe_console(
            "[提示] 持续扫描中，无二维码时会继续等待。"
            "请在预览窗口中按 q 退出。"
        )

        consecutive_read_failures = 0
        last_detection_warning = float("-inf")
        last_queue_warning = float("-inf")

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures == 1:
                    safe_console("[提示] 暂时无法读取摄像头画面，正在重试……")
                if consecutive_read_failures >= 30:
                    raise RuntimeError(
                        "连续无法读取摄像头画面，请检查设备是否断开。"
                    )

                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
                continue

            consecutive_read_failures = 0
            now = time.monotonic()
            cooldown.cleanup(now)

            texts, outlines = [], []
            try:
                texts, outlines = detect_qr_codes(detector, frame)
            except (cv2.error, UnicodeDecodeError) as exc:
                # OpenCV 文本接口无法保证解码非 UTF-8 二进制载荷。
                # 此类数据不能当作完整文本打印，等待后续可读二维码。
                if now - last_detection_warning >= 5:
                    safe_console(
                        f"[识别提示] 当前二维码暂时无法解码为文本：{exc}"
                    )
                    last_detection_warning = now

            for text in texts:
                if not cooldown.ready(text, now):
                    continue

                if printer.submit(text):
                    cooldown.record(text, now)
                    safe_console(
                        "\n========== 二维码文本开始 ==========\n"
                        + text
                        + "\n========== 二维码文本结束 ==========\n"
                        "[打印] 已加入打印队列。"
                    )
                elif now - last_queue_warning >= 5:
                    safe_console(
                        "[提示] 打印队列已满，请稍候；"
                        "保持二维码在画面中，程序将继续尝试。"
                    )
                    last_queue_warning = now

            draw_preview(frame, outlines, len(texts))
            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            # 同时支持直接关闭预览窗口。
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    except KeyboardInterrupt:
        safe_console("\n[退出] 收到键盘中断。")
    except cv2.error as exc:
        safe_console(
            f"[OpenCV 错误] {exc}\n"
            "请确认已安装 opencv-python，"
            "并在支持图形界面的桌面环境中运行。"
        )
    except Exception as exc:
        safe_console(f"[错误] {exc}")
    finally:
        if camera is not None:
            camera.release()

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

        if printer is not None:
            printer.close()

        safe_console("[结束] 摄像头及程序资源已释放。")


def main():
    parser = argparse.ArgumentParser(
        description="使用 OpenCV 识别摄像头二维码，并打印文本。"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="摄像头编号，默认 0。",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=30.0,
        help="相同文本重复打印的冷却秒数，默认 30。",
    )
    args = parser.parse_args()

    if args.camera < 0:
        parser.error("--camera 必须为非负整数。")
    if not math.isfinite(args.cooldown) or args.cooldown <= 0:
        parser.error("--cooldown 必须为有限的正数。")

    run(args.camera, args.cooldown)


if __name__ == "__main__":
    main()