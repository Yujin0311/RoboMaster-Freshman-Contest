"""
1. 将方块正对摄像头，调节 HSV 滑条，使检测框完整、稳定。
   方块边长以 optical_config.py 中的配置为准。
2. 默认使用 1920*1080、1231.5 px 焦距，启动即可测距，按 q 退出。
3. 启动时加载 calibration_result/calibration.npz,每帧在检测前去畸变。
   文件缺失或无效时提示并使用原始画面，仍然可以测距。
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

from optical_config import get_parameters

import cv2
import numpy as np


# 业务实现模块：去畸变、颜色检测、测距、滤波和界面交互。
# 所有摄像头和光学参数均通过 optical_config.get_parameters 获取。
SMOOTHING_WINDOW = 5  # 每种颜色独立使用的移动平均窗口大小
CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration_result" / "calibration.npz"

# 轮廓筛选和形态学参数。
MIN_CONTOUR_AREA = 400.0          # 最小轮廓面积，单位 px²
MIN_ASPECT_RATIO = 0.80           # 最小外接矩形的短边 / 长边下限
MIN_RECT_FILL = 0.85              # 轮廓面积 / 最小外接矩形面积下限q
POLYGON_EPSILON_RATIO = 0.025     # 多边形拟合误差占轮廓周长的比例
MORPH_KERNEL_SIZE = 3             # 开运算、闭运算的核大小
FRAME_BORDER_MARGIN = 2           # 排除可能被画面裁切的目标，单位 px

# OpenCV HSV：H 的范围是 0～179，S 和 V 的范围是 0～255。
# 每项为 (滑条名称, 初始下限, 初始上限, 最大值)。
HSV_CONTROLS = (
    # 根据红色方块样图调整；保留跨越色相零点的两个区间。
    ("R1 H", 0, 5, 179),         # 红色低色相区间
    ("R2 H", 174, 179, 179),     # 样图方块色相主要为 176～179
    ("R S", 140, 255, 255),      # 排除低饱和度背景和部分肤色
    ("R V", 120, 255, 255),      # 排除样图中较暗的酒红色衣服
    ("Y H", 18, 38, 179),
    ("Y S", 95, 255, 255),
    ("Y V", 80, 255, 255),
)

VIDEO_WINDOW = "Square Distance"
HSV_WINDOW = "HSV Controls"
COLORS = ("Red", "Yellow")
BOX_COLORS = {"Red": (0, 0, 255), "Yellow": (0, 255, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX

# 红色专用实测补偿表，每项为（颜色专用补偿前的距离，实际距离），单位 cm。
# 最新复测（实际，当前显示）为（85，82）、（87，83）、（90，84）。
# 按更新前的补偿表反算输入为 80.2、81.8、83.4，替换旧的冲突节点。
# 102→99 来自此前的实测。
# 表内线性插值，超过最后一个点保持末端偏移，不继续放大拟合斜率。
RED_DISTANCE_CALIBRATION = (
    (70.0, 70.0),
    (77.0, 80.0),
    (80.2, 85.0),
    (81.8, 87.0),
    (83.4, 90.0),
    (90.0, 95.0),
    (96.0, 98.0),
    (102.0, 99.0),
)

# 黄色专用实测补偿表：（原显示距离，实际距离），单位 cm。
# 70 cm 及以内不补偿；表内线性插值，表外保持末端偏移。
YELLOW_DISTANCE_CALIBRATION = (
    (70.0, 70.0),
    (71.0, 74.0),
    (76.0, 79.0),
    (77.0, 80.0),
    (81.0, 85.0),
    (85.0, 90.0),
)


@dataclass
class Detection:
    area: float
    width_px: float
    box: np.ndarray


def load_calibration():
    """仅在启动时读取一次；失败时返回 None.继续使用原始画面。"""
    try:
        with np.load(CALIBRATION_PATH, allow_pickle=False) as data:
            camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
            dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64).reshape(-1)
        if (camera_matrix.shape != (3, 3)
                or not np.isfinite(camera_matrix).all()
                or camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0
                or not np.allclose(camera_matrix[2], (0, 0, 1))):
            raise ValueError("camera_matrix 必须是有效的 3×3 相机内参矩阵")
        if (dist_coeffs.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(dist_coeffs).all()):
            raise ValueError("dist_coeffs 的长度或数值无效")
    except FileNotFoundError:
        print(f"[警告] 标定文件不存在：{CALIBRATION_PATH}；使用原始画面，不去畸变。")
        return None
    except (OSError, ValueError, KeyError, EOFError) as exc:
        print(f"[警告] 无法加载标定文件：{exc}；使用原始画面，不去畸变。")
        return None
    print(f"[信息] 已加载标定文件：{CALIBRATION_PATH}，启用去畸变。")
    return camera_matrix, dist_coeffs


def ignore_trackbar_change(_value):
    """阈值在每一帧统一读取。"""


def create_hsv_controls():
    cv2.namedWindow(HSV_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(HSV_WINDOW, 480, 500)
    for name, low, high, maximum in HSV_CONTROLS:
        cv2.createTrackbar(f"{name} min", HSV_WINDOW, low, maximum,
                           ignore_trackbar_change)
        cv2.createTrackbar(f"{name} max", HSV_WINDOW, high, maximum,
                           ignore_trackbar_change)


def get_bounds(name):#获取颜色的HSV范围
    low = cv2.getTrackbarPos(f"{name} min", HSV_WINDOW)
    high = cv2.getTrackbarPos(f"{name} max", HSV_WINDOW)
    return min(low, high), max(low, high)


def make_mask(hsv, hue, saturation, value):#筛选目标颜色
    lower = (hue[0], saturation[0], value[0])
    upper = (hue[1], saturation[1], value[1])
    return cv2.inRange(hsv, lower, upper)


def get_masks(frame, kernel):#生成目标颜色的掩膜，并消除噪点和空洞。
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)# 把 BGR 转换为 HSV

    red_saturation = get_bounds("R S")
    red_value = get_bounds("R V")
    red_low = make_mask(hsv, get_bounds("R1 H"), red_saturation, red_value)
    red_high = make_mask(hsv, get_bounds("R2 H"), red_saturation, red_value)
    red_mask = cv2.bitwise_or(red_low, red_high)#合并红色掩膜

    yellow_mask = make_mask(
        hsv, get_bounds("Y H"), get_bounds("Y S"), get_bounds("Y V")
    )

    masks = {}
    for color, mask in (("Red", red_mask), ("Yellow", yellow_mask)):
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)#先开运算，消除噪点
        masks[color] = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)#再闭运算，填补空洞
    return masks


def largest_square(mask):#在所有掩膜中找到最大且符合正方形筛选条件的目标
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )#找到所有轮廓
    frame_height, frame_width = mask.shape#获取高度和宽度

    # 按面积从大到小检查，返回第一个满足方块条件的轮廓。
    ranked = sorted(
        ((cv2.contourArea(contour), contour) for contour in contours),
        key=lambda item: item[0],
        reverse=True,
    )
    for area, contour in ranked:
        if area < MIN_CONTOUR_AREA:
            break#排除过小的目标

        x, y, width, height = cv2.boundingRect(contour)#获取轮廓的外接矩形
        if (
            x < FRAME_BORDER_MARGIN
            or y < FRAME_BORDER_MARGIN
            or x + width > frame_width - FRAME_BORDER_MARGIN
            or y + height > frame_height - FRAME_BORDER_MARGIN
        ):
            continue#排除靠近边界的目標

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(
            contour, POLYGON_EPSILON_RATIO * perimeter, True
        )#把轮廓近似为多边形
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue#排除非凸四边形

        # 判断是否为正方形
        rect = cv2.minAreaRect(contour)
        short_side, long_side = sorted(rect[1])
        if short_side <= 0 or short_side / long_side < MIN_ASPECT_RATIO:
            continue
        if area / (short_side * long_side) < MIN_RECT_FILL:
            continue

        # 两条像素边长取平均，减小边缘抖动的影响，
        # 同时避免使用随画面内旋转而变宽的水平包围框。
        width_px = (short_side + long_side) / 2.0
        box = np.rint(cv2.boxPoints(rect)).astype(np.int32)
        return Detection(area, width_px, box)

    return None


def draw_text(frame, message, x, y, color=(255, 255, 255)):#在屏幕上标注距离信息
    # 摄像头回退到较小分辨率时，长提示也能完整显示。
    max_width = max(1, frame.shape[1] - 16)
    scale = 0.62
    (width, _), _ = cv2.getTextSize(message, FONT, scale, 1)
    if width > max_width:
        scale *= max_width / width
    (width, height), baseline = cv2.getTextSize(message, FONT, scale, 1)
    x = max(4, min(x, frame.shape[1] - width - 8))
    y = max(height + 5, min(y, frame.shape[0] - baseline - 5))
    cv2.rectangle(
        frame, (x - 4, y - height - 4),
        (x + width + 4, y + baseline + 2), (0, 0, 0), cv2.FILLED
    )
    cv2.putText(frame, message, (x, y), FONT, scale, color, 1, cv2.LINE_AA)


def correct_red_distance(distance_cm):
    """补偿红色远距离测量；70 cm 及以内保持原值。"""
    if distance_cm <= RED_DISTANCE_CALIBRATION[0][0]:
        return distance_cm
    displayed = [point[0] for point in RED_DISTANCE_CALIBRATION]
    offsets = [actual - shown for shown, actual in RED_DISTANCE_CALIBRATION]
    return distance_cm + float(np.interp(distance_cm, displayed, offsets))


def correct_yellow_distance(distance_cm):
    """补偿黄色远距离测量；70 cm 及以内保持原值。"""
    if distance_cm <= YELLOW_DISTANCE_CALIBRATION[0][0]:
        return distance_cm
    displayed = [point[0] for point in YELLOW_DISTANCE_CALIBRATION]
    offsets = [actual - shown for shown, actual in YELLOW_DISTANCE_CALIBRATION]
    return distance_cm + float(np.interp(distance_cm, displayed, offsets))


def label_detection(frame, color, detection, parameters, history):
    box_color = BOX_COLORS[color]
    cv2.polylines(frame, [detection.box], True, box_color, 2, cv2.LINE_AA)
    x, y, _, height = cv2.boundingRect(detection.box)#获取矩形的位置和高度

    target_side_cm = parameters.target_side_cm
    distance_cm = target_side_cm * parameters.focal_length_px / detection.width_px
    # 用修正前的测距值决定是否进入远距离段，避免改变近距离结果。
    is_long_distance = distance_cm >= parameters.long_distance_start_cm
    if is_long_distance:
        distance_cm += (
            parameters.long_distance_offset_cm
            + (distance_cm - parameters.long_distance_start_cm)
            * parameters.long_distance_offset_slope
        )
    if distance_cm >= parameters.very_long_distance_start_cm:
        distance_cm *= parameters.very_long_distance_scale
    if is_long_distance:
        # 在原有修正之后应用实测比例；系数统一由参数模块提供。
        distance_cm *= parameters.long_distance_scale
    # 全距离比例补偿：在原有修正后、范围判断和平滑前应用。
    distance_cm *= parameters.distance_scale
    # 两种颜色分别使用实测补偿，在范围判断和平滑前应用。
    if color == "Red":
        distance_cm = correct_red_distance(distance_cm)
    elif color == "Yellow":
        distance_cm = correct_yellow_distance(distance_cm)
    if parameters.min_distance_cm <= distance_cm <= parameters.max_distance_cm:#判断距离是否在目标范围内
        history.append(distance_cm)
        average_cm = sum(history) / len(history)
        label = f"{color} | Distance: {average_cm:.1f} cm"
    else:
        # 越界立即提示，回到有效范围时从新样本开始滤波。
        history.clear()
        label = (
            f"{color} | Distance Invalid "
            f"({parameters.min_distance_cm:g}-{parameters.max_distance_cm:g} cm)"
        )

    # 顶部显示距离文字，靠近顶部的目标改在框下方标注。
    label_y = y - 8 if y >= 110 else y + height + 21
    draw_text(frame, label, x, label_y, box_color)

#主体
def main():
    # 修改默认值请编辑 optical_config.py；也可在此调用接口传入配置覆盖。
    parameters = get_parameters()
    calibration = load_calibration()
    # 使用系统默认视频后端，兼容 Windows 和 Linux。
    camera = cv2.VideoCapture(parameters.camera_index)
    try:
        if not camera.isOpened():
            raise RuntimeError(
                f"无法打开摄像头 {parameters.camera_index}，请检查系统权限和设备索引。"
            )

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, parameters.frame_width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, parameters.frame_height)
        cv2.namedWindow(VIDEO_WINDOW, cv2.WINDOW_NORMAL)
        create_hsv_controls()

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
        )
        #建立距离的历史数据，用于计算平均距离
        histories = {
            color: deque(maxlen=SMOOTHING_WINDOW) for color in COLORS
        }

        # 读取摄像头画面。
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("无法读取摄像头画面。")

            if calibration is not None:
                camera_matrix, dist_coeffs = calibration
                # 保持原内参和帧尺寸，不裁剪，确保像素焦距与测距公式一致。
                frame = cv2.undistort(
                    frame, camera_matrix, dist_coeffs, None, camera_matrix
                )
            # 检测红色和黄色目标并生成掩膜。
            masks = get_masks(frame, kernel)
            detections = {}
            for color in COLORS:
                detection = largest_square(masks[color])
                if detection is None:
                    histories[color].clear()
                else:
                    detections[color] = detection
                    label_detection(
                        frame, color, detection, parameters, histories[color]
                    )

            # 没有找到目标提示。
            if not detections:
                draw_text(frame, "Target Not Found", 10, 46)

            # 显示画面并读取按键。
            cv2.imshow(VIDEO_WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
    #释放资源
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    from race_main import main as race_main
    race_main()
