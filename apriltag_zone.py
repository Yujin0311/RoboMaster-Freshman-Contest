"""AprilTag 停车标志：B / C 区停车点前方地面各贴一个 tag36h11，车沿赛道开近时
tag 在画面里逐渐下移，到达现场标定的位置就发 ZONE(near=1)。

兼容树莓派 apt 的 OpenCV 4.6（cv2.aruco 旧接口）和 4.7+（ArucoDetector）；
都没有时退回 pupil_apriltags；仍没有就报告不可用，比赛入口改用料盘停车窗口。
"""
import cv2
import numpy as np


class TagDetector:
    def __init__(self, family='tag36h11'):
        if family != 'tag36h11':
            raise ValueError('目前只支持 tag36h11')
        self.backend = None
        self.error = None
        aruco = getattr(cv2, 'aruco', None)
        if aruco is not None and hasattr(aruco, 'DICT_APRILTAG_36h11'):
            dictionary = aruco.getPredefinedDictionary(aruco.DICT_APRILTAG_36h11)
            if hasattr(aruco, 'ArucoDetector'):
                params = aruco.DetectorParameters()
                params.cornerRefinementMethod = aruco.CORNER_REFINE_APRILTAG
                detector = aruco.ArucoDetector(dictionary, params)
                self._detect = lambda gray: detector.detectMarkers(gray)[:2]
            else:
                params = aruco.DetectorParameters_create()
                params.cornerRefinementMethod = aruco.CORNER_REFINE_APRILTAG
                self._detect = lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)[:2]
            self.backend = 'cv2.aruco'
            return
        try:
            from pupil_apriltags import Detector
        except ImportError as exc:
            self.error = 'OpenCV 没有 aruco 模块，也没装 pupil_apriltags：%s' % exc
            return
        detector = Detector(families=family)

        def detect(gray):
            found = detector.detect(gray)
            return [d.corners.reshape(1, 4, 2) for d in found], np.array([[d.tag_id] for d in found])
        self._detect = detect
        self.backend = 'pupil_apriltags'

    @property
    def available(self):
        return self.backend is not None

    def detect(self, frame):
        """返回 {id: (cx, cy, 边长像素)}，坐标为输入图像像素。"""
        if not self.available:
            return {}
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids = self._detect(gray)
        result = {}
        if ids is None:
            return result
        for quad, tag_id in zip(corners, np.asarray(ids).reshape(-1)):
            pts = np.asarray(quad, np.float32).reshape(4, 2)
            side = float(np.mean(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1)))
            cx, cy = pts.mean(axis=0)
            if int(tag_id) not in result or side > result[int(tag_id)][2]:
                result[int(tag_id)] = (float(cx), float(cy), side)
        return result


def zone_reached(tags, zone_cfg, width, height, lead):
    """zone_cfg: {"id": 0, "stop_y": 0.62, "x_range": [0, 1]}。stop_y 为 null 时未标定，返回 False。
    车开近时 tag 在画面里下移；中心 y 到达 stop_y - lead 就算到了（lead 补识别和刹车延迟）。"""
    stop_y = zone_cfg.get('stop_y')
    tag = tags.get(zone_cfg['id'])
    if stop_y is None or tag is None:
        return False
    x, y = tag[0] / width, tag[1] / height
    lo, hi = zone_cfg.get('x_range', [0.0, 1.0])
    return lo <= x <= hi and y >= stop_y - lead
