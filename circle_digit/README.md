# 圆内数字识别

需要 Python 3.10+。从项目根目录运行：

```powershell
python -m pip install -r circle_digit/requirements.txt
python circle_digit.py
python circle_digit.py --camera 1
python circle_digit.py --mode image --source circle_digit/example.png
python circle_digit.py --mode video --source recording.mp4
python circle_digit.py --mode image --source "图片.png" --no-gui --output result.png
```

默认打开 1 号摄像头和实时识别窗口，在画面顶部显示数字与圆心坐标，
在圆上绘制圆框和圆心十字，底部显示处理帧率。支持窗口关闭按钮及 Q / ESC 退出；
单张图片等待按键后退出。无 GUI 模式可用于服务器。
只要本帧检测到最大圆，就输出一行 JSON。数字已确认时为
`{"center": [243, 177], "number": 5}`，数字未识别/待确认时为
`{"center": [243, 177]}`；不输出 `null`，不缓存第一次坐标。
只有未检测到圆时才保持静默。视频/摄像头默认需 5 帧窗口内同一圆的数字出现 3 次，
而且当前帧的数字也必须相同；单帧验证使用 `--votes 1`。
数字首次确认后，只要当前帧最大圆仍通过该数字的识别验证，就立即输出
该帧最新圆心坐标，移动不会重新等待投票，也不对坐标做平均。
数字识别失败时清除数字确认，但只要还有圆就继续输出本帧圆心；
数字改变时重新投票确认。绿色表示数字已确认，黄色表示圆已检测到但数字尚未确认。
默认摄像头画面经过已有标定去畸变，坐标对应窗口中的去畸变画面；
`--raw` 跳过去畸变，照片/合成图测试请使用此参数。
视频逐帧处理，不丢帧；处理速度取决于分辨率、候选数量和模板数量。

Python 单帧调用：

```python
from circle_digit import CircleDigitRecognizer, read_image
recognizer = CircleDigitRecognizer()
result = recognizer.detect(read_image('circle_digit/example.png'))
print(result)  # {'number': 5, 'center': (242, 176)} 或 None
# 最大圆识别结果及诊断信息（零或一个结果）：recognizer.detect_all(frame)
# 无需等待数字即可获取圆心：
frame = read_image('circle_digit/example.png')
detections = recognizer.detect_all(frame)
confirmed = recognizer.stabilize(detections[0] if detections else None)
output = recognizer.current_output(confirmed)
if output is not None:
    print(output)
```

## 工作原理与调参

1. 多尺度高斯模糊、Hough 圆检测与椭圆轮廓拟合互补。
   径向梯度验证抑制杂乱背景形成的假圆；倾斜圆用椭圆几何校正 ROI。
2. 各尺度候选映射回原始输入图像，以实际缩放比例恢复坐标并跨尺度去重。
3. 提取圆内 ROI；CLAHE、Otsu/自适应阈值、双极性与连通域过滤处理光照和背景。
   检查连通域内部大孔洞以排除多层靶环；没有字形时扩大一次内掩膜，避免裁掉大字。
4. 数字紧致裁剪后保持比例归一化，匹配多个字体、粗细、旋转模板。
   默认通过 Pillow 补充系统 Arial 等印刷字体，无 OCR/模型依赖。
5. 相关系数与交并比共同评分；设置最低分数、不同数字间分差，拒绝歧义。
6. 多圆时先按输入图像的投影面积选出检测到的最大圆，仅识别此圆。
   椭圆等效半径为 sqrt(半长轴 × 半短轴)，用于与正圆统一比较大小。
   最大圆数字未通过验证时仍输出圆心，也不会回退到较小圆。
   实时模式按位置和半径关联，滑窗确认数字；未识别数字的最大圆显示黄色圆框。

最大圆的选择范围是通过半径范围、圆周覆盖率等验证的完整候选圆。
超出检测半径范围、被画面边缘截断或圆周未通过验证的圆可能被漏检。

`Config` 集中配置所有参数；命令行提供常用参数：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `--scales` | `0.5,1.0,1.5` | 扩大层用于小圆，缩小层用于大圆；层数越多越慢 |
| `--min-radius`, `--max-radius` | `14`, `180` | 金字塔每一层的像素半径范围 |
| `--param2` | `30` | Hough 累加器阈值；降低增加候选及误检 |
| `--threshold` | `0.67` | 模板相似度下限；不代表概率；降低更容易识别 |
| `--margin` | `0.025` | 不同数字分差下限，增大可减少歧义 |
| `--votes` | `3` | 实时确认票数，范围 1 到 5 |
| `Config.inner_ratio` | `0.68` | 圆内保留半径占比；数字较大可提高，但需防止圆框/光晕被识别为 0 |
| `Config.edge_support` | `0.55` | 圆周边缘最小覆盖率；降低可容忍更多遮挡，也会增加假圆 |
| `Config.unfitted_support` | `0.80` | 无完整拟合轮廓佐证的 Hough 圆要求更高的径向边缘覆盖率 |
| `Config.hough_param1` | `120` | Hough 内部 Canny 高阈值 |
| `Config.rotations` | `(-10, 0, 10)` | 小角度旋转模板；默认不处理大旋转 |

max_side=960 时，原图最长边 L 上圆的原始半径 R 在某层变为
`R * min(1, 960/L) * scale`。只有落在该层半径范围内才可能被检测。
放大小圆不能恢复原本没有采到的笔画细节；必要时提高摄像头分辨率/改善对焦。

## 换成真实字体模板

默认同时使用 OpenCV 字体和系统中的常见印刷字体。可通过
`--font "C:\Windows\Fonts\arial.ttf"` 指定字体文件（可重复指定多个）。
实际数码管字体或手写数字应使用真实模板；没有任何模板方案能保证任意字体、严重遮挡下都准确。
模板结构：

```text
templates/
  0/ sample1.png sample2.png
  1/ sample1.png
  ...
  9/ sample1.png
```

每个数字至少一张：只含单个数字、无圆框、紧致裁剪并留少量纯净背景；
支持黑字白底和白字黑底。`--templates templates` 替换内置模板。
不用额外安装 OCR 或模型。对于真实字体准确率不足的情况，先增加真实模板，
再根据实测决定是否引入 OCR；本实现未集成 OCR，不存在隐藏模型依赖。

轻微断笔由闭运算处理，部分圆周缺口由 Hough 和覆盖率校验处理。
大面积缺笔、强反光、严重透视、数字触碰圆框或圆被图像边缘截断时，
可能无法识别或仍然误判；分数和时序投票不能作为绝对正确的保证。
数字须单个、近似居中并主要落在内圆范围。

## 验证

`python circle_digit/check_synthetic.py` 生成并检查 0–9、三种半径、
正反色与亮度渐变共 90 张合成图，并验证空白图、无数字圆与时序重置。
会生成 example.png，检查错误会以非零状态退出。合成图使用内置字体，
因此结果仅验证实现与坐标换算，不能代替独立实拍数据集评估。

`python circle_digit/check_live_output.py` 运行实际视频处理循环，检查
已确认、移动、擦除数字、继续移动、完全丢圆时的逐帧 JSON 行数和坐标。
附加 `--photo "实拍照片.jpg"` 可对本次 4096x3072 参考照片复现整图最大靶标 2、
平移坐标及裁剪后 1/2/3 的检查；这些裁剪范围仅针对该参考照片。

实现参考 OpenCV 官方接口说明：
[Hough 圆检测](https://docs.opencv.org/4.x/d4/d70/tutorial_hough_circle.html)、
[模板匹配](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html)。
