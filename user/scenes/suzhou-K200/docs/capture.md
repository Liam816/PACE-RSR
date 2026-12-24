# 12 月 23 日双臂转箱复现

本例只针对 `marvin_20261223_180818_828340`。重放时，程序从实拍头部视频重新追踪纸箱，结合相机模型配准桌面和箱体，用 14 轴反馈与逆运动学重建双臂轨迹。箱体和手臂姿态是给定的运动边界，MuJoCo 按采集时钟以 1 ms 步长求解 28 个小吸盘的受压、横向弯曲和回弹。由此得到的箱体运动不能用来验证自主控制策略或预测换箱后的轨迹。此处的桌距由画面配准得到，另一个固定工位使用 0.600 m。

## 内置输入

仓库中的 `data/dec23/` 只保留本次重放所需的数据。

- `videos/observation.images.head/chunk-000/file-000.mp4` 和 `videos/observation.images.fisheye_1/chunk-000/file-000.mp4` 为原始实拍视频，均为 640×480、30 fps、2,033 帧。画面里有人员和办公环境，请按内部采集数据管理，分享仓库或输出前确认授权。
- `meta/marvin.json` 保留头部相机分辨率、帧率、内参和畸变模型。相机外参在 `sim/capture23/extrinsics.json`。构建模型时使用仓库内的机器人 URDF，读取时检查其摘要与采集模型一致。
- `data/measurements.npz` 从录制的 Parquet 直接逐列转换，无滤波、插值、仿真量或跟踪结果。所有数组首维均为 2,033。

| 字段 | 每帧维度 | 用途 |
| --- | --- | --- |
| `timestamp` | 标量 | 视频时间轴，秒 |
| `observation.state` | 14 | 双臂实测关节角，弧度 |
| `observation.suction` | 2 | 两手气阀状态 |
| `observation.suction_valid` | 2 | 气阀有效位，缺测时沿用前值 |
| `observation.source_time` | 3 | 原始信号时间戳，秒 |
| `observation.camera_time` | 2 | 头部和前鱼眼取帧时间戳，秒 |

默认直接读取内置文件。要从同一录制的原始 Parquet 重提取，在运行所用的 Python 环境安装可选的 `pyarrow` 并将 `K200_DATASET` 设为原始录制目录。该目录还需有 `meta/model/robot.urdf`、`meta/marvin.json` 和两路同名视频。如同时提供 `data/measurements.npz`，程序优先读取它。相对路径以 Python 进程的工作目录为准。恢复内置数据可执行 `unset K200_DATASET`。换成另一条录制需要重做时序、初始角点、相机标定和动作阶段。

## 分步诊断

正常复现用仓库首页的一键命令。下列命令供排查各阶段使用，需先完成首页的环境和渲染器构建，在已激活环境的 `sim/` 目录顺序执行。修改开关后需重新执行整条链路。

```sh
export K200_CUP_DEFORMATION=1
python -m capture23.read
python -m capture23.track
python -m capture23.model
python -m capture23.solve
python -m capture23.render
python -m capture23.wrist
python -m capture23.compare
python -m capture23.verify
```

- `read` 和 `track` 在 `sim/work/capture23/` 生成 `record.npz`、`track.npz` 和 `track.jpg`。两种模式共用相同输入和跟踪结果，切换数据源后请从头执行。
- `model` 和 `solve` 重建场景并保存 `capture.npz`、`capture.json`、`strokes.csv` 和 `lateral.csv`。默认开启形变，输出到 `sim/results/dec23/`。设 `K200_CUP_DEFORMATION=0` 后使用刚体吸盘，形变量为零，单独输出到 `sim/results/rigid/dec23/`。
- `render` 输出第三人称、仿真头部和仿真前鱼眼。`wrist` 输出右手吸盘特写。`compare` 合成 `K200-six-views.mp4`，2560×1440，30 fps，约 67.77 秒。显示时间按帧号计算，求解用实际采样间隔。两路实拍按同一录制行配对，硬件时间差写入验证报告。

| 行 | 左 | 中 | 右 |
| --- | --- | --- | --- |
| 上 | 实拍头部 | 仿真头部 | 仿真第三人称 |
| 下 | 实拍前鱼眼 | 仿真前鱼眼 | 仿真右手吸盘 |

## 验收

`verify` 写出 `verification.json`。它核验角点重投影、气阀有效位、行程限位、关阀后被动压缩和推箱时的侧移，逐帧解码六路源视频及成片，检查分辨率、时长、每格画面与源流的对应关系。请使用默认 Python 模式运行，避免 `-O` 关闭断言。

`sim/capture23/reference.json` 仅供验收读取，包含封版前弹性版 13 个输出数组的摘要和统计值、20 个时间点的箱体转角，以及旧六宫格逐格裁掉文字区后的 16×10 灰度缩略值。求解和渲染无需读取这些数据。报告中的 `v1_states.byte_identical_arrays` 列出与旧输出按原始数组字节完全一致的字段。跨平台比较允许数值误差，转角抽样误差不超过 0.1°，每个抽样格的平均亮度绝对误差小于 8 个灰度级。刚体模式只对照两种模式共用的 7 个状态量以及两路实拍格，仍检查全部六格和刚体零形变。视频编码和字体可能导致成片哈希不同。

## 可选观察片段

弹性六宫格生成后，在已激活虚拟环境、已将仓库自带 FFmpeg 加入 PATH 的 `sim/` 目录运行以下命令。

```sh
export K200_CUP_DEFORMATION=1
python -m capture23.bend
python -m capture23.detail
python -m capture23.verify
```

`bend` 输出投影标记图和 CSV，供观察吸附、关阀与侧推。`detail` 另做 46 秒、1,380 帧的特写慢放 `results/dec23/cups.mp4`。它与常规六宫格的全程右腕视角 `right_wrist.mp4` 用途不同。默认一键流程不额外编码这段慢放。如果输出目录中已有该文件，验收会一并检查它。
