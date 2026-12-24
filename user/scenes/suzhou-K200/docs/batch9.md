# 连续九次侧吸转箱

从场景根目录运行。脚本准备离线环境、仿真、逐步重放、分析、写实头部渲染、九宫格编码和逐帧校验。建议预留至少 4 GB 输出空间。新批次不会覆盖已有结果，重跑时目录名会附加种子和时间。

| 命令 | 作用 |
|---|---|
| `./rollout-nine.sh --paired` | 优先读取 [固定抓取基准](../sim/results/batch9) 的场景和初值，若基准目录不存在则先算出固定抓取轨迹。随后复测自适应策略，首次输出至 [adaptive9](../sim/results/adaptive9) |
| `./rollout-nine.sh --adaptive` | 直接运行自适应抓取。初态由相同采样器计算，没有加载旧命令的舍入值 |
| `./rollout-nine.sh --fixed` | 用原策略生成完整基准和九宫格 |
| `./rollout-nine.sh --paired 41000` | 以其他连续九个种子做新的对照实验 |

## 自适应规划与首次接触

[规划器](../sim/turn_box/adaptive.py)只使用工位模型和初始箱体位姿。右手保持吸盘法向正对短侧面。沿箱面切向在 −106 至 −158 mm 内按 4 mm 步长选点，面内腕部倾角比较 17°、18°、19°。吸盘板中心高出箱心 19 mm。两种标签朝向共享同一个抓取坐标系。

- 用关节轴心和吸盘板至腕心的刚性变换，计算预抓和触箱两处的肩腕距离。候选必须有正余量。每个杯口按实际半径投影，筛选三排都有覆盖、预计至少 7 杯可密封的姿态。优先留出 4 mm 可达余量、保留更多完整杯口，再选接近优选倾角和原吸点的方案。规划时验证接近、压缩、拖转和扫描的关节逆解与命令范围。气阀动作、剥离和侧拨仍由原控制流程接管。
- 从 12.785 s 开始内移，基准行程 15 mm。箱面法向投影到机器人前方的分量越大，内移越快。可密封杯数减少时，增加一段向内位移来抵消偏心抓取带来的转动。位移增量上限为 17 mm，后续拖转从对应位置连续起步。补偿参数按邻近初态的模拟接触响应估计。只改关节目标，箱子全程由动力学积分。
- 单条 `./rollout.sh --adaptive` 默认也使用该规划器。新策略将决策写入各自的 `plan_adaptive.json`。候选选择在第一步控制前完成，绝不按成败重抽。所有最终约束继续由同一套 [转箱检查](../sim/constraints/turn_box.py) 和相机判据执行。

基准和复测使用相同种子、原始首步指令、箱姿和场景。旧版三次未启动记录使用 XML 舍入后的 Home，配对入口保留该精度。检查脚本核对两次模型 XML、首步位置和速度、指令、气阀、密封、压缩及侧弯的原始字节。结果见 [逐条对照](../sim/results/adaptive9/compare.md)、[配对记录](../sim/results/adaptive9/paired-check.json) 和 [第 04 条首次接触](../sim/results/adaptive9/contact-comparison.png)。

## 试验设计

取 [主分支任务](turn_box.md) 的标定、控制器、逐杯弹性、检测与验收。仅批量入口将 X、Y、偏航的半范围由 12 mm、15 mm、2° 改为 32 mm、50 mm、10°，单条入口仍用原范围。基准箱心为 (1.357, −0.456335) m，基准偏航为 −90° 或 +90°，右腕首次翻转 168° 到 172°。每个种子独立生成初态，先保存种子计划，按序执行一次。逆解失败和动作违规都计入分母，保留所有失败。程序错误会终止批次。

固定抓取基准使用 20261224 至 20261232。第 01、02、05、06、08 条通过，03、07、09 在首个右手预抓取目标处不可达，04 完成动作但箱心最大向外回移 55.86 μm，上限为 50 μm。通过率 5/9。三次规划失败各只有一帧真实初态，九宫格标注未启动并保持该帧，数据文件不补帧。

同初态复测中，03、07 的偏移调整到 −118 mm，09 到 −142 mm，三条的腕部倾角均从 17° 调至 18°。04 首次接触阶段最大回移降至 1.37 μm。九条全部通过，其中 01、05 的首次接触回移稍有增加，仍在 50 μm 内。09 提前 0.36 s 收尾，九宫格在最后 11 帧保持其末帧并标注定格。以上为同条件回归结果，尚未评估新位姿上的成功率。

仿真控制器以 25 Hz 核对已知标签几何、遮挡和模拟相机 RGB，侧拨依赖箱体状态。独立的写实头部渲染以 30 Hz 从相同姿态生成，静态空景由实拍重建，按 0.600 m 桌距重新配准。实拍视野外的少量滚筒和支架由相邻表面纹理补足。机械臂、箱子、吸盘、遮挡和反光按每个物理状态计算。该批用于状态反馈控制和视觉数据检查，不代表纯视觉策略或真机成功率。

## 文件说明

| 文件 | 内容 |
|---|---|
| [K200-nine.mp4](../sim/results/adaptive9/K200-nine.mp4) | 每格 640 × 480，标题在相机图像外，九格按相同仿真时间从左至右、从上到下排列 |
| [report.md](../sim/results/adaptive9/report.md)、metrics.csv、diagnostics.json | 各次判定、肩腕距离上界、异常局部曲线和诊断 |
| plan.json、batch.json | 预先指定的种子、扰动范围、约束及全部原始判定 |
| 01 至 09 目录 | scene.xml、summary.json、detection.json、trajectory.npz、observations.npz、head.mp4、video.json，规划异常另存 failure.txt |
| replay.json | 使用同一场景、关节指令和阀信号从初态独立积分，核对 26 个记录字段和判定。静止初态只核对重置状态 |
| observations-check.json | 逐帧数据同步核验，取最接近三次确认、关阀和结束的五帧复查纸面、印刷对比度和可见性 |
| mosaic-check.json | 逐格核对源视频与成片亮度、时间戳、定格数量及尺寸 |
| K200-nine-data.zip | 本批全部输出。解压至同版本场景根目录，保留 sim/results 下相对路径才能从 XML 加载资产 |

`trajectory.npz` 记录 1 kHz 仿真，含时间秒、qpos、qvel、14 轴目标 ctrl、阀命令 valves、密封 sealed、压缩 compression、侧弯 lateral、接触和阶段索引。长度单位为米，转动关节单位为弧度。yaw 为模拟器展开后的世界偏航加 90°，初始世界偏航见 summary.json 的 initial_yaw_deg。时间步 i 的控制作用于 i 到 i+1。最后一帧没有后续动作。`observations.npz` 与无字头部视频一一对应，帧 n 取物理步 floor(n × 1000 / 30)，pts 是视频时间，tick 是物理步，time 是采样时刻。加载时可用 `numpy.load(path, allow_pickle=False)`。

已准备环境后，在 sim 目录可单独运行下列命令，无需重新采样。按需要将路径替换为实际批次目录。

```sh
../.venv/bin/python -m turn_box.batch_replay results/adaptive9
../.venv/bin/python -m turn_box.batch_report results/adaptive9
../.venv/bin/python -m turn_box.paired results/batch9 results/adaptive9
../.venv/bin/python -m turn_box.batch_render results/adaptive9 --only 4
../.venv/bin/python -m turn_box.mosaic results/adaptive9
../.venv/bin/python -m turn_box.batch_check results/adaptive9 --package
```
