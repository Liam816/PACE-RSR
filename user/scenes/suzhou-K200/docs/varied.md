# 15 kg 单面单转箱

本任务在 0.600 m 工位上复用同一个纸箱、流水线、机器人和头部相机。每条在箱体网格上贴一张面单。右手吸住另一侧的空白面，带载转向后关阀、逐排剥离。左手侧拨并换面。标签在吸附面的对面时，增加右手送回、左手再拨和换面。最后右手从侧面居中。箱子是自由刚体，控制器只发关节指令和阀位。

## 运行

在场景根目录执行。相对输出路径以 `sim/` 为起点，每批写入独立目录，已有目录不会被覆盖。

| 用途 | 命令 |
|---|---|
| 随机初态、随机动作，完整头部视频 | `./rollout.sh --film` |
| 分层随机九条，保存原速全程九宫格 | `./rollout-nine.sh --jobs 2` |
| 按种子 1 至 9 生成新布局 | `./rollout-nine.sh --entry diverse --seed 1 --jobs 2 --film --output results/diverse-check` |
| 另指定面组合顺序与初态区间的随机种子 | `./rollout-nine.sh --seed 1 --setup-seed 47 --jobs 2 --data-only --output results/shuffled` |
| 常规组，固定箱姿，连续种子 1 到 9 | `./rollout-nine.sh --pose-seed 42 --seed 1 --entry matched --jobs 2 --data-only --output results/test-matched` |
| 提前起转，同箱姿和动作种子 | `./rollout-nine.sh --pose-seed 42 --seed 1 --entry near --jobs 2 --preview --output results/test-near` |
| 从远端滚筒开始，过挡边再充分转动 | `./rollout-nine.sh --pose-seed 42 --seed 1 --entry far --jobs 2 --data-only --output results/test-far` |
| 从初态重放，核对轨迹数组并生成全长视频 | `./rollout.sh --output results/test-matched --verify --film` |
| 老版多标签侧吸对照 | `./rollout.sh --adaptive --film` 或 `./rollout-nine.sh --paired` |

## 初态、面序与动作

默认 `--entry diverse`。省略种子时独立生成动作起始种子和布局种子，在 `batch.json` 的 `first` 和 `setup_seed` 留档。复现时传回 `--seed` 和 `--setup-seed`。若只显式指定 `--seed`，按固定分层次序分配箱面与位置区间，位置、角度和动作由每条的连续种子生成。该模式的 `setup_seed` 为 null。失败保留原种子和轨迹。

- 箱体局部 ±X 为短面，±Y 为长面。四个吸附面、四个贴标面必须各自全部覆盖，至少六种吸附面与标签面组合。每组五条吸短面、四条吸长面。其中两条标签在对面，七条在相邻面。换面包含真实的箱体姿态变化和面单放置，起吸时还根据吸盘板法向与已密封杯的位置核验实际吸附面。
- 在右手能接近的九个区间内独立扰动 X、Y 和偏航。九个箱心按毫米取整后须互异，X 跨度至少 20 mm，Y 跨度至少 110 mm，偏航模 180° 后跨度至少 65°。每组九条还要有两只纸箱完全位于滚筒区。新批次给两个短面任务分配远端进场轨迹，X 取 1.352–1.361 m，Y 取 −0.447 至 −0.406 m，偏航取 −78° 至 −74°。按旋转后最靠近接缝的箱角判定是否完全在滚筒区。覆盖不够时在仿真前报错。所有路线仍由右手起吸，朝同一方向转动。区间和面组合为覆盖测试设计，未按实采分布标定。
- `--pose-seed` 用于固定箱姿回归，与 `diverse` 互斥。未指定入口且传入该参数时选用旧的 `mixed`，固定 −X 起吸、+Y 贴标。`matched`、`near` 和 `far` 也保留这组面，供单独研究动作差异。

旧版近端初始箱心 X 为 1.352–1.372 m，Y 为 −0.300 至 −0.226 m，偏航 −81° 至 −72°。远端 X 为 1.344–1.353 m，Y 为 −0.447 至 −0.406 m，偏航 −78° 至 −74°。两处来箱使用不同接近路径。近端先从箱角上方绕入，远端限制前段转角以避开挡边。这些区间适用于当前工具和 15 kg 任务。任意新初态仍可能因不可达、碰撞、密封不足或回摆超限失败。

## 桌沿与受控纠偏

通用红线为任一边悬出达到 100 mm，旧调用传入更宽的上限也不能放宽这条规则。15 kg 任务进一步要求整箱投影在桌内。每次积分后用箱体三轴半长和完整姿态计算四边余量，任一边小于 2 mm 即中止并保存失败。滚筒与转运桌的联合支撑边界来自场景的 `table_surface`。转箱期间不改箱体位姿、桌面尺寸、相机或底盘位置。

允许受控 +X 纠偏的阶段仅包括第一次左拨，以及对面标签路线附加的右手送回和第二次左拨。只累计该段指定手实际接触、另一手无接触、双阀关闭且无密封的物理步。每段正向增量不超过 60 mm，速度不超过 100 mm/s。扣除这些步的正向增量后，按历史最低 X 检查 0.05 mm 回摆上限。关阀卸压、接触中断、换手和最终居中仍受约束。

右手送回和居中从高处向外展开，在箱外下降，再水平接近。按 50 ms 间隔求末端位置与姿态的逆解。仿真运行中逐毫秒检查，越限即中止。归档时再通过 `checks.approach` 复核 14 个吸盘、工具硬件和 7 段臂体的碰撞几何与箱体的最近距离。每次重新入场的前 3 秒至少留出 100 mm，至第 4 秒预接触点全程不得触箱。该限值仅用于换手和居中入场。首次取箱和最终有意接触另验。

普通单箱任务在整批成功后自动输出初始箱姿和面单图，含 `--data-only`。九条分层任务的 `--film` 另输出桌沿复核图。这里的 `rollout-nine` 用一个箱型做多次试验。要按红框与 ±30° 约束复现九个实测箱型，使用 [rgbd9](rgbd9.md)。运行上表的 `results/diverse-check` 命令后，也可从场景根目录独立复核。

```sh
./rollout.sh --verify --jobs 2 --output results/diverse-check
(cd sim && ../.venv/bin/python -m turn_box.table_audit results/diverse-check --require-inside)
(cd sim && ../.venv/bin/python -m turn_box.setup_audit results/diverse-check)
```

- `setups.png` 和 `setups.json` 展示初始箱姿、抽离时实际吸附面、标签面和最朝向相机的侧面顺序。超过九条的批次从第二页起使用 `setups-02.png` 等文件名。面序按侧面法向与相机方向的水平夹角最小值计算，不能代替面单可见性检测。
- `table_margins.npz` 的 `margins_m` 逐毫秒记录 −X、−Y、+X、+Y 的有符号余量，正值在桌内。`table-audit.json` 和 `table-audit.png` 从存档场景和轨迹重新投影碰撞箱八角及可见箱体网格，取更小余量。垂直接触、最小底面高度另列。检测覆盖物理采样时刻，不对步间插值。
- `summary.json` 的 `motion` 是原始抽样，`planned_motion` 是规划参数，`transitions` 记录交接姿态。`raw_forward_mm` 是含纠偏的最大 +X 行程，`correction_mm` 是获准的累计正向增量，`max_outward_mm` 是剩余回摆峰值。

## 轨迹和接触

- 初次 J5 单轴翻腕 168.1°–171.9°，与带载时额外逆时针转 10°–29° 分开采样。后者通过七轴逆解约束实际 J5，保持规划的吸盘位置和面法向。实际开关阀角差还包含最后接近和压紧。
- 吸附中心沿箱面的原始偏置分三个区间，−60 至 −54、−39 至 −33、−24 至 −14 mm。短面按桌沿余量向面中心收敛，长面另偏移 −40 mm。另采样高度、板面倾角、接近角误差、密封残差、13–15.5 mm 目标预压、向内补偿量、停留时间和抽离曲率。每杯都必须由物理接触形成完整唇缘密封。控制器不指定杯号。前 160 ms 连续有效且运输全程至少 12/14 杯，三排均有密封。关气后单杯可以依次脱开，接触仍能被动压缩。
- 纸箱按 15 kg 均匀载荷计算惯量，目标是在桌上滑动和旋转。每杯轴向刚度 1600 N/m，横向 1160 N/m，阻尼分别为 10 和 6 N·s/m。被动接触摩擦系数 1.05，台面 0.20。负压收缩力与拉脱上限分别建模。按 45 kPa、有效面积系数 0.65、唇缘半径 20.15 mm，满压单杯上限约 37.3 N，剪力系数上限取 0.69。拉力与剪力合成利用率超过 1 时撤销该求解步，释放超载杯并在相同指令下重算。以上是假设，需实测负压、真空衰减、压缩力和拉脱力标定。不能据此判断真机能否悬空搬运 15 kg。
- 旧版固定吸附面入口会在状态副本上预估吸转回摆，必要时比较另一种时长。长面标签的右手居中最多评估三条候选并记录选择结果。不会更换初态或失败后重抽种子。保留单次右阀、另一只手高于箱顶至少 100 mm、仅侧面接触、剥离位移小于 3 mm 和逐毫秒的几何检查。
- 关阀对应换手，单目标识别在最终拨正阶段。用仿真位姿投影和可见性辅助 25 Hz 的 RGB 纸面与对比度检测。连续三帧识别同一面单且满足[最终拨正偏好](rollout-alignment.md#最终拨正偏好)后允许回位，末态再次核验。默认 Y 向居中误差 ≤ 5 cm，箱体偏航误差 ≤ 5°。这是已知状态辅助的仿真策略，仍需要额外验证纯视觉策略。

## 数据与复核

每条包含场景、检测、验收和 1 kHz 轨迹。每批 `batch.json` 保留所有结果，训练前按 `success` 筛选。命令执行成功只表示完成采集。物理或视觉验收失败也会留下对应轨迹和原因。`--film` 生成全长 `head.mp4` 和 30 Hz 观测，按 `tick` 对齐。多条合成 `grid.mp4`，原速 1×、30 fps，第一帧同时起播。先结束的格子标为“定格”，保留末帧到最后一条结束。`grid.json` 记录每格源帧的物理时刻及逐帧核验结果。

仅显式选用的旧版 `--preview` 按统一时钟从首帧取到最后一条结束，3 倍速播放，短轨迹冻结末帧。每格显示当前密封数、累计转角、桌沿余量和任务阶段。`preview-video.json` 记录原始时间索引。请勿直接把压缩时间的审阅片当作训练帧。

在 `sim/` 下可用以下命令生成离线交互图和同种子的原速配对片段。配对片段取 10–22 秒，按 15 fps 采样。

```sh
../.venv/bin/python -m turn_box.varied_report results/test-matched results/test-near results/test-far --out results/turning-review.html
../.venv/bin/python -m turn_box.paired_grip results/test-matched results/test-near results/timing-pairs.mp4
../.venv/bin/python -m unittest turn_box.test_setups turn_box.test_scene turn_box.test_adaptive turn_box.test_parcel turn_box.test_heavy turn_box.test_varied turn_box.test_table constraints.test_turn_box constraints.test_clearance
```

12 月 21 日三组实采共 61 段，开阀期间右臂 ΔJ5 的第 10、50、90 百分位为 −27.7°、−19.2°、−11.4°，持续时间为 5.27、6.00、6.83 秒。手爪水平转过 30° 时，腕部 TCP 的 +Y 净位移分别约 75、129、186 mm。12 月 23 日可观察到关阀后的继续换面。实采只有整手阀位，无法直接标定单杯状态。

## 双臂轨迹图

`scene.json` 的 `rollout.auto_arm_paths` 默认为 `true`，适用于 K200 的新采集和续跑。每个批次在结果目录保存两个文件。

- `arm-paths.html` 是可离线查看的 3D 轨迹。实线表示左臂，虚线表示右臂。可切换双臂、单臂，选择末端 TCP、吸盘中心、J1 至 J7 的关节中心或全部轨迹，用勾选框叠加对比，按“单看”隔离某一条。拖动视图旋转，滚轮缩放，双击复位。时间条按仿真时刻对齐，先结束的轨迹停留在末态。
- `arm-paths.png` 用相同比例并排展示左右臂 TCP 的空间路径，并列出每条轨迹的时长和双臂路程。两份图按批次内编号使用 [PALETTE](../sim/arm_paths/__init__.py) 的十种颜色。同一条的左右臂同色，第 11 条复用第 1 条的颜色，以此类推。

坐标以 MuJoCo 世界系的毫米表示。每毫秒用实测 `qpos` 正向解算 `TCP_Link_L/R` 和七个关节中心，吸盘中心来自 `pads`。按全部物理采样计算路程。简化显示时保留首末帧，逐毫秒检验按时间线性插值后的三维误差不超过 0.5 mm。肩部 J1、J2 的旋转中心固定，腕部 J5、J6、J7 的中心重合。位置轨迹只描述关节中心的移动，角度变化仍以原始关节数据为准。

`--arm-paths` 和 `--no-arm-paths` 可单次覆盖偏好。关闭 KVDB 不会关闭轨迹图。仅复核时默认跳过，可加 `--arm-paths` 补画。已有 `trajectory.npz` 和 `scene.xml` 的单条或批次可在 `sim/` 下直接运行 `../.venv/bin/python -m arm_paths results/<批次名>`。旧版 `rollout-legacy` 在保存采集结果时直接使用内存中的 1 kHz 数据生成图。

## 多轨迹 KVDB

`scene.json` 的 `rollout.auto_kvdb` 默认为 `true`。在场景根目录执行 `./rollout.sh` 或 `./rollout-nine.sh --seed 1 --jobs 2` 即可。单次跳过使用 `--no-kvdb`。`--data-only` 省去审阅片，仍会生成 KVDB 需要的两路相机数据。只采物理轨迹可用 `--data-only --no-kvdb --no-arm-paths`。单独 `--verify` 只重放，已有批次需补导时用 `--verify --output <目录> --kvdb`。完整批次通过验收后写入 `sim/results/kvdb/marvin_<批次名>_kvdb/`。若有失败，保留完整物理结果并停止导出，避免给失败轨迹填写成功标签。

标签序列化在单独的 Python 进程中运行。优先使用 `KV_PY` 指定的解释器，其次查找场景下的 `.runtime/kvdb/bin/python` 和已有的 Conda `quic` 环境。新机器上若没有这些依赖，可在场景根目录按本次验证过的版本安装一次。以下安装需要访问软件包源。

```sh
python3.11 -m venv .runtime/kvdb
.runtime/kvdb/bin/python -m pip install -r config/kvdb-requirements.txt
```

从 `psr` 启动时会准备仿真环境。若要在干净工作区直接运行下列 Python 模块，先在场景根目录执行 `./setup.sh`，然后在 `sim/` 下运行 `sh photo/build.sh` 构建渲染器。在无编译器的 Apple Silicon 交付环境可按 `rollout.sh` 使用随包预编译库。

下列命令在 `sim/` 下运行，将已有九条和新采四十条分成两个独立数据集。输入批次目录的名称可替换，目标目录须不存在。

```sh
export PATH="$PWD/../.venv/bin:$PWD/../.runtime/ffmpeg/bin:$PATH"
python -m turn_box.kvdb_dataset results/setup9-1x results/kvdb/marvin_k200_setup9_kvdb --expect 9 --render-missing
python -m turn_box.collect_set results/diverse40 --first 2026122400 --layout-seed 20261224 --count 40 --jobs 4 --no-kvdb
python -m turn_box.kvdb_dataset results/diverse40 results/kvdb/marvin_k200_diverse40_kvdb --expect 40 --render-missing
```

- `collect_set` 对每组九条独立打乱面组合和位置区间。最后四条覆盖四个吸附面，其中一条对面贴标。全批共 22 条吸短面、18 条吸长面，9 条需要对面换手。首次尝试的运动种子为起始种子加零基序号。若失败，保留面组合与位置区间，将种子递增 40，重新采样箱姿和动作。默认每个位置最多尝试十次。全部尝试记录在 `attempts/`，实际通过的是编号子目录。成功率按总尝试次数计算。
- `--resume` 只接受相同的采样计划。若某个位置已达到上限，可提高 `--max-attempts` 后续采。未完成的目录需要先另存。已完成轨迹不会重新生成。
- `--render-missing` 复用已有的无字幕主视角视频，对缺少的视频逐帧渲染。主视角使用真实感分支的 `photo.render.Camera`，前鱼眼使用标定光学渲染器 `optics.Render`。两路均为 640 × 480、30 fps，取样物理步为 `floor(i × 1000 / 30)`。原始轨迹、场景、观测与头部视频均校验哈希。导出检查每条的箱姿、密封、实际吸附面、换手净距、居中验收、时钟和回摆结果。
- 每包一个 `data.kvdb`，按轨迹顺序交替写入 `top/0000`、`fisheye_1/0000` 等视频键。`data.kvdb.cache` 指向各载荷的长度字段。导出时全量解码视频计数，再逐项回读键和载荷校验。`label.pkl` 是 LZ4 压缩的轨迹列表，每条索引从 0 重新计数，29 个字段逐值回读。关节状态和控制目标来自不同物理数组，气阀反馈采用仿真数字输出。TCP 在采集底盘坐标系下表示。每条的箱姿、贴标面、吸附面、朝向顺序、种子和轨迹哈希见 `conversion_meta.json` 的 `simulation.episodes`。随包 `model/` 固定采集模型。

## 分层回归

`--entry diverse --seed 1` 的首组九条箱心横跨 X 32.1 mm、Y 190.8 mm。六种吸附与贴标组合共出现七种朝向相机的面序。03 和 07 转动约 248° 和 250°，其余七条转动约 154° 至 171°。11 次右手入场的展开和下降阶段最小净距 135.1 mm。碰撞箱与可见网格逐毫秒复核共 796,286 个采样点，最小桌沿余量 8.71 mm。九条全部通过。这组种子用于开发回归，不能据此估计任意新布局的成功率。

## 固定初态历史回归

在 `--entry near --pose-seed 42 --seed 1` 的连续 9 条动作中，原始采样与旧批次 `near9` 逐项相同。旧批次 9 条均有悬出，最大悬出 156.83 mm。新批次 `table9` 通过 9 条，706,859 个物理采样时刻均无悬出，最小余量 12.70 mm，最终余量 53.25–58.18 mm。右手吸转约 67°，两手无吸附的后续转动约 94°，总转角约 163°。这批数据只反映一个固定初始箱姿下的动作差异。水平投影未越界与垂直方向连续接触是两项独立指标。该批次底面与桌面的最大瞬时竖直间隙为 0.054 mm。以上数字只用于仿真回归。
