# suzhou-K200 · 双臂转箱

这是 [PACE-RSR](../../../README.md) 的首个完整业务场景，来源为 K200-Sim 的 `feature/photorealism` 分支，提交 `7c94cc3cab4362784012e5c7beca30b6e1b9ddd0`。以下脚本命令都在本目录执行。需要完整 PACE-RSR 工作树中的共享引擎和运行包。

在 PACE-RSR 根目录运行 `./psr run suzhou-K200` 可生成 [6.5 秒四视角预览](sim/results/preview-reference.png)。用 [scene.json](scene.json) 定义任务和渲染偏好，用 [config/v1.json](config/v1.json) 设置工位与吸盘物理量。渲染配置保留 `reference` 时沿用各任务的原始采样设置。


这一版将 0.600 m 工位的自由仿真、实拍配准、逐杯形变、相机渲染和六宫格合成放在同一个 Git 仓库。默认用随附模型和 12 月 23 日采集输入，从头生成场景、轨迹与视频。Mac 随附离线依赖。Linux 可以使用本地 wheel 目录或联网安装锁定的依赖。跨平台渲染、十箱批采和离线重渲见[生产指南](../../../foundation/production.md)。

## 头部主视角真实感分支

运行 `./render-head.sh` 生成 [三列同步对照视频](sim/results/dec23/photorealism/K200-head-three.mp4)。三列依次为实拍、v1.0 和优化版。优化版使用实拍重建的固定背景，双臂、吸盘与纸箱沿用 v1.0 动作逐帧渲染。详见 [实现与复查](docs/photorealism.md)。

## 旧版双臂示例（仅用于复查）

运行 `./rollout-legacy.sh`，由状态反馈控制器操作双臂吸持、转箱并将标签面拨正。查看 [审阅视频](sim/results/rollout/K200-rollout.mp4) 和 [观测与动作格式](docs/rollout.md)。

## 新转箱轨迹

默认任务使用 15 kg 纸箱，每条只有一张面单。九条一组，分别随机采样箱心、偏航和动作，右手从 5 个短面和 4 个长面起吸，吸附面和标签面各覆盖纸箱四侧。抽离前至少 12/14 杯持续密封。标签在对面的两条会增加换手。右臂重新入场时先向外让开，在箱外下降，再水平接近。

任一边悬出 100 mm 即判失败。15 kg 任务每毫秒检查箱角，距桌沿不足 2 mm 就中止，保留失败记录。向桌内纠偏仅限指定手臂在关阀、无密封、单手接触时执行。

运行 `./rollout.sh --film` 生成单条头部视频和物理记录。运行 `./rollout-nine.sh --jobs 2` 生成随机九条和 30 fps 原速九宫格。每组至少两箱完全落在滚筒上。指定分层初态种子使用 `./rollout-nine.sh --entry diverse --seed 1 --jobs 2 --film --output results/diverse-check`。详见[随机动作与重载验收](docs/varied.md)。

K200 的新 rollout 默认同步导出这批数据的 Marvin v3 KVDB。场景开关是 `scene.json` 中的 `rollout.auto_kvdb`。单次跳过用 `--no-kvdb`，只复核现有数据时需显式加 `--kvdb` 才会导出。批量导出见[多轨迹 KVDB](docs/varied.md#多轨迹-kvdb)，旧版单条入口见 [KVDB 导出](docs/turn_box.md#kvdb-导出)。标签序列化需要能加载 NumPy、PyArrow 和 LZ4 的 Python。

每个新批次还会在结果目录生成 [3D 双臂轨迹图](docs/varied.md#双臂轨迹图)。打开 `arm-paths.html` 可旋转、缩放、筛选和回放，`arm-paths.png` 可直接预览。场景开关 `rollout.auto_arm_paths` 与 KVDB 独立，单次跳过用 `--no-arm-paths`。

## 多箱型批量采集

运行 `./tenpack.sh` 采集 10 种箱型各 20 条完整轨迹，默认保存双相机 KVDB、起点与面单分布、全部及分箱型 3D 轨迹。参见[十箱采集与断点续跑](docs/tenpack.md)。

运行 `./rgbd9.sh`，按箱分层随机布置起点，靠钢桌的短面两个端点都在接缝 ±30 cm 内。正放、顺倾、逆倾各三箱，偏角不超过 30°，面单覆盖四个侧面。完成侧吸、转出面单、拨正、回位，导出主相机九宫格、双臂 3D 轨迹与双相机 KVDB。默认种子为 2468，可先用 `./rgbd9.sh --layout-only --seed 2468` 查看[起点与面单分布](docs/rgbd9-positions.png)。详见[采样、动作生成和复现校验](docs/rgbd9.md)。

## 多标签回归实验

`./rollout.sh --adaptive --film` 保留旧的单条六宫格。详见[旧转箱约束与复现方法](docs/turn_box.md)。

运行 `./rollout-nine.sh --paired`，用上批九条的相同初态复测自适应抓取，生成[头部九宫格视频](sim/results/adaptive9/K200-nine.mp4)和[前后对比](sim/results/adaptive9/compare.md)。只跑旧版自适应策略可用 `./rollout-nine.sh --adaptive`，复现原始固定抓取用 `./rollout-nine.sh --fixed`。[连续试验与数据说明](docs/batch9.md)包含种子、判定、同步方式和复查命令。

## 一键复现

**适用 Apple Silicon 原生环境，macOS 26 或更新版本。** 使用可写的本地文件夹，建议至少预留 5 GB。系统需要可用的简体中文字体。默认自动发现苹方和系统数字字体，缺苹方时可用 `CJK_FONT` 指向简体中文字体。所有仿真与渲染均在 CPU 上运行。

在 Finder 双击 **一键复现.command**，或在场景根目录执行

```sh
./reproduce.sh
```

首次运行会校验输入、解包 Python 3.13.11 和 FFmpeg 8.0.1、离线安装锁定的 10 个 Python 包、构建渲染器，再完成两套仿真和验收。系统首次加载原生库可能需要几分钟。默认前台运行，完成时终端显示「全部请求项通过」，双击入口还会打开输出目录。已有结果会在选中模式的目录中更新。运行出错会返回非零状态，请以本次退出状态与报告为准。

| 直接查看的文件 | 内容 |
| --- | --- |
| [六宫格对照视频](sim/results/dec23/K200-six-views.mp4) | 2560 × 1440，30 fps，2,033 帧，约 67.77 秒 |
| [第 511 帧](sim/results/dec23/comparison.jpg) | 17.00 秒吸持转向的完整六宫格 |
| [自由转箱](sim/results/K200.mp4) | 24 秒整机和俯视，25 fps，600 帧 |
| [双相机](sim/results/dual-camera.mp4) 和 [吸盘特写](sim/results/cups.mp4) | 24 秒相机同步与六组接触慢放 |
| [三维回放](sim/results/index.html) | 拖动时间轴、按 5 检查单杯形变，离线可用 |
| [自由仿真核验](sim/results/verification.json) 和 [六宫格核验](sim/results/dec23/verification.json) | 动力学、视觉、时长及文件校验记录 |
| [整次运行报告](sim/results/run-all-all.json) | 各步骤耗时及与原成品的 SHA-256 对照 |

上述文件在运行后生成。Git 只保存源码、资产、依赖、实采输入和回归参考值，不保存这些成品或预先计算的箱体轨迹。

### 六宫格布局

| | 左 | 中 | 右 |
| --- | --- | --- | --- |
| 上 | 实拍头部高清 | 仿真头部高清 | 仿真第三人称 |
| 下 | 实拍前鱼眼 | 仿真前鱼眼 | 仿真右手吸盘 |

## 两个工况的区别

- **自由仿真**使用 14 轴控制和 MuJoCo 接触求解，箱体有六个自由度。桌板近边至底盘前沿为 0.600 m，肩高 0.940 m。控制周期 1 ms。24 秒转角基准为 179.937°。
- **实拍重建**使用内置的同一条采集，重新追踪纸箱和配准工位。肩高为 1.324 m，桌距由实拍估计。双臂和纸箱按测量边界运动，独立求解各杯接触与形变。转角基准为 177.467°。这段适合评估画面及交互时序，不能据此判断自由控制能否完成转箱。

两手各 14 颗吸盘，默认开启 84 个形变自由度。关阀按卸压曲线减小负压，接触仍可造成压缩和侧弯。固定工位 7.84–9.00 秒的释放检查覆盖残余接触、箱体位移与回弹。

## 常用命令

| 任务 | 命令 |
| --- | --- |
| 生成四视角预览 | `./reproduce.sh --mode preview --at 6.5` |
| 只准备环境，检查模型 | `./setup.sh` |
| 只跑 24 秒动力学、逐杯测试和回放 | `./reproduce.sh --mode simulate` |
| 关闭形变，复跑 24 秒刚体对照 | `./reproduce.sh --mode simulate --cup-deformation off` |
| 只重建采集状态，跳过渲染 | `./reproduce.sh --mode replay` |
| 仅生成 24 秒视频和回放 | `./reproduce.sh --mode render --layout free` |
| 仅从原始输入生成并检查六宫格 | `./reproduce.sh --mode render --layout six-view` |
| 检查已有全部成品 | `./reproduce.sh --mode verify` |
| 仅检查六宫格，要求文件哈希也一致 | `./reproduce.sh --mode verify --layout six-view --strict` |
| 实时查看双相机 | `./reproduce.sh --mode live --open` |

`render` 每次都会重算相应状态。只检查已有输出时用 `verify`。同一副本请串行运行，需要并行时使用不同副本。刚体输出写入 `sim/results/rigid/`。刚体工况使用配套的控制节拍，24 秒部分只生成轨迹和三维回放，变形特写和自由工况视频仅在弹性模式生成。刚体采集回放可用 `--layout six-view --cup-deformation off`。

维护者可运行 `./scripts/clean-test.sh`。脚本从当前 Git 提交克隆到新的临时目录，使用空 HOME 和系统 PATH，依次复现默认全流程、实时相机内存测试、刚体仿真与刚体采集状态。最后检查 Git 工作区是否干净。脚本打印结果目录，保留复测文件。此项需要 Git。

默认通过标准包括物理、相机与视频的一致性。不同编译器、字体或 CPU 可能改变文件哈希，报告会逐项列出差异。`--strict` 对有旧版基准的文件额外要求字节相同。只有弹性六宫格有旧成片基准。

## 配置与维护

- [配置](config/v1.json) 包含默认运行方式、形变开关、内置数据位置和工位物理量。优先级为命令行、环境变量、配置文件。可用 `K200_CUP_DEFORMATION=0` 关闭形变。`K200_DATASET` 或 `--dataset` 可选择同一条录制的另一份输入。经入口传入的相对路径以场景根目录为准。
- [模型与转换](docs/assets.md) · [运行包和维护](docs/runtime.md) · [实拍数据与回归](docs/capture.md) · [吸盘与工位参数](docs/physics.md) · [查看器](docs/viewer.md) · [原版验收记录](docs/validation.md)
- 原仓库的 v1.0 验收数据随场景保留。更改物理或光学参数后，原有回归检查可能报警。请在独立分支保留变化，避免覆盖原基准。

**本地内部使用。** 仓库含真实采集中的人员、办公环境、机器人模型和二进制依赖。不要将仓库、归档或视频直接公开。第三方来源和随附声明见[运行包说明](docs/runtime.md)及[FFmpeg 说明](../../../foundation/runtime/ffmpeg.md)。
