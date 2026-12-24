# PACE-RSR · PSR

PSR 是 PACE-RSR 的命令行简称。项目面向 Real2Sim2Real，把可复用的仿真组件与各工位的模型、数据和策略分开。首个用户场景是 [suzhou-K200](user/scenes/suzhou-K200/README.md)。

**仅供内部使用。** 本仓库包含机器人 CAD、真实采集视频、人员影像和离线二进制包。完整仓库及其 Git 历史都应保持私有。运行仿真不会向真机下发命令。

## 第一次运行

从仓库根目录执行。命令行需要 Python 3.9+，仿真使用随附的 CPython 3.13 离线包。当前离线包适用于 Apple Silicon 和 macOS 26+。首次启动会检查文件摘要、安装场景依赖并编译 CPU 相机，缺少编译器时使用预编译库。

```sh
./psr list
./psr show suzhou-K200
./psr run suzhou-K200
```

默认在 6.5 秒采样，生成[四视角预览](user/scenes/suzhou-K200/sim/results/preview-reference.png)和[同一时刻的物理数据](user/scenes/suzhou-K200/sim/results/preview-reference.json)。上排是工位全景与俯视，下排是头部与前鱼眼。输出在场景自己的 `sim/results/` 下，刚体结果另存到 `rigid/`。同时运行同一个场景的多个写入任务可能覆盖中间结果，请串行运行。

| 任务 | 命令 |
| --- | --- |
| 预览指定时刻 | `./psr run suzhou-K200 preview --profile quality -- --at 8.4` |
| 24 秒自由仿真、逐杯测试与三维回放 | `./psr run suzhou-K200 simulate -- --strict` |
| 关闭形变做刚体对照 | `./psr run suzhou-K200 simulate -- --cup-deformation off --strict` |
| 从实拍数据重建轨迹 | `./psr run suzhou-K200 replay` |
| 自由转箱视频 | `./psr run suzhou-K200 render -- --layout free --strict` |
| 实拍与仿真六宫格 | `./psr run suzhou-K200 render -- --layout six-view --strict` |
| 实时双相机 | `./psr run suzhou-K200 live -- --open` |
| 采集一条 15 kg 转箱轨迹 | `./psr run suzhou-K200 rollout -- --seed 1 --entry diverse --data-only` |
| [九种 RGB-D 实测箱体，主相机对齐和九宫格](user/scenes/suzhou-K200/docs/rgbd9.md) | `./psr run suzhou-K200 rgbd9` |
| 全部原版复现任务 | `./psr run suzhou-K200 all` |

`--` 之后的参数原样交给场景脚本，保留原入口的相对路径规则。K200 的 `--dataset` 相对场景根目录，rollout 的 `--output` 相对场景的 `sim/`。采集结果要看 `batch.json` 的 `passed` 和各条的 `success`。K200 新采集默认按批自动保存双相机 KVDB 和 3D 双臂轨迹图，分别可用 `--no-kvdb` 和 `--no-arm-paths` 单次跳过。KVDB 导出需要带 NumPy、PyArrow 和 LZ4 的 Python，详见[采集说明](user/scenes/suzhou-K200/docs/varied.md)。

## 两层如何协作

| 位置 | 职责 |
| --- | --- |
| [foundation/scene.py](foundation/scene.py) | 读取场景清单，检查任务脚本和渲染参数，在独立进程中运行任务 |
| [foundation/physics](foundation/physics) | MuJoCo 状态初始化、步进、控制序列回放、直线与径向限位 |
| [foundation/rendering](foundation/rendering) | Embree CPU 光线追踪、MJCF 几何与蒙皮、透视与鱼眼光学、静态光路缓存 |
| [foundation/video.py](foundation/video.py) 和 [validation.py](foundation/validation.py) | 视频编码、轨迹检查与违规报告 |
| [foundation/runtime](foundation/runtime) | 共享离线依赖、版本锁、文件摘要和原生库安装 |
| [user/scenes/suzhou-K200](user/scenes/suzhou-K200) | URDF、工位与纸箱、吸盘接触、标定、任务控制、实采输入、专用着色和验收基准 |

依赖方向为用户场景调用 foundation。共享代码不读取工位名、模型路径或实采数据。共享安装包只保存一份，每个场景各自生成 `.venv/`、`.runtime/`、`sim/work/` 和 `sim/results/`。原有 K200 场景脚本仍可从场景目录直接运行。

## 调整画质

在 [scene.json](user/scenes/suzhou-K200/scene.json) 的 `rendering.profiles` 中定义预设，修改 `rendering.default` 可设置默认值。优先级依次为 `--profile`、环境变量 `PSR_PROFILE`、场景默认值。每个预设只覆盖它声明的字段。

| 配置 | 含义 |
| --- | --- |
| `reference` | 沿用各任务原有参数，用于严格回归 |
| `fast` | 每像素 1 个样本，每样本 1 条阴影射线，关闭缓存 |
| `quality` | 每像素 4 个样本，每样本 4 条阴影射线，关闭缓存 |

配置作用于标准相机。固定标定的写实主视角、实拍回放的专用腕部着色、控制器的标签检测和 KVDB 传感器保留各自参数。预览按预设分别保存。完整视频沿用原文件名，非基准设置会改变画面摘要。工位间距、吸盘参数和步长在 [config/v1.json](user/scenes/suzhou-K200/config/v1.json)，修改这些量后应重新检查控制器时序与物理约束。

## 增加场景

```sh
./psr new my-arm
./psr run my-arm
./psr run my-arm --profile quality -- --steps 300
```

命令将[最小单摆示例](templates/mjcf)复制到 `user/scenes/my-arm/`。替换 `sim/model.xml` 和 `sim/run.py` 即可接入自己的模型与控制逻辑。场景目录名就是 ID，添加或移除场景无需修改框架注册表。更多接口说明见[开发指南](foundation/README.md)。

## 验证

```sh
./psr run suzhou-K200 setup
scene=user/scenes/suzhou-K200
PSR_LIBRARY_DIR="$scene/sim/work" "$scene/.venv/bin/python" -m unittest discover -s tests -v
(cd "$scene/sim" && ../.venv/bin/python -m unittest constraints/test*.py turn_box/test*.py)
```

命令行测试可单独用 `python3 -m unittest discover -s tests` 运行，缺少依赖时跳过原生测试。K200 的 [迁移验证](user/scenes/suzhou-K200/docs/psr-validation.md) 记录了回归范围和复查方法。
