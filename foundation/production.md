# 跨平台部署与离线数据生产

在仓库根目录执行下列命令。示例使用首个完整场景 `suzhou-K200`。其他场景采用同一套部署、后端和执行配置，采集参数由各自的任务定义。

## 选择执行环境

| 平台 | 执行环境 | 渲染 | 编码 |
|---|---|---|---|
| macOS 26+，Apple Silicon | 随附 CPython 3.13 和离线包 | Embree | x264 |
| Linux x86-64，glibc 2.28+ | CPython 3.11、venv、C++17、ffmpeg、ffprobe | Embree | x264 |
| Linux 加 NVIDIA 驱动 | 同上，另需 CUDA Toolkit、OptiX 头文件、libcuda 和 libnvoptix | Embree 或 OptiX | x264 或显式指定 NVENC |

仿真、控制器、接触检测和 1 kHz 重放都在 CPU 运行。OptiX 加速射线求交、可见性和着色。镜头后处理、视频编码、KVDB 序列化分别计时。双目生产按轨迹分卡，每个进程顺序处理同一条轨迹的两路相机。不要按卡数线性外推整批速度。

### 在 Mac 打包已提交的单场景

```sh
python3 scripts/pack_scene.py suzhou-K200 --include-reference --dry-run
python3 scripts/pack_scene.py suzhou-K200 --include-reference -o /tmp/pace-k200.tar.gz
```

脚本从当前 HEAD 读取框架和场景，排除 macOS 专用依赖、虚拟环境、历史结果和工作目录。可选的参考文件由场景的 `config/portable-inputs.json` 声明。包内 `portable-manifest.json` 记录提交、参考文件大小、摘要以及是否有已知基准可核验。K200 建议带上参考文件，避免在另一平台重新拟合实拍基准。包内含私有采集数据，只能放在授权的内部环境。已有工作树时可直接进入下一步。

### 在 Linux 安装

将包解到独立目录。请优先使用有足够空间的本机数据盘。大批量生产还会写入候选失败记录、原始轨迹、重放证据、视频、KVDB 和 ZIP，先检查磁盘空间、文件锁、原子重命名和硬链接。共享盘出现持续 I/O 阻塞时暂停新增任务。

```sh
export PSR_PYTHON="$(command -v python3.11)"
./psr run suzhou-K200 setup --backend embree
./psr doctor suzhou-K200 --backend embree
```

安装过程校验 Linux wheel 哈希，在场景内创建 `.venv` 和独立的 `.runtime/kvdb`。离线安装可指定 `PSR_WHEELHOUSE`，目录应包含 [主锁文件](runtime/requirements-linux-x86_64.lock) 和场景的 `config/kvdb-linux-x86_64.lock` 所列依赖。可显式设置 `KV_PY` 使用已有的标签环境。视频工具可以用 `PSR_FFMPEG_DIR` 指定。生成中文标注拼图时需安装中文字体或设置 `CJK_FONT`。

### 可选的 NVIDIA 路径

```sh
export CUDA_HOME=/usr/local/cuda
export OPTIX_ROOT=/opt/optix
./psr build-optix suzhou-K200
./psr doctor suzhou-K200 --backend optix --devices 0 --probe
```

编译使用 OptiX 9 头文件和 compute_75 目标，详情见[插件说明](rendering/backends/optix/README.md)。通用相机和场景材质通过同一插件加载。命令只读取该场景声明的 `optix_materials` 扩展路径。需要硬件编码时，给 doctor 同时传 `--encoder nvenc` 验证 FFmpeg 实际编码一帧。插件或编码器不可用时显式请求会失败。

八卡实测前先确认设备空闲。下面的自检给每张卡分配一个进程，检查渲染稳定性和几何变换，返回逐卡报告。任意卡未完成都会以失败退出。

```sh
K=user/scenes/suzhou-K200
PSR_DEVICES=0,1,2,3,4,5,6,7 "$K/.venv/bin/python" \
  -m foundation.rendering.backends.optix.smoke --library-dir "$K/sim/work" --timeout 120
```

## 本机设置与资源边界

`--profile` 选择画质，`--runtime` 指定机器配置。两者和场景的任务验收条件独立。以下 JSON 可存放到场景目录的 `runtime.local.json`，该文件由 Git 忽略。

```json
{
  "backend": "optix",
  "devices": [0, 1],
  "encoder": "x264",
  "physics_workers": 2,
  "render_workers": 2,
  "render_threads": 2,
  "encoder_threads": 1
}
```

- 命令行覆盖环境变量，环境变量覆盖 JSON，未指定的键采用默认值。每个配置键也可写作大写的 `PSR_*` 变量，例如 `PSR_DEVICES=0,1`。配置文件也可由 `PSR_RUNTIME` 指定。
- `auto` 只在 Linux 已编译插件且明确提供设备列表时选用 OptiX。其余情况选用 Embree。显式选择 OptiX 且没有列出设备时只用逻辑卡 0。设备编号服从 `CUDA_VISIBLE_DEVICES`，调度器用物理 UUID 做本机互斥。
- tenpack 引擎和带探测的 doctor 默认拒绝繁忙设备。只有在明确获准共享设备时才临时设置 `PSR_ALLOW_BUSY_GPU=1`。此开关不绕过 PSR 的互斥锁。直接使用底层渲染 API 或独立的对比脚本时，由调用者负责设备分配。
- `cpu_limit` 和 `memory_limit` 使用 0 到 1 之间的比例。Mac 经 psr 启动的默认值均为 0.70。Linux 需要显式设置。批调度器发现整机已超过任一阈值时暂停派发，恢复后再继续，运行中的任务会完成。此机制不保证瞬时硬上限，也不限制同机其他应用或独立命令。整机已超限时不要启动批量任务。
- `--jobs` 和 `--render-jobs` 分别指定物理和渲染并行度。先以少量进程测量常驻内存、磁盘和吞吐。每个渲染进程还使用独立的编码及 CPU 线程预算。资源采样、设备、进程、耗时、暂停和重试记录在批目录的 `execution.jsonl` 中。

## K200 分阶段生产

以下路径相对于场景的 `sim/`。同一输出目录只能有一个生产任务。保持在 `results/` 下一级目录，确保 MJCF 相对路径有效。

### 1. 采集与验证

```sh
./psr run suzhou-K200 tenpack --backend embree -- \
  --folder results/physics --jobs 2 --suction-recovery-ratio 0.10 --no-kvdb --no-arm-paths
```

10 箱各 20 条，恢复比例以验收通过的槽位计算。默认保留 8 条 partial、8 条 regrip、4 条 retry。最终居中允许 0.05 m、偏航允许 5°。失败尝试不占成功配额。为保留可重复性，采集时记录种子、动力学、恢复计划和终态容差。重新做全量积分校验时在原采集主机使用同一命令并追加 `--verify`。

### 2. 只读已有轨迹，独立渲染

```sh
./psr run suzhou-K200 tenpack --backend optix --devices 0,1 -- \
  --render-from results/physics --folder results/sample --only 157 125 23 --no-kvdb
```

源目录必须具备成功记录、场景、轨迹和已通过的重放证据。程序检查来源和摘要，将数据独立复制到新目录，在同一 30 Hz 时钟下渲染 `top` 与 `fisheye_1`。子集只生成视频与观测，不能作为 200 条的 KVDB 发布。已有历史视频不参与重新渲染。对齐检查与计时见[场景基准说明](../user/scenes/suzhou-K200/sim/photo/optix/README.md)。

### 3. 完整双目与 KVDB

```sh
./psr run suzhou-K200 tenpack --backend optix --devices 0,1,2,3,4,5,6,7 -- \
  --render-from results/physics --folder results/production --jobs 2 --kvdb --no-arm-paths
```

完整导出写入 `results/kvdb/marvin_production_kvdb`，并在批目录生成 ZIP。希望一条命令完成采集、验收和导出时，移除 `--render-from results/physics`，选择全新的输出目录。CPU 路径用 `--backend embree`，省略设备列表。

### 中断与版本变更

原命令追加 `--resume`。保持输入、槽位和质量设置不变。设备和并发数可以调整。`render-plan.json` 记录相机、标定、原生库及编码配置，`render-source.json` 记录离线来源。未完成的相机文件移入单独目录后再重试。新的后端、标定、编码参数或旧版缺失签名的视频，均应使用新的 `--folder` 从已验证轨迹重新录制。切勿将两套后端的成片拼在同一批次。
