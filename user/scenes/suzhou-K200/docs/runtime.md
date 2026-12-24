# 运行环境和依赖维护

## 已封装的环境

共享依赖、版本锁和工具均在 [foundation/runtime](../../../../foundation/runtime) 下。下表中的 `vendor/` 相对于该目录。场景专用的写实头部动态库仍放在场景的 `vendor/runtime/`。

默认入口 `./reproduce.sh` 会切换到脚本所在目录，并限制 Python 和系统工具的搜索范围。无需先创建虚拟环境或激活 Conda。可使用含中文和空格的路径。目录须可写。当前实测平台见[验收记录](validation.md)。

| 内容 | 位置与来源 |
| --- | --- |
| CPython 3.13.11 | `vendor/runtime/python-macos-arm64.tar.gz`，来自 [python-build-standalone 的 20260127 构建](https://github.com/astral-sh/python-build-standalone/releases/download/20260127/cpython-3.13.11%2B20260127-aarch64-apple-darwin-install_only_stripped.tar.gz)。许可见解包后 `python/lib/python3.13/LICENSE.txt` |
| 仿真、导入和数值库 | MuJoCo Core 4.1.0、glfw 2.11.1、PyOpenGL 4.0.0、NumPy 2.4.2、SciPy 1.17.0、trimesh 4.11.1 |
| 渲染、跟踪和排版 | Mitsuba 3.9.1 中的 Embree 3、drjit 1.5.0、opencv-python 4.13.0.92、Pillow 12.1.0。中文与西文字体由 macOS 提供，仓库不分发系统字体 |
| 视频编解码 | [FFmpeg 和 FFprobe 8.0.1](../../../../foundation/runtime/ffmpeg.md)，含 libx264 和配套原生库。选用 3 编码线程、CRF 15、BT.709、YUV 4:2:0 |
| 光线追踪器 | [camera.cpp](../../../../foundation/rendering/camera.cpp) 和 [compile.sh](../sim/compile.sh)。有 Apple 命令行工具时用 C++17 从源码构建，否则复制 `vendor/runtime/` 中两个 arm64 动态库。两份库均通过相对路径寻找 Embree |
| 离线三维页 | `sim/vendor/viewer.bundle.js` 和 [Three.js 许可](../sim/vendor/three.LICENSE)。Node 仅用于主动更新浏览器包 |

安装包由 [requirements.txt](../../../../foundation/runtime/requirements.txt) 固定版本，[requirements-macos-arm64.lock](../../../../foundation/runtime/requirements-macos-arm64.lock) 固定每份 wheel 的 SHA-256。文件来自 PyPI 的 arm64 或通用发行包，许可信息在各 wheel 的 `.dist-info` 目录。运行脚本使用 `--no-index`、`--require-hashes`、`--only-binary=:all:` 和仓库自带 wheel，随后进行 `pip check`。

`foundation/runtime/inputs.sha256` 校验离线档案与 wheel，场景的 `config/inputs.sha256` 校验采集文件、相机参数、标记、浏览器包及参考清单。模型文件由 `sim/assets/checksums.json` 独立核对。SHA-256 用来检测内容差异，分发时请另行确认来源可信。第三方模型、实拍影像和打包后的二进制文件仅供内部工作使用，未对外发布。

## 调试与复跑

可从任意目录使用一键脚本。以下分步调试示例假设当前在场景根目录。

```sh
./setup.sh
. .venv/bin/activate
export PATH="$PWD/.runtime/ffmpeg/bin:$PATH"
python main.py --help
cd sim
python build.py
python physics.py
```

`sim/scene.xml` 和 `sim/dec23.xml` 在运行中生成。物理和渲染脚本以 `sim/` 为工作目录，使用独立子进程避免两套装配参数相互污染。场景虚拟环境中的 `pace_rsr.pth` 使独立子进程能加载仓库内的 foundation 包。目录迁移或安装清单改变后，启动器重新建立 `.venv`，旧环境保存在 `.runtime/old-venv.*`。请仅迁移 Git 跟踪内容或发行归档。环境、缓存和成品都可以从仓库重新生成。

- 首次运行可能在初次加载原生库时停留数分钟，之后复用本地环境。查看 `sim/results/` 和终端阶段名，前台窗口请保留到流程退出。
- 遇到摘要不符时，从同一版本的完整归档恢复相应文件。不要重新生成清单来掩盖输入变化。
- 如需全新环境，可将现有 `.venv`、`.runtime` 移到仓库外，再运行入口。单独删除旧视频或结果不会影响新一轮从头生成。
- 仅检查结果时，需要保留本次使用的 XML、`sim/work/capture23/`、CSV、NPZ、浏览器回放、实拍输入和视频。单个 MP4 可独立播放。
- `./reproduce.sh --mode verify --strict` 会额外比较参考文件的 SHA-256。无旧成片的刚体实拍重建按数值和视频检查验收。可以用 `.venv/bin/python scripts/compare_video.py 片段A.mp4 片段B.mp4` 逐帧比较同规格视频，得到解码后的绝对误差及 PSNR。
- 使用非默认字体时，字形和编码哈希可能发生变化。使用 `CJK_FONT` 时建议传入可被 Pillow 读取的独立简体中文 TTF 或 OTF。复现默认效果前执行 `unset CJK_FONT K200_CUP_DEFORMATION K200_DATASET`。

## 从源码维护

以下步骤仅用于维护发行包。先在单独分支核对版本、来源、许可证和平台。新 wheel 要在空的暂存目录下载并审查后替换 `vendor/wheels/macos-arm64/` 的完整集合。不要向现有目录叠加多个版本。

```sh
cd ../../../foundation/runtime
python3.13 -m pip download --only-binary=:all: --dest wheel-staging -r requirements.txt
# 确认并替换 wheel 集合后
python3.13 scripts/lock_wheels.py
./scripts/manifest.sh
cd ../../user/scenes/suzhou-K200
./setup.sh
```

核心渲染按原片的两个编译版本分别构建。常规视角使用 `camera.dylib`。右手吸盘近摄使用带局部补光的 `camera-wrist.dylib`，通过 `PSR_WRIST` 单独编译。主视角不编入这段光照代码，从而保留原本的浮点计算路径。编译选项、CPU 架构、库版本或字体变化都可能改变输出的字节值。

在现有环境中更新渲染源码后，可运行以下命令重新生成备用库。对外分发前另行核对第三方许可与对应源码要求。

```sh
sh sim/compile.sh
cp sim/work/camera.dylib ../../../foundation/runtime/vendor/runtime/camera-macos-arm64.dylib
cp sim/work/camera-wrist.dylib ../../../foundation/runtime/vendor/runtime/camera-wrist-macos-arm64.dylib
../../../foundation/runtime/scripts/manifest.sh
```

使用 [scripts/pack_ffmpeg.py](../../../../foundation/runtime/scripts/pack_ffmpeg.py) 维护视频工具后也需更新清单。任何更新都应从干净副本重新验证，保留原版本的参考哈希用于比较。当前发行包只针对 Apple Silicon 和 macOS 26+，未提供其他平台的解释器、原生包或系统字体。
