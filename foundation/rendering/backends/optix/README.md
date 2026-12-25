# OptiX 渲染插件

该插件在 Linux 的 NVIDIA GPU 上执行三角形相交、可见性、材质采样、光照及通用相机的引导滤波。射线通过 OptiX 管线发射，无需窗口或桌面。MuJoCo 运动学、蒙皮顶点计算、场景相机的图层合成、镜头后处理和视频编码仍沿用各自原有的执行路径。

## 构建

需要 CUDA Toolkit、C++17 编译器、[OptiX SDK 头文件](https://github.com/NVIDIA/optix-dev/tree/v9.0.0) 和兼容的 NVIDIA 驱动。构建目标为 compute_75，运行时检查计算能力至少为 7.5。容器内还需要可见的 GPU、libcuda 和 libnvoptix。仓库不分发 SDK 或驱动。

在仓库根目录执行以下命令，路径按机器调整。

```sh
export CUDA_HOME=/usr/local/cuda
export OPTIX_ROOT=/opt/optix
sh foundation/rendering/backends/optix/build.sh /path/to/scene/work
```

也可直接设定 `OPTIX_INCLUDE_DIR` 指向包含 `optix.h` 的目录。构建会同时生成 `psr_optix.so` 和 `psr_optix.ptx`，并用 `sha256sum` 将 PTX 摘要写入共享库。每个场景维护自己的工作目录，插件加载时核对这两个文件是否匹配。部署时保持两者相邻。启动新进程后再使用更新的程序。

## 会话与能力

- 设置 `PSR_BACKEND=optix`，或在构造渲染器时传入 `backend="optix"`。设备参数为 `CUDA_VISIBLE_DEVICES` 映射后的本地序号，可通过 `PSR_DEVICE` 指定。
- 每个 worker 在自己的进程内创建会话。避免在初始化 CUDA 后 fork。通过 `probe(library_dir, device)` 检查所选设备能否加载 PTX 并链接管线。初始化失败直接抛出异常。
- `start` 后通过 `add` 注册网格。首帧前可就地预处理材质贴图。第一次 `depth` 或 `paint` 时上传几何和纹理，此后保留设备缓冲区。实例位姿变动时更新顶层加速结构，`refit_skin` 标记的蒙皮在下一帧更新底层加速结构。关闭会话释放资源。
- 同一会话的 `depth` 和 `shade` 可复用只读的主射线、子像素射线、接收面及背景。将这些数组设为只读即约定底层内存在该数组的使用期间保持不变。更换标定时传入新数组，或保留可写属性并逐帧上传。单个会话顺序调用，独立工作进程各自持有会话。
- 通用程序提供 `paint` 和仅追踪动态物体的 `depth`。通用相机每帧重新计算可见性和光照，忽略 CPU 静态光路缓存编号。腕部特写照明沿用 `-2` 视图约定。
- `shade` 接受同一会话 `depth` 后的 `SurfacePass`。场景可在额外的材质目录中定义 `psr_materials.cuh`，实现 `RT void scene_shade(int i)`。该函数通过 `psr` 读取 `abi.h` 中的场景参数，调用 `hit`、`visible`，写满当前像素的 `image`、`delta` 和 `shadow`。将此目录作为构建脚本第二个参数传入。缺少扩展时调用 `shade` 将报错。

## 验证

从仓库根目录运行主机测试。设置 `PSR_OPTIX_TEST_DIR` 会额外运行真实设备测试，包含非方形画幅、独立法线索引、动态与固定几何可见性、蒙皮更新、通用相机及可选的材质通道。

```sh
python -m unittest -v foundation.rendering.backends.optix.test_optix
PSR_OPTIX_TEST_DIR=/path/to/scene/work PSR_DEVICE=0 \
  python -m unittest -v foundation.rendering.backends.optix.test_optix
```

多卡自检通过生产调度器为 `PSR_DEVICES` 中的每个逻辑序号启动一个进程，遵守调度器的资源限制和设备锁。在每张卡上检查重复渲染一致性和几何变换后的像素变化。标准输出为 JSON，包含各卡校验值和墙钟耗时。不同型号 GPU 的浮点舍入可能不同，跨卡 CRC32 一致性只作记录。超时或缺少任一卡的结果时以非零状态退出。

```sh
PSR_DEVICES=0,1 python -m foundation.rendering.backends.optix.smoke \
  --library-dir /path/to/scene/work --timeout 120
```
