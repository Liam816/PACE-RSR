# K200 双相机的 OptiX 材质

在 `sim` 目录执行以下命令，`OPTIX_ROOT` 和 `CUDA_HOME` 按服务器配置填写。

```sh
sh ../../../../foundation/rendering/backends/optix/build.sh work photo/optix
PSR_DEVICE=0 python -m photo.compare_backends \
  --folder results/demo/157 --frames 0 mid -1 --output /tmp/k200-compare.json
```

对齐测试同时需要 Embree 和本插件的编译产物，以及轨迹目录里的 `summary.json`、`scene.xml` 和 `trajectory.npz`。只有 `observations.npz` 时使用已采样的姿态。两个后端分别从同一 MJCF 加载材质，避免对同一张贴图执行两次预滤波。

- `--frames` 使用 30 Hz 视频帧号，从 0 开始，支持 `mid` 和负索引。省略时均匀采样五帧。默认同时比较 `top` 与 `fisheye_1`。
- 每帧记录编码前的 RGB 绝对误差、可见物体编号差异、遮挡轮廓的交并比、两后端共视部分的平均颜色和深度误差。RGB 以 0 至 255 的通道值计，深度单位为毫米。统计分区包括整个动态前景、纸箱、机器人和面单。
- 面单区域由扫描标注或 A7 网格投影得到，再剔除背面、机械臂遮挡和命中点偏离面单平面超过 15 mm 的像素。这是用于定位面单颜色偏差的近似区域。无共视像素时不统计颜色和深度，`common_waybill_frames` 列出可比较的帧。
- `image_seconds` 只计单次相机出图，首帧包括首次上传。相机初始化、额外的深度检查、视频编码和轨迹仿真均在计时范围以外。

可在同一命令后加 `--benchmark --warmup 2 --repeat 3`。每路相机先执行独立的性能测试，再做上述图像对齐检查。基准结果在 `cameras.<相机名>.benchmark` 下，分别保留两种后端的会话建立耗时 `setup_seconds`、逐帧预热耗时 `warmup` 以及重复指定帧序列的逐帧耗时 `measured`。此时首次上传计入预热。FPS 及 `image_speedup` 只统计测量阶段执行完整 `camera.image()` 的墙钟时间。比较时应保持 CPU 线程数和硬件负载一致，留意两次初始化可能复用同一进程内的背景缓存。
