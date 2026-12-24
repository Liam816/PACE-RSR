# K200 交互查看

以下入口用于 24 秒的 MuJoCo 转箱实验。离线回放和实时双相机都使用这套实验场景。采集轨迹的六宫格视频由主流程生成，运行方法见[仓库说明](../README.md)。

## 离线三维回放

先按仓库说明准备好 Python 环境。在场景根目录运行以下命令。已有对应模式的场景与 `motion.npz` 时，可跳过 `build.py` 和 `physics.py`。

```sh
cd sim
export K200_CUP_DEFORMATION=1
../.venv/bin/python build.py
../.venv/bin/python physics.py
../.venv/bin/python viewer.py
```

将开关改为 `0` 后重新执行这三个 Python 命令，可生成刚体对照。所有路径均相对 `sim/`。

| 模式 | 场景 | 轨迹 | 离线页面 |
| --- | --- | --- | --- |
| 弹性，默认 | `scene.xml` | `results/motion.npz` | `results/index.html` |
| 刚体 | `scene_rigid.xml` | `results/rigid/motion.npz` | `results/rigid/index.html` |

页面包含几何、贴图、轨迹和渲染代码，单个 HTML 文件即可复制到其他机器。用支持 WebGL 2 和 `DecompressionStream('gzip')` 的浏览器打开。首次打开需解压数据，请等待加载结束。无需 Node、CDN 或本地 HTTP 服务。可通过 `viewer.py --output filename.html` 指定另存位置。

- 空格播放或暂停，Home 和 End 跳至首尾。
- 左右键步进 40 ms，按住 Shift 时步进 1 ms。
- 数字键 1 至 5 依次切换整机、近景、侧视、俯视和吸盘特写。点击事件名称可跳至对应时刻。

## 实时双相机

在 `sim/` 中选择模式并生成对应场景，编译相机后启动服务。已有编译结果且仓库路径、依赖未变时可跳过编译。

```sh
export K200_CUP_DEFORMATION=1
../.venv/bin/python build.py
PYTHON=../.venv/bin/python sh compile.sh
../.venv/bin/python live.py --open
```

服务仅监听本机，弹性默认使用 `http://127.0.0.1:43869/`，刚体使用 `http://127.0.0.1:43868/`。端口冲突时添加 `--port 0` 自动选择空闲端口。去掉 `--open` 可以手动打开终端打印的地址。按 Ctrl+C 停止。

浏览器请求画面时服务端推进仿真，返回头部和前鱼眼两幅 640 × 480 图像，可暂停、跳转、调速或重置。多个页面共享同一仿真状态。实时服务不读取录制轨迹。若已生成默认路径的离线页面，也可访问同一端口的 `/replay` 打开回放。

## 维护浏览器代码

仓库自带 `sim/vendor/viewer.bundle.js` 和 [Three.js 许可](../sim/vendor/three.LICENSE)。只在修改 `viewer-client.js` 或更新前端依赖时需要 Node 与 npm。在 `sim/` 中执行以下命令，首次安装需要访问 npm 源或已缓存依赖。

```sh
npm ci
npm run build
../.venv/bin/python viewer.py
```

提交修改后的源文件、锁文件、浏览器包和许可。无需提交 `node_modules/` 或生成的实验结果。仅修改 `viewer.html` 后重新执行 `viewer.py` 即可。
