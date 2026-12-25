# PSR 开发指南

从仓库根目录运行 `./psr new my-arm`，然后执行 `./psr run my-arm`。首次运行会建立场景环境，用 MuJoCo 推进单摆并用 CPU 相机输出一张图。模板包含一个[模型](../templates/mjcf/sim/model.xml)、[入口](../templates/mjcf/sim/run.py)及[任务清单](../templates/mjcf/scene.json)。即使工作树中没有其他用户场景，这些命令也能运行。

## 添加任务

每个场景放在 `user/scenes/<id>/`。保留 `sim/` 存放模型和任务代码。其他文件由场景自行组织。目录名以英文字母或数字开头，后续可使用字母、数字、点、下划线和连字符。场景 ID 不需要是合法 Python 包名。

```json
{
  "description": "单摆相机测试",
  "default_task": "preview",
  "tasks": {
    "preview": ["run.sh"],
    "initial": ["run.sh", "--steps", "0"]
  },
  "rendering": {
    "default": "draft",
    "profiles": {
      "draft": {"samples": 1, "rays": 1, "static_cache": false},
      "detail": {"samples": 4, "rays": 4}
    }
  }
}
```

保存到新场景的 `scene.json`，用 `./psr run my-arm initial --profile detail` 渲染初态。每个任务的第一项是场景内的可执行文件，后面是固定参数。命令行 `--` 后的参数按原顺序追加。任务在场景根目录启动，退出码传回调用者。清单读取只用 Python 标准库。运行任务会执行本地代码，请使用可信场景。

## 接入模型和控制器

```python
from pathlib import Path
import mujoco as mj

from foundation.physics import MuJoCoEngine
from foundation.rendering import Renderer
from foundation.scene import Scene

sim = Path(__file__).resolve().parent
scene = Scene.load(sim.parent)
model = mj.MjModel.from_xml_path(str(sim / "model.xml"))
engine = MuJoCoEngine(model)
camera = Renderer(model, library_dir=sim / "work", **scene.rendering())

engine.advance(150)
view = mj.MjData(model)
view.qpos[:] = engine.data.qpos
mj.mj_forward(model, view)
rgb = camera.frame(view, "front")
```

- 为 `MuJoCoEngine(model, commands)` 提供形状为 `(步数, model.nu)` 的控制序列。闭环策略可逐次调用 `step(control)`。重写 `initialize()` 设置初态，重写 `after_step()` 执行机械限位。接触与控制判断可放在子类调用 `super().step()` 之前。
- `advance(tick)` 使用绝对步数。回退会清空动态状态并重新执行控制序列。一次性施力、实时控制输入和随机数状态需要由场景自己记录并重放。
- `Renderer.frame` 返回 RGB uint8 数组。默认相机按 MJCF 的垂直视场角投影。标定相机可传 `calibration={名称: 内参字典}` 和以米为单位的 `near` 映射。分辨率应与内参一致。场景可传入自己的 `Studio` 定义材质回调、几何分组和环境贴图。
- 低采样时可缓存至多三个命名视角。当前 Embree 后端以 `z=0` 解析地面代替平面几何。倾斜地板或高架台面请用有厚度的几何体或网格。相机需要读取运动学更新后的位姿。动态系统包含可动标记时，需同步复制其状态到渲染副本。
- 检查规则在 [validation.py](validation.py) 定义。将 `Episode(model, data, events)` 交给 `RuleSet`，各检查函数返回报告并通过 `require` 标记违规。具体阈值、目标物和传感器命名归场景维护。

## 接入渲染与生产

`Renderer` 和 `Studio` 共同使用[渲染会话接口](rendering/api.py)。要增加一个后端，在可独立导入的模块中实现 `create_session(library_dir, device, wrist)`，返回具有资源生命周期、几何更新和成像方法的会话。通过 `foundation.rendering.registry.register(name, module)` 在创建相机前注册，通过 `Renderer(..., backend=name)` 使用。注册按进程生效，spawn 子进程也要加载注册模块。内置命令行后端由 [settings.py](settings.py) 显式校验。只使用通用相机时无需实现场景材质。若要复用深度与图层合成，按 `SurfaceSession` 提交 `SurfacePass`。GPU 建议为每个工作进程保留独立的会话，相机用完后调用 `close()` 或使用上下文管理器。

场景决定成功条件、随机策略和数据格式。通用层提供以下函数。

- `datasets.sample_steps(time, physics_hz=1000, fps=30)` 以整数运算找到曝光时刻之前最近的完整物理步。用同一组下标取得相机位姿、状态和动作。
- `execution.run_tasks(fn, items, workers=n, stage="render", devices=execution.render_devices(), journal=path)` 负责调度，按输入顺序返回结果。工作函数需是模块级函数，任务入口使用 Python 的 main 守卫。返回值只传轻量元数据，视频、数组在 worker 内落盘。
- `video.encoder_args` 提供 H.264 输出参数。写入临时文件、检查帧数、时间戳及数据校验和后再发布。只对可安全重试的 I/O 设置 `retries`。

更多部署、诊断和恢复命令见[生产指南](production.md)。

## 依赖与编译

[安装脚本](runtime/setup.sh) 在场景目录内创建独立环境。依赖由 [requirements.txt](runtime/requirements.txt) 及 [macOS arm64](runtime/requirements-macos-arm64.lock)、[Linux x86-64](runtime/requirements-linux-x86_64.lock) 锁文件固定。安装后该环境通过 `pace_rsr.pth` 加载工作树内的 foundation。迁移项目后请重新运行场景入口。

已有适配依赖的 Python 环境可单独调用下面的编译命令。其中 Embree 3 来自 Mitsuba。也可使用 PSR_EMBREE_ROOT 指定包含匹配头文件和动态库的 Embree 3 前缀。

```sh
dir=user/scenes/my-arm
PYTHON="$PWD/$dir/.venv/bin/python" sh foundation/rendering/compile.sh "$dir/sim/work"
PSR_LIBRARY_DIR="$dir/sim/work" "$dir/.venv/bin/python" -m unittest discover -s tests
```

离线包和 [FFmpeg](runtime/ffmpeg.md) 仅供内部使用。如需在内部单独检出框架，执行 `git archive HEAD foundation templates tests psr .gitignore .gitattributes` 可得到不含用户目录和 Git 历史的 tar 数据。不要把整个私有仓库的历史用于公开分发。
