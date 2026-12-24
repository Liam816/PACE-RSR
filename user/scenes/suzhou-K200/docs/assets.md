# K200 v1.0 模型与标定

默认复现直接使用 `sim/assets/` 中的网格、材质、碰撞体和吸盘蒙皮。源模型也随仓库提供。所有路径以 `sim/` 为基准，运行时无需 Blender、ROS、原始建模工程或其他仿真工程。

| 对象 | 源输入 | 运行资产与用途 |
| --- | --- | --- |
| K200 本体 | `assets/sources/k200/` 中的 GLB 和零件明细 | `assets/k200/` 对应 0.94 m 肩高，`assets/k200_capture/` 对应采集时的 1.324 m 肩高。各自的 `rig.json` 记录装配调整、网格和误差 |
| 环境 | `assets/sources/cell/` 中的独立环境、静态碰撞和尺寸 | `assets/cell/` 提供 115 种材质和 22 个近场碰撞件。导入时移除环境原有的两张桌子，避免重复碰撞 |
| 转接桌和滚筒线 | `assets/sources/metal_transfer/`、`assets/sources/metal_line/` | `assets/tables/` 同时保存外观、贴图与分件碰撞数据 |
| 纸箱 | `assets/sources/carton/` 中的 7b9120db66 GLB | `assets/carton/` 保留箱体、标签、钉件和纹理。碰撞使用外包盒 |
| 运动链与标定 | `robot.urdf`、`calibration.json` | `assets/robot/` 包含 16 份实际使用的碰撞 STL 和 20 份标定参考 STL |
| 吸盘 | 本体 TCP 绿色网格和 `bellows.py` | `assets/bellows/` 中 28 份蒙皮，对应 84 个滑动关节。刚体模式保留 CAD 吸盘，移除形变关节 |

固定工位的底盘前缘至桌边为 0.600 m。采集回放由 `capture23/registration.py` 根据实拍相机和桌角重新配准，两套场景分别生成 XML。

## URDF 的使用范围

仓库保留采集 URDF 的原始字节供标定及采集数据比对。`build.py` 将所用的 `package://marvin_urdf/meshes/` 路径映射到本地 `assets/robot/`。原标定中 `TCP_Link_L.STL`、`TCP_Link_R.STL`、`Hand.STL` 三项本来就没有视觉文件，仍以 `null` 标记。手部外观由 K200 GLB 提供，末端碰撞体由构建脚本生成。请用仓库脚本生成的 MJCF 运行仿真，直接将原始 URDF 加载到通用 ROS 浏览器可能缺失末端外观。

## 校验与重新导入

激活仓库环境后，从场景根目录执行下列命令即可核对模型。校验覆盖 `assets/checksums.json` 锁定的 566 个文件，包括原方案复用的 41 个桌箱文件。文件缺失、增加或摘要变化都会报错。

```sh
cd sim
python -c 'from verify import verify_assets; print(len(verify_assets()))'
```

需要审计源模型转换时，在独立副本的 `sim/` 中执行下列命令。这些命令会重写运行资产。全流程使用仓库锁定的 Python 依赖，包括 trimesh。

```sh
python carton.py
python tables.py
python environment.py
python mechanical.py --shoulder 0.94
python mechanical.py --capture
K200_CUP_DEFORMATION=1 python build.py
K200_CUP_DEFORMATION=0 python build.py
python -c 'from verify import verify_assets; print(len(verify_assets()))'
```

构建弹性场景时会自动生成缺失的吸盘蒙皮。转换器会检查三角面数量、位姿和顶点回读误差。在不同平台重新导出时，浮点运算或图像编码库的差异可能影响文件摘要。遇到差异请先保留原清单并核查具体文件。需要复现 v1.0 时使用随仓库提供的冻结资产。

### 从空的运行资产目录重建

以下命令从 Git 取出源 GLB、机器人参考网格、环境 HDR、标定和代码。不会拷贝已转换的桌箱、环境、本体以及形变蒙皮。先在场景根目录执行 `./setup.sh`，然后运行下列命令。输出保留在新建的临时目录中。

```sh
set -eu
out=$(mktemp -d)
py="$PWD/.venv/bin/python"
git archive HEAD:user/scenes/suzhou-K200 config sim/robot.urdf 'sim/*.py' sim/assets/sources sim/assets/robot \
    sim/assets/empty_workshop_2k.hdr sim/assets/checksums.json sim/calibration.json \
    sim/camera_models.json | tar -xf - -C "$out"
(
    cd "$out/sim"
    "$py" carton.py
    "$py" tables.py
    "$py" environment.py
    "$py" mechanical.py --shoulder 0.94
    "$py" mechanical.py --capture
    K200_CUP_DEFORMATION=1 "$py" build.py
    "$py" -c 'from verify import verify_assets; print(len(verify_assets()))'
)
```
