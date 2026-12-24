# suzhou-K200 迁移验证

来源为 K200-Sim 的 `feature/photorealism` 提交 `7c94cc3`。从 Git 跟踪文件建立新场景，未复制旧的虚拟环境、工作目录、编译结果、轨迹或成片。使用保留的 [参考清单](../config/reference.json) 在 Apple Silicon 上对新生成的结果进行核对。

| 项目 | 本机验证结果 |
| --- | --- |
| 模型、贴图与标定 | 566 项通过 |
| 弹性自由转箱 | 28 杯测试通过，24,001 帧状态，最终转角 179.937313°。包括 7 条视频在内的 15 项文件 SHA-256 一致 |
| 刚体自由转箱 | 最终转角 180.023856°，7 项文件 SHA-256 一致 |
| 实拍重建 | 13 组状态数组逐字节一致，采样偏航最大误差 0° |
| 六宫格 | 各路 2,033 帧，9 项文件 SHA-256 一致 |
| 双相机 | 两种模式均通过暂停、跳转和复位，复位前后首帧相同 |
| 写实头部扩展 | 通过编译与备用库清单核验，抽查索引 510、1082、1360 的图像 |
| 15 kg 单标签转箱 | 种子 1，1 条通过。78,913 个状态按控制和阀信号重放，最大 qpos 误差 0 |
| 画质切换 | 6.5 秒三档画质的箱心和密封数一致，右手 14 杯密封 |
| 测试 | 12 项框架测试、33 项场景测试通过。另在不含本场景的工作树中创建并运行单摆示例 |

从 PACE-RSR 根目录串行执行下列命令可重算严格回归。相同模式的对应输出会更新。

```sh
./psr run suzhou-K200 render -- --layout free --strict
./psr run suzhou-K200 simulate -- --cup-deformation off --strict
./psr run suzhou-K200 replay
./psr run suzhou-K200 render -- --layout six-view --strict
./psr run suzhou-K200 verify -- --strict
./psr run suzhou-K200 render-head -- --proof 510 1082 1360
```

复查实时相机与一条重载轨迹。示例输出路径应尚未存在，重复运行请另取名称。

```sh
scene=user/scenes/suzhou-K200
"$scene/.venv/bin/python" -I "$scene/scripts/audit.py"
K200_CUP_DEFORMATION=0 "$scene/.venv/bin/python" -I "$scene/scripts/audit.py"
./psr run suzhou-K200 rollout -- --seed 1 --entry diverse --data-only --output results/recheck
./psr run suzhou-K200 rollout -- --verify --output results/recheck
```

可在 `sim/results/` 中查看 `run-verify-all.json`、`rigid/run-simulate-all.json`、`dec23/states-verification.json` 和各批次的 `batch.json`。原始报告和生成文件均留在本地，不纳入版本控制。以上验证不涵盖完整写实三列成片、九条批量采集、KVDB 标签导出或真机控制。
