# 期末汇报 PPT 与仿真演示材料

本目录存放《机器人认知与发育》（20240142-0）实验一期末汇报最终版 PPT 与配套现场演示材料，对应汇报主题《基于视觉与触觉融合的材质识别与主动探测》（基础路线 B：Touch and Go 真实录像多模态融合；挑战实验：PyBullet + TACTO 局部遮挡主动探测）。

## 目录文件

- `机器人认知与发育_实验一_期末汇报.pptx`：期末汇报终版 PPT（共 11 页）
- `现场演示说明.md`：现场 3–4 分钟演示流程、每页素材对应表与复现说明
- `occluded_camera_scene.png`：局部遮挡外置相机场景与 3×3 候选触点分布
- `paired_samples.png`：5 类同色样板的相机与触觉配对示例
- `physics.png` / `simulation_report.json`：PyBullet + TACTO 独立物理接触验证图与数值记录
- `accuracy_by_contacts.png` / `results.csv` / `summary.json`：160 回合下仅视觉、随机选点、主动选点三策略结果与汇总
- `active_tacto_demo.gif` / `demo_sequence.png`：`stripes-01` 回合主动选点动态演示与静帧序列
- `observations.csv` / `recheck.py` / `threshold.csv`：160 回合观测日志、提前停止阈值回放核验脚本与统计结果
- `run_demo.sh`：一键复现仿真挑战实验的辅助脚本

## 运行与复现

在仓库根目录执行：

```bash
# 重新运行主动探测挑战仿真，生成图像、GIF 与 CSV
python scripts/active_tacto_challenge.py

# 或使用辅助脚本
./reports/presentation_demo/run_demo.sh

# 基于观测日志回放不同提前停止阈值，刷新 threshold.csv
python reports/presentation_demo/recheck.py
```

仿真脚本会在 `outputs/tacto_active_challenge/` 生成相机画面、触觉图、主动选点序列、`results.csv` 和汇总文件。

## 演示顺序

1. 展示 `occluded_camera_scene.png` 与 `paired_samples.png`，说明局部遮挡与同色样板带来的视觉混淆。
2. 播放 `active_tacto_demo.gif` 并对照 `demo_sequence.png`，说明 `stripes-01` 回合在弱纹理触点后主动切换触点并改判为“条纹”。
3. 打开 `accuracy_by_contacts.png` 与 `results.csv`，对比仅视觉、随机触摸和主动选点三种策略。
4. 运行 `python reports/presentation_demo/recheck.py` 核验 `threshold.csv`，并结合 `physics.png` 与 `simulation_report.json` 展示独立物理接触验证。

## 已记录结果

- 真实录像（Touch and Go 留出视频测试集，345 帧）：仅视觉 172/345（49.86%），双向交叉注意力 197/345（57.10%，多答对 25 帧）。
- 仿真固定单次触摸（160 回合）：仅视觉 96/160（60.00%），随机触摸 111/160（69.38%），主动选点 147/160（91.88%）。
- 仿真多次主动探测（160 回合）：主动选点最终 160/160（100%），平均触摸 1.63 次；随机选点 145/160（90.63%），平均触摸 3.33 次。

仿真素材是可复现的演示结果，真实录像结果沿用实验报告中的记录。
