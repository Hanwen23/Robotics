# 期末汇报仿真演示材料

本目录对应《基于视觉与触觉融合的材质识别——遮挡场景下的主动视触识别挑战》汇报。

## 运行仿真

在仓库根目录执行：

```bash
python scripts/active_tacto_challenge.py
```

也可以执行：

```bash
./reports/presentation_demo/run_demo.sh
```

脚本会在 `outputs/tacto_active_challenge/` 生成相机画面、触觉图、主动选点序列、`results.csv` 和汇总文件。

## 演示顺序

1. 展示 `occluded_camera_scene.png`，说明相机存在遮挡。
2. 播放 `active_tacto_demo.gif`，说明触点由模型主动选择。
3. 展示 `demo_sequence.png`，说明第三个触点出现横向条带后改判为“条纹”。
4. 打开 `results.csv`，对照仅视觉、随机触摸和主动选点三种策略。

## 已记录结果

- 真实录像：仅视觉 172/345，双向交叉注意力 197/345。
- 仿真单次触摸：仅视觉 96/160，随机触摸 111/160，主动选点 147/160。
- 多次主动探测：最终 160/160，平均触摸 1.63 次。

仿真素材是可复现的演示结果，真实录像结果沿用实验报告中的记录。
