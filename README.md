# 视触融合材质识别

本项目用 Touch and Go 的外部相机视频和 GelSight 触觉视频识别混凝土、木材、金属、合成织物和岩石五种材质。仅视觉、仅触觉和视触融合三个模型分别从头训练，并在同一批留出录像上评测。

## 挑战选项 · 遮挡场景下的主动视触识别

[实验报告 PDF](reports/active_challenge.pdf) · [可编辑报告](reports/active_challenge.md) · [选点演示 GIF](reports/assets/active_tacto_challenge/active_tacto_demo.gif) · [逐步测试记录](reports/assets/active_tacto_challenge/observations.csv) · [结果汇总](reports/assets/active_tacto_challenge/results.csv) · [数据集与仿真方案比较](reports/assets/active_tacto_challenge/dataset_review.md)

手掌遮住样板中央时，相机还能看到轮廓和底色。光滑与条纹共用蓝灰色，网格与点阵共用浅棕色，粗糙样板单独使用灰绿色。模型先看相机图，再从九个位置中选择预计最能减少类别不确定性的触点，根据触觉图更新判断。

| 方法 | 最多触摸一次时答对 | 最终答对 | 准确率 | 平均触摸次数 |
| --- | ---: | ---: | ---: | ---: |
| 仅视觉 | 96 / 160 | 96 / 160 | 60.00% | 0.00 |
| 视觉 + 随机触摸 | 111 / 160 | 145 / 160 | 90.63% | 3.33 |
| 视觉 + 主动选点 | 147 / 160 | 160 / 160 | 100.00% | 1.63 |

三种方法使用同一批测试样板。两种视触方法至少触摸一次，最高类别概率达到 0.88 或触摸满五次时停止。触点的起伏强度按类别预设，训练与测试共用该规律。结果仅适用于这组仿真纹理，不能直接与中期报告的真实材质识别准确率比较。

### 复现挑战实验

按下节说明创建并激活 Python 3.12 环境后，在项目根目录运行以下命令。挑战脚本自行生成数据，无需下载 Touch and Go。

```bash
python scripts/active_tacto_challenge.py
```

脚本使用固定种子 20261220，每类生成 32 个训练变体和 32 个测试变体。PyBullet 渲染相机画面，TACTO DIGIT 从局部高度图预先渲染触觉图，策略每次只读取所选触点的图像。此过程没有模拟探头逐点接触的物理运动。

新结果写入 `outputs/tacto_active_challenge/`。可将其中的 `results.csv` 与上方结果汇总对照。`observations.csv` 中第 0 步为相机观察，触点按 1 至 9 编号。[运行摘要](reports/assets/active_tacto_challenge/summary.json) 中演示轨迹的 `action` 从 0 开始编号。

另保留早期的概率模型基准 `python scripts/active_visuotactile.py`，用于独立验证选点与停止流程。其输出位于 `outputs/active_visuotactile/`，与上表的图像实验分开记录。

## 创建 Python 环境

准备好 Python 3.12 后，在项目根目录创建并激活虚拟环境。

### Linux 和 macOS（Bash）

安装脚本会创建或复用项目内的 `.venv/`，按 `requirements.txt` 安装依赖，并运行 `pip check`。

```bash
bash scripts/setup.sh
source .venv/bin/activate
python --version
```

如果首次创建环境时需要指定 Python 3.12 的位置，可以通过 `PYTHON_BIN` 传入解释器的绝对路径。

```bash
PYTHON_BIN=/absolute/path/to/python3.12 bash scripts/setup.sh
```

### Windows（PowerShell）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\Activate.ps1
python --version
```

如果 pip 需要从源码构建 PyBullet，请先准备系统的 C/C++ 编译工具链。使用 WSL 时，按上面的 Bash 步骤准备环境。[PyBullet 发布包](https://pypi.org/project/pybullet/3.2.7/#files)

激活后可用 `python` 执行项目脚本。也可以直接指定解释器，Linux 和 macOS 使用 `.venv/bin/python`，Windows 使用 `.\.venv\Scripts\python.exe`。下面的训练命令若使用了 Bash 路径，可换成当前环境对应的解释器。[Python 虚拟环境文档](https://docs.python.org/3.12/library/venv.html)

## 下载并放置原始数据

从清华云盘下载 Touch and Go 原始数据，将文件解压到项目根目录的 `data/` 下，并保留每段录像原有的目录名和文件名。[下载实验数据](https://cloud.tsinghua.edu.cn/d/36b9c2ea03af4435a027/)

```text
data/
├── label.txt
├── train.txt
├── test.txt
└── 20220318_024755/
    ├── video.mp4
    ├── gelsight.mp4
    ├── time1.npy
    └── time2.npy
```

`video.mp4` 是外部相机画面，`gelsight.mp4` 是同一次采集的触觉画面。`label.txt` 是作者发布的逐帧材质标注，提供监督训练所需的标签。

若下载包包含官方划分，请将 `train.txt` 和 `test.txt` 一起放入。训练使用官方训练帧，测试使用官方测试帧。同一段录像只进入其中一个集合。只有 `label.txt` 时，脚本使用固定种子按录像划分训练集和测试集。两个集合均需覆盖五种材质。

## 准备、训练与评测

完成环境安装和数据放置后，从项目根目录运行下面的命令。开始测试前先确定模型结构、学习率和训练轮数。评测使用最后一轮的权重。

### 1. 准备视触图像对

```bash
.venv/bin/python scripts/prepare_pairs.py
```

脚本从 `data/` 查找成对的 `video.mp4`、`gelsight.mp4` 和逐帧材质标注。它从每个连续同材质的接触片段取首、中、末三帧，再按相同帧号配对两路图像。训练集和测试集按录像分开，每个集合都需要覆盖五种材质。

默认每类最多取 **202 个训练片段**和 **23 个测试片段**，实际数量由可用录像决定。可用 `--train-contacts` 和 `--test-contacts` 调整这两个上限。原始数据放在其他位置时，用 `--data` 指向解压后的目录。

配对结果写入 `.cache/paired_frames/`，其中 `samples.json` 记录图像路径、来源录像、材质和集合归属，`summary.json` 汇总各集合与各类别的样本数。增补录像后可以重新准备数据。需要保留旧的一份配对结果时，用 `--output` 指定新目录，随后在训练和评测命令中用 `--data` 指向该目录。

### 2. 独立训练与评测

三组共用第 1 步生成的样本和材质标签。每组都可以单独运行，融合模型的两个编码器也从随机权重开始训练。

| 模式 | 训练和评测时读取的图像 | 默认结构 |
| --- | --- | --- |
| `vision` 仅视觉 | 外部相机的 RGB 图像 | 五层视觉 CNN → 128 维特征 → 五分类头 |
| `touch` 仅触觉 | GelSight 的 RGB 触觉图像 | 五层触觉 CNN → 128 维特征 → 五分类头 |
| `fusion` 视触融合 | 同一帧号的外部相机与 GelSight 图像 | 两个独立 CNN → 拼接为 256 维特征 → Dropout → 五分类头 |

只运行所需模式对应的两条命令即可。

```bash
# 仅视觉
.venv/bin/python scripts/train.py --mode vision --run baseline
.venv/bin/python scripts/evaluate.py --mode vision --run baseline

# 仅触觉
.venv/bin/python scripts/train.py --mode touch --run baseline
.venv/bin/python scripts/evaluate.py --mode touch --run baseline

# 视触融合，端到端训练两个编码器和拼接分类头
.venv/bin/python scripts/train.py --mode fusion --run baseline
.venv/bin/python scripts/evaluate.py --mode fusion --run baseline
```

三组默认均训练 28 轮，输入为 `96×96`，批大小为 64，AdamW 的最大学习率为 `0.001`，随机种子为 42。可用 `--epochs`、`--size`、`--batch` 和 `--lr` 调整。默认优先使用 Mac 的 MPS，也可指定 `--device cpu`。每组只用训练集更新权重，训练轮数预先指定，测试时加载最后一轮。

训练结果保存在 `outputs/material_recognition/<mode>/<run>/`。其中 `model.pt` 为最后一轮权重，`history.json` 记录逐轮损失与学习率，`training_loss.png` 为损失曲线。同一个运行名可以在三个模式中分别使用，重复训练同一模式时请换一个运行名。

评测结果保存在 `outputs/material_recognition/evaluation/<mode>/<run>/`。其中 `test.json` 保存每个测试帧的真实标签与预测，`summary.json` 包含准确率、Macro-F1、逐类召回率和混淆矩阵，`report.md` 汇总该模型的结果。评测会校验训练时的数据清单和模型模式。

### 3. Transformer 视触融合实验

Transformer 实验使用第 1 步准备的同一份视触图像对。视觉和触觉 CNN 各生成 16 个 64 维区域特征。两路特征一起进入默认 2 层、每层 4 个注意力头的 Transformer，再汇总用于五类材质分类。两路 CNN 和 Transformer 一起从头训练。

```bash
.venv/bin/python scripts/train.py \
  --mode fusion --fusion-method transformer --run attention --epochs 28
.venv/bin/python scripts/evaluate.py --mode fusion --run attention
```

训练产物写在 `outputs/material_recognition/fusion/attention/`。其中 `model.pt` 是第 28 轮的权重，`training_loss.png` 是英文损失曲线。评测脚本从权重读取融合方式，在同一测试集上计算准确率、Macro-F1 和逐类召回率。报告和逐帧预测分别保存为 `outputs/material_recognition/evaluation/fusion/attention/report.md` 和同目录下的 `test.json`。

### 4. 双向交叉注意力融合实验

两个 CNN 各输出 16 个 64 维区域特征。每一层同时计算两个方向的交叉注意力。视觉区域用自己的查询（Q）与触觉区域的键（K）匹配，再按匹配权重读取触觉的值（V）；触觉区域也用自己的查询读取视觉区域。两个方向都使用本层输入，各自经过残差连接和前馈网络后进入下一层。默认使用 2 层、每个方向 4 个注意力头。

最后分别汇总两路特征的均值和标准差，拼为 256 维向量，送入五分类头。两个 CNN 和交叉注意力一起从头训练。下列命令使用与上面 Transformer 实验相同的默认超参数和数据划分。

```bash
.venv/bin/python scripts/train.py --mode fusion --fusion-method cross_attention --run cross_attention --epochs 28
.venv/bin/python scripts/evaluate.py --mode fusion --run cross_attention
```

训练权重和损失曲线保存在 `outputs/material_recognition/fusion/cross_attention/`，逐帧预测和测试报告保存在 `outputs/material_recognition/evaluation/fusion/cross_attention/`。

### 5. 比较测试结果

三组基线评测都完成后，运行以下命令。脚本核对各组结果的测试帧和标签，在 `outputs/material_recognition/comparison.md` 中列出各模型的准确率、Macro-F1，以及加入触觉后各材质的召回率变化和代表性样本。

```bash
results=outputs/material_recognition/evaluation
.venv/bin/python scripts/compare.py \
  --vision "$results/vision/baseline/test.json" \
  --touch "$results/touch/baseline/test.json" \
  --fusion "$results/fusion/baseline/test.json"
```

要在同一份报告中比较拼接、Transformer 和双向交叉注意力，完成两种注意力模型的评测后，运行以下命令。

```bash
results=outputs/material_recognition/evaluation
.venv/bin/python scripts/compare.py \
  --vision "$results/vision/baseline/test.json" \
  --touch "$results/touch/baseline/test.json" \
  --fusion "$results/fusion/baseline/test.json" \
  --alternative "$results/fusion/attention/test.json" \
  --alternative "$results/fusion/cross_attention/test.json"
```

## PyBullet + TACTO 触觉仿真

创建并激活前面的 Python 环境后，在项目根目录运行仿真。两个示例都使用预设动作，让球形探头依次接近、按压和移开 DIGIT 传感器，记录触觉图像和接触力。

- **有图形桌面**时，在桌面会话的终端运行，TACTO 默认通过 Pyglet 创建 OpenGL 上下文并离屏渲染。
- **无图形桌面的 Linux** 需要系统提供可用的 EGL 库和驱动。脚本在 `DISPLAY` 未设置时默认选用 EGL。也可在运行脚本前执行 `export PYOPENGL_PLATFORM=egl` 显式选择。后端需在导入 OpenGL 前确定。[Pyrender 离屏渲染文档](https://pyrender.readthedocs.io/en/latest/examples/offscreen.html)

### 1. 启动项目内的探头仿真

在项目根目录运行下面的命令。脚本加载 `configs/probe.urdf`，执行三个阶段，并检查按压时出现接触力和触觉深度，移开后触觉图像恢复到接近阶段的状态。

```bash
python scripts/simulation_smoke.py
```

| 输出文件 | 用途 |
| --- | --- |
| `outputs/simulation_report.json` | 查看各阶段的接触数、法向力、探头位移与最大触觉深度。通过时 `status` 为 `passed`。 |
| `outputs/pybullet_scene.png` | 查看按压阶段的外部场景。 |
| `outputs/tacto_no_contact.png`、`tacto_contact.png`、`tacto_release.png` | 对比接近、按压和移开时的触觉 RGB 图像。相应的深度数组以 `_depth.npy` 结尾。 |

### 2. 运行官方 DIGIT 示例（可选）

首次准备官方示例时，从项目根目录下载固定版本的 TACTO 源码，并把额外依赖安装到示例专用的缓存目录。

```text
git clone https://github.com/facebookresearch/tacto.git .cache/upstream/tacto
git -C .cache/upstream/tacto checkout --detach a21d0c4626d74a546d94859226c2fea348babb6a
python -m pip install --no-deps --target .cache/upstream/digit-deps hydra-core==1.3.2 pybulletX==0.4.1 attrdict3==2.0.2 gym==0.26.2 cloudpickle==3.1.1 gym-notices==0.1.0
```

准备好上述缓存后，运行录制脚本。默认离屏保存结果。在有图形桌面且 OpenCV 支持图形窗口的环境中，可在命令末尾加 `--show` 查看触觉 RGB 和深度窗口。

```bash
python scripts/record_official_digit.py
```

结果保存在 `outputs/lab1_acceptance/official_digit/`。打开 `phases.png` 可并排查看每个阶段的场景图和触觉图，`capture.json` 记录阶段、法向力和触觉深度，三个阶段的原图与深度数组也分别保存在该目录。
