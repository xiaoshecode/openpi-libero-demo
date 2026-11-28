# OpenPI × LIBERO Spatial

用 PyTorch 训练的 `pi0_libero` 完成了 **49/50** 个仿真回合。评测使用第 30,000 步的 checkpoint，覆盖 LIBERO-Spatial 全部 10 个任务，各取初始状态 0–4，随机种子为 7。下表和演示对应这一次实验。

## 看演示

用浏览器打开 [离线对照演示](demo/index.html)，即可同时播放同一条指令下的成功和失败回合。视频来自模拟器的主相机，使用 H.264 编码，分辨率为 224 × 224，播放速度为 10 帧/秒。

| 任务 5：从小模碗上拾起黑碗并放入盘中 | 观察 |
|---|---|
| [成功视频 · 初始状态 0](demo/media/success.mp4) | 第 102 步达到放置目标，视频长 10.2 秒。 |
| [失败视频 · 初始状态 3](demo/media/failure.mp4) | 约第 8–11 秒，夹爪带着黑碗从盘子上方下降，碗在落下时偏向盘边。直到第 220 步仍未达标。 |

失败回合中，第 83 步碗心距盘心的水平距离为 2.1 厘米，此时碗仍高于盘子约 16.8 厘米。回合结束时水平偏差为 4.3 厘米。该版本的 LIBERO 要求碗与盘子接触、碗心高度至少达到盘心高度，且水平中心距小于 3 厘米。

## 评测结果

所有指令都要求把指定黑碗放到盘子上。不同任务通过碗的起始位置指明目标。

| ID | 黑碗起始位置 | 成功/回合 |
|---:|---|---:|
| 0 | 盘子与小模碗之间 | 5/5 |
| 1 | 小模碗旁 | 5/5 |
| 2 | 桌面中央 | 5/5 |
| 3 | 饼干盒上 | 5/5 |
| 4 | 木柜最上层抽屉内 | 5/5 |
| 5 | 小模碗上 | 4/5 |
| 6 | 饼干盒旁 | 5/5 |
| 7 | 炉灶上 | 5/5 |
| 8 | 盘子旁 | 5/5 |
| 9 | 木柜顶部 | 5/5 |
| **总计** | **10 个任务** | **49/50（98%）** |

用 Python 标准库即可从[逐回合明细](results/episodes.csv)重新计算各任务和总体成功率。

```bash
python3 scripts/score.py
```

## 在自己的环境里运行

演示页和已记录的结果可以直接离线查看。重新训练需要原始数据、tokenizer 和模型依赖。重新评测需要自己的 PyTorch checkpoint，其中应有 `model.safetensors` 和 `assets/physical-intelligence/libero/norm_stats.json`。本仓库提供源码补丁、评测入口和录像，不随附训练权重。

### 准备源代码

以下命令均从本仓库根目录执行。补丁针对固定的 OpenPI 提交，其 LIBERO 子模块固定在 `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`。

```bash
git clone https://github.com/Physical-Intelligence/openpi.git upstream
git -C upstream checkout --detach 215abfb217dbac7d5f1273282331b9b1866c0479
git -C upstream submodule update --init --recursive
git -C upstream apply ../patches/openpi-pytorch.patch
git -C upstream/third_party/libero apply "$PWD/patches/libero-py312.patch"
```

记录的运行环境为 Linux x86-64、Python 3.12、PyTorch 2.7.1（CUDA 12.8）、NumPy 1.26.4、Transformers 4.53.2、MuJoCo 2.3.7 和 robosuite 1.4.1。策略端可沿用已安装这些依赖的 OpenPI 环境，设置 `OPENPI_PYTHON` 为其 Python 解释器；默认使用 `upstream/.venv/bin/python`。建立新环境可参照该版本 [OpenPI 安装说明](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md)。`scripts/openpi-python.sh` 会在临时目录加载匹配版本的 Transformers 补丁。

### 训练与 checkpoint 回读

使用公开数据集 [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero)。在下例中，将数据集的 `meta/` 和 `data/` 放在 `$HF_LEROBOT_HOME/physical-intelligence/libero/`。以下是单卡启动示例，batch size 可按显存调整。进行预训练权重微调时，为训练命令追加 `--pytorch-weight-path /path/to/base-pytorch-checkpoint`。

```bash
export HF_LEROBOT_HOME="$PWD/.cache/lerobot"
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
scripts/openpi-python.sh upstream/scripts/compute_norm_stats.py --config-name pi0_libero
scripts/openpi-python.sh upstream/scripts/train_pytorch.py pi0_libero \
  --exp-name spatial --num-train-steps 30000 --save-interval 5000 \
  --batch-size 1 --checkpoint-base-dir "$PWD/checkpoints" --no-wandb-enabled
CKPT="$PWD/checkpoints/pi0_libero/spatial/30000"
scripts/openpi-python.sh upstream/scripts/verify_pytorch_checkpoint.py pi0_libero "$CKPT" --step 30000
```

回读脚本会严格加载模型，恢复 AdamW，并检查动量张量的形状、步数及有限值。训练元数据使用 Python 序列化，请仅回读自己生成或信任的 checkpoint。

### 运行 50 回合仿真

终端一启动策略服务，监听本机回环地址。先设置 `CKPT` 为待评测权重目录。

```bash
scripts/openpi-python.sh scripts/serve.py "$CKPT" --seed 7 --port 8000
```

终端二使用已有的 LIBERO 仿真 Python 环境。客户端需要能加载项目指定版本的 LIBERO、MuJoCo、robosuite、Pillow、NumPy、msgpack、websockets（含 sync 客户端）及 imageio 的 FFmpeg 后端。通过 `PYTHONPATH` 加载打过补丁的 LIBERO 源码。首次导入 LIBERO 时，按提示确认本地 BDDL、assets 与初始状态目录。无显示器运行时可使用已安装的 OSMesa。

```bash
export PYTHONPATH="$PWD/upstream/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python scripts/evaluate.py --host 127.0.0.1 --port 8000 \
  --suite libero_spatial --trials 5 --seed 7 --output runs/spatial
python3 scripts/score.py runs/spatial/episodes.jsonl
```

每回合先执行 10 个稳定场景的空动作，再由策略闭环控制，最多 220 步。策略输入包括主相机、腕部相机、末端与夹爪状态和语言指令，每次预测后执行前 5 个动作。环境返回成功标记时提前结束。客户端将每回合视频和 `episodes.jsonl` 写入新的或空的输出目录。

## 来源与许可

模型代码与 PyTorch 补丁基于 [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi)，适用 [Apache-2.0](LICENSE)。仿真任务与初始状态来自 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)，相关补丁保留其 [MIT 许可](licenses/LIBERO.txt)。使用 Gemma 系列权重时须遵循上游随附的 [Gemma 使用条款](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/LICENSE_GEMMA.txt)。
