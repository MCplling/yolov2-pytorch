# yolov2-pytorch

YOLOv2 的 PyTorch 实现（基于 Darknet-19 主干网络），用于 Pascal VOC 目标检测实验。

## 环境要求

- Python 3.x
- PyTorch（GPU 版，需 CUDA + NVIDIA GPU，代码全程使用 `.cuda()`）
- torchvision、Pillow、numpy、scipy、scikit-image、scikit-learn、matplotlib

## 文件说明

| 路径 | 说明 |
|---|---|
| `train.py` / `detect.py` / `eval.py` | 训练 / 单图推理 / 批量评估 |
| `libs/` | 网络结构（Darknet-19）、VOC 数据集加载、工具函数 |
| `VOC_Mini/` | Pascal VOC 格式小数据集（300 张图 + XML 标注，20 类） |
| `darknet19_448.conv.23.npz` | ImageNet 预训练的 Darknet-19 前 18 层权重（TF 格式） |
| `convert_darknet_to_npz.py` | 把 darknet 二进制权重转成 npz 的脚本（通常无需重跑） |

## 快速开始

### 1. 训练（加载预训练权重）

```bash
python train.py --epochs 150 --batch_size 16 --pretrained_model ./darknet19_448.conv.23.npz
```

- `--pretrained_model` 必加：加载 ImageNet 预训练权重初始化前 18 层，否则从随机初始化训练效果很差。
- 权重每 50 个 epoch 保存一次到 `trained_models/`。
- 训练约 1 小时（300 张图 / 150 epoch / RTX 级别 GPU）。

### 2. 单图推理（给出预测结果）

```bash
python detect.py --resume ./trained_models/yolov2_darknet19_hflip_crop_149.pth.tar --test_jpg ./VOC_Mini/JPEGImages/000005.jpg
```

`--test_jpg` 换成任意图片路径即可；会弹出图片窗口显示检测框。

### 3. 批量评估（生成 VOC 格式预测文件）

```bash
python eval.py --resume ./trained_models/yolov2_darknet19_hflip_crop_149.pth.tar --test_dir ./VOC_Mini/JPEGImages --out_dir ./output
```

## 代码适配说明（PyTorch 2.x）

原代码为 2018 年老代码，已做以下适配，否则在 PyTorch 2.x 下会报错：

- `MSELoss(size_average=False)` → `MSELoss(reduction='sum')`
- `CrossEntropyLoss(size_average=False)` → `CrossEntropyLoss(reduction='sum')`
- `detect.py` / `eval.py` 的网络统一为 `Darknet_19`（与训练一致）
- `load_from_npz` 修正了 `BatchNorm2d.num_batches_tracked` 导致的参数错位
