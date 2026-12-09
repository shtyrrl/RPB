# RPB 长尾 OOD 检测

这里收录从训练 DDPM、生成和准备辅助数据，到正式训练 RPB、读取 checkpoint 并测试 ID/OOD 的代码。论文主表使用 CIFAR-10-LT 和 CIFAR-100-LT，入口是 [cifar.py](cifar.py)。ImageNet-LT 扩展实验使用 [imagenet.py](imagenet.py)。两个入口共用本目录中的模型、损失和数据加载器。

## 本机直接运行

在 bash 中执行下面三行。命令中的 GPU 编号按可用卡调整。本机已有数据和权重的位置集中在 [local_paths.sh](local_paths.sh)。

```bash
cd /home/gaolingbo/RPB
source local_paths.sh
export CUDA_VISIBLE_DEVICES=0
```

**复用已生成的辅助集训练 CIFAR。** 每个数据集的第二条命令读取第一条命令生成的 `model_best.pth`，评测七个 OOD 测试集，再汇总为六组。

```bash
"$RPB_PYTHON" cifar.py train cifar10  --aux-dir "$C10_AUX"
"$RPB_PYTHON" cifar.py test  cifar10

"$RPB_PYTHON" cifar.py train cifar100 --aux-dir "$C100_AUX"
"$RPB_PYTHON" cifar.py test  cifar100
```

**直接测试历史权重。** 本机保留了 CIFAR-100 主表权重和 ImageNet-LT 10k 第 400 轮权重，可以独立运行下面任一条。指定外部 checkpoint 时，请保留同目录的 `config.json`。

```bash
"$RPB_PYTHON" cifar.py test cifar100 --checkpoint "$C100_MODEL"
"$RPB_PYTHON" imagenet.py test --checkpoint "$IMAGENET_MODEL" --ood DTD
```

默认把新生成的数据、权重和测试结果写入本目录的 `work/`。可在开始一组实验前设置 `export RPB_WORK=/path/to/new_run`，所有阶段使用同一个值。不同实验使用不同的工作目录。

## CIFAR 从生成到测试

| 主表设置 | CIFAR-10-LT | CIFAR-100-LT |
|---|---|---|
| ID 数据、训练骨干 | IR100，三专家 ResNet-18 | IR100，三专家 ResNet-18 |
| DDPM 采样权重 | 第 100,000 步 EMA | 第 500,000 步 EMA |
| 原始辅助池 | 45,000 训练 + 5,000 验证 | 45,000 训练 + 5,000 验证 |
| 正式训练输入 | 尾类特征距离离线筛选，历史保留 30,494 训练 + 3,421 验证 | 直接使用原始池 |
| 检测器训练 | 400 轮，seed 3407 | 400 轮，seed 123 |
| 主表权重选择 | 最高验证准确率 | 最高验证准确率 |

以下命令从头准备一个新实验。只生成辅助集时，可以从 `generate` 开始，用 `--ddpm-checkpoint "$C10_DDPM"` 或 `"$C100_DDPM"` 指定已有生成器。CIFAR-10 筛选可用 `--scorer-checkpoint "$C10_SCORER"` 复用历史 ID-only scorer，也可以用 `--raw-dir "$C10_RAW"` 读取已有原始池。

```bash
# CIFAR-10-LT
"$RPB_PYTHON" cifar.py ddpm     cifar10
"$RPB_PYTHON" cifar.py generate cifar10
"$RPB_PYTHON" cifar.py scorer   cifar10
"$RPB_PYTHON" cifar.py filter   cifar10
"$RPB_PYTHON" cifar.py train    cifar10
"$RPB_PYTHON" cifar.py test     cifar10

# CIFAR-100-LT
"$RPB_PYTHON" cifar.py ddpm     cifar100
"$RPB_PYTHON" cifar.py generate cifar100
"$RPB_PYTHON" cifar.py train    cifar100
"$RPB_PYTHON" cifar.py test     cifar100
```

生成器按 OC-LT 的 T2H 配置训练，采样使用 CFG、1,000 个逆扩散步、引导权重 1.5、batch 128 和 seed 123。每个原始池包含 `ddpm_aux_ood_train.pt`、`ddpm_aux_ood_val.pt`，两个文件保留样本索引。CIFAR-10 用独立的三专家 ResNet-32 ID-only scorer 估计尾类原型半径，再分别筛选训练和验证文件。历史半径分位数为 0.95，额外半径为 0.02。

训练时，many/medium 类为局部排斥提供边界，CBVC 按各专家的边界违反损失选样。正式配置见 [CIFAR-10](configs/cifar10.json) 和 [CIFAR-100](configs/cifar100.json)。前者根据主表对应的启动命令、基础配置及运行时默认值恢复，原运行的临时输出目录已清理。后者取自主表运行保存的最终配置。原始运行标识分别为 `c10_e08_rank075_s3407` 和 `ts_raw / raw_manymedium_cbvc`。

**测试口径。** 分类读取 `output_comp`，能量读取 `output_energy`，温度为 1。评测覆盖 SVHN、Texture（DTD test split）、TinyImageNet、Places365、LSUN-Crop、LSUN-Resize 和另一套 CIFAR 的 test split。两个 LSUN 先求算术平均，再对六组等权平均。交叉 CIFAR 直接读取 torchvision 原始测试集，两套测试集均已逐张核对过 RGB 像素和标签，与历史 PNG 清单一致。CIFAR 主表取原评测程序的 `FPR95TPR`，以 OOD 为正类。

| 历史主表数值（%） | ID Accuracy | 六组 AUROC | 六组 AUPR-OUT | 六组 FPR95 |
|---|---:|---:|---:|---:|
| CIFAR-10-LT | 85.09 | 91.03 | 87.12 | 30.66 |
| CIFAR-100-LT | 48.90 | 76.25 | 73.02 | 63.46 |

训练权重保存在 `work/models/RPB/{cifar10,cifar100}/ir100/train_paper/`。测试在 `work/test/<数据集>/<训练目录>/<权重名>/` 写出逐集工作簿、`ood.csv` 和 `summary.json`。表中数值来自历史实验。

## ImageNet-LT

`--source` 控制 DDPM 的 ID 来源，`--protocol` 控制检测器的 ID 来源。历史 10k/400 轮实验用 10,000 张 ID 从头训练检测器，辅助池来自**全量 ImageNet-LT 训练集上训练的 DDPM**。全量微调实验用 115,846 张 ID，从 ID-only 模型第 180 轮继续训练，支持 10、50、100 轮。两条路线都使用三专家 ResNet-50、45,000 张辅助训练样本和单张支持 BF16 的 GPU。

```bash
# 复用历史全量来源辅助池，训练 10k 检测器并测试第 400 轮
"$RPB_PYTHON" imagenet.py train --protocol 10k --aux-manifest "$IMAGENET_AUX"
"$RPB_PYTHON" imagenet.py test  --protocol 10k --ood DTD SVHN Places365 LSUN-Crop LSUN-Resize iNaturalist2018 ImageNet-O

# 全量 ID 微调并测试第 50 轮
"$RPB_PYTHON" imagenet.py train --protocol full --epochs 50 --initial-checkpoint "$IMAGENET_INITIAL" --aux-manifest "$IMAGENET_AUX"
"$RPB_PYTHON" imagenet.py test  --protocol full --epochs 50 --ood DTD
```

**重新生成辅助池。** 下例的 DDPM 和检测器都只使用固定 10k ID 训练清单。若要生成历史实验使用的全量来源辅助池，将 `--source 10k` 改为 `--source full`。全量 DDPM 可在 `generate` 时直接传 `--ddpm-checkpoint "$IMAGENET_DDPM"`。全量检测器微调所需的 180 轮初始权重也可通过 `imagenet.py scorer` 重新训练。

```bash
"$RPB_PYTHON" imagenet.py ddpm     --source 10k
"$RPB_PYTHON" imagenet.py generate --source 10k
"$RPB_PYTHON" imagenet.py train    --source 10k --protocol 10k
"$RPB_PYTHON" imagenet.py test     --source 10k --protocol 10k --ood DTD
```

全量与 10k DDPM 的训练步数分别为 500,001 和 43,161。生成器导出 50,000 张 64×64 图像的分块文件、总清单以及 train/val 索引。导出后检查每块的 SHA-256、训练/验证索引互斥、形状和有限值。固定的检测器训练子集、开发集、留出集清单都在 [splits/](splits/)；开发集和留出集各有 10,000 张，每类各 10 张。检测器用开发集进行训练期验证，用留出集报告 ID 与 OOD 结果。ImageNet 的 FPR95 统计接受 95% ID 时被误接受的 OOD 比例。默认 DTD 测试使用全部 5,640 张图。

检测器 checkpoint 写入 `work/models/RPB/imagenet/ir256/` 下对应的训练目录，`ir256` 是原框架的目录名，10k 子集的实测不平衡比为 110。逐 OOD 的结果 JSON 写入 `work/test/imagenet/`。

## 迁移到其他机器

复制整个 RPB 目录，准备原始 ID 数据和要评测的 OOD 数据。仓库中收录的是源码、配置和文本清单。大体积的图像、辅助张量和模型权重可使用现有文件，也可按上面的命令重新生成。

- 检测器使用 Python 3.10，本机为 torch 2.10 / torchvision 0.25。依赖见 [requirements.txt](requirements.txt)。DDPM 使用单独的 Python 3.9 环境，依赖见 [generation/requirements.txt](generation/requirements.txt)。按机器选择与 CUDA 匹配的 PyTorch 构建。
- 用 `RPB_PYTHON` 指向检测器 Python，用 `export DDPM_PYTHON=/path/to/ddpm/python` 指向生成器 Python，用 `export RPB_DATA_ROOT=/path/to/data` 指定数据根目录。
- 在 `RPB_DATA_ROOT` 下放置 `CIFAR-10/cifar-10-batches-py/`、`CIFAR-100/cifar-100-python/` 和 `ImageNet_LT/`。ImageNet 图像须与清单中的相对路径对应。全量来源需要 `ImageNet_LT_train.txt`，训练全量 ID-only scorer 还需要原始验证清单。
- CIFAR 评测从 `OOD/` 下读取 `SVHN`、`TinyImageNet`、`LSUNCrop`、`LSUNResize`、`places365` 及 torchvision 所需的 `dtd/dtd/{images,labels}`。Places365 的文件名对应 [places365_val_list.txt](splits/places365_val_list.txt)。ImageNet 的 DTD 路径为 `OOD/DTD/images`，额外的 OOD 图像目录为 `OOD/iNaturalist2018` 和 `OOD/ImageNet-O`。

## 源码导航

| 阶段 | 实现 |
|---|---|
| 生成模型和 CIFAR 采样 | [OC-LT DDPM](generation/oclt/main.py) · [CIFAR 张量导出](generation/export_cifar.py) |
| CIFAR-10 离线准备 | [ID-only scorer](darl_framework/train_v2_id_only_scorer.py) · [尾类距离筛选](generation/filter_cifar.py) |
| ImageNet 辅助池 | [训练 DDPM](generation/imagenet/train_imagenetlt_ddpm.py) · [分块生成](generation/imagenet/export_imagenetlt_aux_ood_chunked.py) · [索引校验](generation/imagenet/check_rpb_split.py) |
| RPB 训练 | [CIFAR 训练入口](v4/train_ala_v4c_pfr_adaptive_ood.py) · [原型和半径](v4/prototype_repulsion_hard_ood_utils.py) · [CBVC](v4/prototype_repulsion_adaptive_ood_utils.py) · [训练器](v4/trainer_ala_v4c_pfr_adaptive_ood.py) |
| 正式测试 | [CIFAR 能量与指标](darl_framework/test_ood_energy.py) · [ImageNet 留出集与多 OOD](imagenet.py) |
