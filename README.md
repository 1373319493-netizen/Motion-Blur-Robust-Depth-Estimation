# Motion-Blur Robust Relative Depth Estimation

基于 Depth Anything AC 的课堂研究项目，研究训练时的运动模糊一致性和有符号点对关系约束。该仓库只包含我们自己的最终方案；网络基础代码来自原项目及其依赖。

## 方法

基础网络从 Depth Anything V2 ViT-S 初始化，冻结编码器、训练深度预测头；每个种子训练 10240 步。教师看弱增强图，学生看强、弱增强图。最终方案的训练目标是：

```text
L = [K + (1 + m*(2.3078101592624707-1))*C + 4.197366412464901*D] / 3
```

- `K`：学生弱图向固定教师学习。
- `C`：学生强图与弱图的一致性；`m=1` 表示实际施加运动模糊，只有此时对整项 C 的弱图分支停止梯度，且权重提升。
- `D`：归一化相对逆深度的师生有符号点对差损失，替代原空间关系项；不加入局部顺序损失。

实现在 [`losses_current.py`](losses_current.py)。D 的实现通过点对误差的方差恒等式避免建立完整点对矩阵；它不是真实三维距离。该实现对真实训练样本检查了有/无运动模糊两种情况，与原实验代码的损失及参数梯度逐位一致。

## 结果与限制

下表是三个独立种子相对**同初始化、同预算的本地原 AC**的 P0 AbsRel 相对变化均值；负数代表误差下降：

| 数据范围 | 相对变化 |
|---|---:|
| 开发集清晰图 | +0.767% |
| 开发集全部模糊 | -0.677% |
| 开发集最重模糊 | -0.497% |

在曾经使用的另一批 2455 条历史评估数据中，最重模糊的三个种子均比原 AC 差；不能宣称跨数据集稳定提升。这些数据均非全新盲测。最重模糊开发集 RMSE 也没有优于原 AC。指标及评分口径见 [实验结果](reports/experiment_results_zh.md) 与 `reports/metrics_*.csv`。

P0 延续既有 `existing_repo_mask_and_alignment`：逐图进行相对逆深度的尺度/偏移对齐，保留原掩码处理；真值超过 80 米的像素仍可参与、预测上限 80 米，原裁剪未生效。P4 是敏感性对照，不能称作论文官方协议。

## 推理

在 Python 3.10 环境中先安装适合硬件的 PyTorch / torchvision，再安装：

```bash
pip install -r requirements.txt
```

已验证环境：Python 3.10.12、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124、RTX 4090。CPU 推理可选，但未实测性能。xFormers 缺失时可能有警告。

模型权重不提交 Git。本地交付包中的 `weights/seed_123.pth`、`seed_124.pth`、`seed_125.pth` 分别对应三个种子；若另行下载，可放在 `weights/` 或使用 `--weights` 指定：

```bash
python tools/infer_image.py path/to/image.jpg --seed 123 --output outputs/example
# 或：python tools/infer_image.py path/to/image.jpg --weights path/to/model.pth --output outputs/example
```

输出 `.npy` 为相对逆深度，`.png` 为可视化，不是米。脚本严格加载权重，避免额外下载初始化模型。单图推理已实际验证。

## 从缓存训练

`tools/train_from_cache.py` 实现本实验的训练目标、冻结编码器、AdamW 和 10240 步学习率计划。需要自备 V2 ViT-S 初始化权重与对应种子的原始增强及教师预测缓存；本仓库不包含数据、缓存或权重。

```bash
python tools/train_from_cache.py --initial /path/to/depth_anything_v2_vits.pth \
  --cache-dir /path/to/seed_123/cache --seed 123 --output outputs/seed123
```

`configs/train_seed*.json` 是去除服务器绝对路径的训练次序、运动标签及缓存散列。入口逐文件核对 SHA256，并记录每 100 步日志与阶段权重。使用 `--max-updates 1` 可做单步检查（学习率计划仍按 10240 步）；目前训练入口没有断点恢复功能。入口在原服务器用真实缓存验证了首步损失和原实验一致，**未重新跑完完整训练**；不同硬件和环境不保证完全复现。

## 文件与权重

权重文件默认被 `.gitignore` 排除；不要通过网页直接拖入 `weights/`。若需公开分享模型，请在确认相应权利和许可后通过 GitHub Release 或其他合适的存储单独发布，保持源码仓库轻量。

## 来源与许可

本项目基于 [DepthAnythingAC](https://github.com/HVision-NKU/DepthAnythingAC)，历史参考版本 `f1209ed2e103344b346aef69a7e30c5e602e1ccd`，并包含其派生代码及 DINOv2 相关第三方代码。原项目 README 声明其代码采用 **CC BY-NC 4.0，限非商业用途**；第三方组件各自的版权和许可仍适用，请保留来源并核对具体文件。此仓库不对上游代码重新授予 MIT 等更宽松许可，也不自动授权数据集或权重的再分发。
