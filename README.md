# 古诗转水墨画：Stable Diffusion v1.5 + PyTorch LoRA 微调

本项目用于课程设计“大模型模块：古诗转水墨画”。代码基于 Python、PyTorch、Diffusers 实现，覆盖基础文生图、jpg-csv/parquet 数据集加载、LoRA 微调、DreamBooth LoRA、参数搜索和 CLIP 效果评估。

## 项目结构

```text
configs/                 实验配置
data/                    数据集说明与本地数据目录
docs/PLAN.md             实验计划
scripts/infer.py         古诗生成水墨图
scripts/train_lora.py    LoRA / DreamBooth LoRA 微调
scripts/grid_search.py   参数搜索与对比图
scripts/evaluate.py      CLIP 图文一致性评估
scripts/demo_gradio.py   可视化演示
src/poem_ink/            核心源码
tests/                   轻量测试
```

## 环境安装

建议 Python 3.10+。RTX 3090 可按 CUDA 版本安装 PyTorch，例如 CUDA 12.1：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
```

如果使用 Hugging Face 权重需要登录：

```powershell
huggingface-cli login
```

## 1. 复现 Stable Diffusion v1.5 文生图

```powershell
python scripts/infer.py --config configs/infer_ink.yaml
```

输出位于 `outputs/samples/`，同时保存 `metadata_*.json`，里面包含古诗、实际提示词、负向提示词、参数和图片路径。

也可以临时传入古诗：

```powershell
python scripts/infer.py --poem "空山新雨后，天气晚来秋。明月松间照，清泉石上流。"
```

本机 8GB 显存可先跑低显存 smoke 配置：

```powershell
.\.venv\python.exe scripts/infer.py --config configs/infer_smoke_low_vram.yaml --seed 43
```

已验证样图：`outputs/smoke/poem_ink_20260530_174021_00.png`。

如果想生成更漂亮、更接近传统山水长卷的水墨图，推荐使用精品水墨配置：

```powershell
.\.venv\python.exe scripts/infer.py --config configs/infer_ink_beauty.yaml --poem "浔阳江头夜送客，枫叶荻花秋瑟瑟。主人下马客在船，举酒欲饮无管弦。"
```

输出位于 `outputs/beauty/`。这套配置使用 `master_ink` 风格提示词、DPM-Karras 采样器、768x448 横幅尺寸和较轻的中国画 LoRA 权重，重点增强远山淡墨、近山重墨、云雾留白、干笔皴法和宣纸质感。若想多试几组参数再挑图：

```powershell
.\.venv\python.exe scripts/grid_search.py --config configs/grid_search_beauty.yaml
```

输出位于 `outputs/grid_search_beauty/`。

## 2. 准备 jpg-csv/parquet 数据集

CSV 示例：

```csv
image,caption
0001.jpg,"distant mountains, Chinese ink wash painting, xuan paper"
0002.jpg,"small boat in mist, monochrome ink wash landscape"
```

检查数据集：

```powershell
python scripts/validate_dataset.py --metadata-path data/processed/ink_metadata.csv --image-root data/processed/ink_images
```

## 3. LoRA 微调水墨风格

编辑 `configs/train_lora_ink.yaml` 中的数据路径后运行：

```powershell
accelerate config
accelerate launch scripts/train_lora.py --config configs/train_lora_ink.yaml
```

微调结果保存到：

```text
checkpoints/poem_ink_lora/final/
```

使用 LoRA 生成：

```powershell
python scripts/infer.py --config configs/infer_ink.yaml --lora-path checkpoints/poem_ink_lora/final
```

本机已用 `configs/train_lora_smoke.yaml` 做过 1 step 低显存验证，确认数据集读取、LoRA 反传、权重保存和 LoRA 加载推理都能跑通：

```powershell
.\.venv\python.exe scripts/train_lora.py --config configs/train_lora_smoke.yaml
```

## 4. 其他数据集：写实风格微调

将写实图像与描述放到 `data/processed/realistic_images` 和 `data/processed/realistic_metadata.parquet`，然后运行：

```powershell
accelerate launch scripts/train_lora.py --config configs/train_lora_realistic.yaml
```

这部分用于对比“同一基础模型在不同数据集上学到不同视觉风格”的效果。

## 5. DreamBooth LoRA

把少量主题图片放到 `data/processed/dreambooth_subject/`，修改 `configs/dreambooth_lora.yaml` 的 `instance_prompt`，然后运行：

```powershell
accelerate launch scripts/train_lora.py --config configs/dreambooth_lora.yaml
```

该配置会同时训练 UNet LoRA 和文本编码器 LoRA，适合展示“更强的主题绑定能力”和“更高显存占用”的差异。

## 6. 参数搜索与效果评估

生成 CFG、采样步数、seed 对比图：

```powershell
python scripts/grid_search.py --config configs/grid_search.yaml
```

计算 CLIP 图文相似度：

```powershell
python scripts/evaluate.py --metadata-json outputs/samples/metadata_xxx.json
```

## 代码原理简述

Stable Diffusion 在潜空间中训练扩散模型。训练时，图片先经 VAE 编码为 latent，再随机采样时间步并加入高斯噪声；UNet 结合文本编码器输出的语义向量预测噪声，使用 MSE 损失优化。LoRA 不更新 UNet 原权重，而是在注意力层的线性投影上学习低秩增量矩阵，因此显存占用和可训练参数量都更小。

本项目的 `scripts/train_lora.py` 明确实现了这一流程：`vae.encode -> add_noise -> text_encoder -> unet -> mse_loss -> optimizer.step`。这便于在报告中解释底层算法，而不是只调用现成训练脚本。

## 改进方向

- 使用更高质量的诗画配对数据，并统一 caption 风格。
- 增加中文语义理解或翻译模型，让诗句意象映射更准确。
- 尝试 ControlNet、IP-Adapter 或 SDXL，增强构图控制与细节质量。
- 做人工评分表，从水墨感、诗意贴合、构图、伪影四个维度评估。
- 对文本编码器 LoRA 与 UNet-only LoRA 做消融实验。

## 要求对应

逐条对应课程要求的代码、命令和产物见 `docs/REQUIREMENTS_MAPPING.md`；实验结果见 `docs/EXPERIMENT_RESULTS.md`；官方资料记录见 `docs/SOURCES.md`。

自动审计当前实验产物：

```powershell
.\.venv\python.exe scripts/audit_experiment.py
```

输出：`docs/STRICT_COMPLIANCE_AUDIT.md`。

参考图风格横幅水墨拓展：

```powershell
.\.venv\python.exe scripts/infer.py --config configs/infer_panoramic_reference_lora.yaml --seed 20260531
.\.venv\python.exe scripts/compose_panoramic_scroll.py --input outputs/panoramic_reference/poem_ink_20260531_151848_00.png --output outputs/panoramic_reference/final_reference_scroll_layered.png --seed 20260606 --peaks none
```

优化版横幅会把画面拆成远山淡墨、中景灰墨、近景重墨三层，并加入云雾留白、宣纸纹理、山石皴擦、局部破墨飞白、右上写意梅枝和疏密不一的远鸟。最终展示图见 `outputs/panoramic_reference/final_reference_scroll_layered.png`，对比图见 `outputs/panoramic_reference/panoramic_reference_comparison_layered.jpg`。

说明：`final_reference_scroll_layered.png` 是最终展示版；Stable Diffusion v1.5 复现、LoRA 微调、DreamBooth LoRA 和 PyTorch 训练流程仍保留在本项目原有脚本与产物中；脚本合成版保存在 `outputs/panoramic_reference/final_reference_scroll_layered_scripted_v3.png`。
