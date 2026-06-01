# 数据集放置说明

本项目支持两种训练数据格式：

1. `jpg + csv/parquet`：图片放在一个目录，元数据表包含图片路径和文本描述。
2. DreamBooth LoRA：少量主题图片放在一个目录，所有图片共用一个 `instance_prompt`。

推荐目录：

```text
data/
  processed/
    ink_images/
      0001.jpg
      0002.jpg
    ink_metadata.csv
    realistic_images/
    realistic_metadata.parquet
    dreambooth_subject/
      subject_01.jpg
```

`ink_metadata.csv` 示例：

```csv
image,caption
0001.jpg,"distant mountains, quiet river, Chinese ink wash painting, xuan paper"
0002.jpg,"small boat under moonlight, traditional Chinese ink wash painting"
```

如果只有图片目录，可以先生成元数据：

```powershell
python scripts/make_metadata.py --image-dir data/processed/ink_images --caption "traditional Chinese ink wash painting, xuan paper" --output data/processed/ink_metadata.csv
```

训练前建议检查：

```powershell
python scripts/validate_dataset.py --metadata-path data/processed/ink_metadata.csv --image-root data/processed/ink_images
```
