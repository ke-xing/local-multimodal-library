# 本地多模态文献与图像助手

用中文或英文描述查找本地论文与图片。论文结果包含 PDF 路径、页码及相关原文；图片结果返回与描述最接近的照片。单篇或整批 PDF 可按用户给定的主题移动到子文件夹。

[实验报告（PDF，含运行截图）](report.pdf) · [可编辑报告（Word）](report.docx) · [查询与逐条评测结果](results/retrieval.json) · [命令行运行记录](results/demo.json) · [三种论文排序与图像前五精度](results/comparison.json)

## 安装

实测环境为 Linux、Python 3.11、PyTorch 2.8、Transformers 5.2。支持 CPU 和 CUDA。PDF 提取依赖 Poppler 的 `pdftotext`，请先将它加入 PATH。Ubuntu 可执行以下命令。

```bash
sudo apt-get install poppler-utils
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --help
```

首次使用相应功能时自动下载模型。离线运行可设置 `MM_E5_DIR` 和 `MM_SIGLIP_DIR` 为两个模型的完整快照目录。用 `MM_DEVICE=cpu` 可强制 CPU 推理。默认索引为当前目录的 `.mm-library/index.sqlite3`，可用环境变量 `MM_DB` 指定其他索引，也可在子命令前传入 `--db 路径`。

## 使用自己的数据

```bash
python main.py index_papers ./papers
python main.py index_images ./pictures
python main.py search_paper "哪篇论文使用残差连接训练深层卷积网络？" --top-k 3
python main.py search_paper "如何学习句向量？" --files-only --top-k 5
python main.py search_image "一只斑马" --top-k 3
python main.py add_paper ./inbox/new.pdf --topics "CV,NLP,RL" --dest ./library
python main.py organize_papers ./inbox --topics "CV,NLP,RL" --dest ./library
```

两条导入命令会递归扫描目录。再次导入时复用路径、大小、修改时间和编码器版本均匹配的文件。支持 JPEG、PNG、WebP、BMP 和 TIFF。扫描版 PDF 需先做 OCR。输出是 JSON，索引或归档遇到不可处理的文件时会列出文件与错误，并返回非零退出码。

归档命令会移动原 PDF。省略 `--dest` 时，批量归档在输入目录下建主题文件夹，单篇归档在文件的父目录下建文件夹。遇到不同来源的同名文件会追加序号。输入库外部移动或更新的文件可通过重新导入新位置刷新；搜索时跳过已不存在的路径。

## 检索与分类

- 文献使用 multilingual-e5-small。每页文本按最多 950 字符切块，相邻块重叠约 120 字符。模型对查询和正文分别使用 `query:` 与 `passage:` 前缀，对非填充词元做平均池化和 L2 归一化。排序分数由最相关片段（70%）和前六个片段的平均相似度（30%）组成，以减少单处引用带来的误命中。返回页码取自最相关片段，从 PDF 第 1 页开始。[E5 模型卡](https://huggingface.co/intfloat/multilingual-e5-small)
- 图片使用 SigLIP 2 ViT-B/16（224 像素）。图像由像素编码，查询由对应文本编码器编码。在共享空间中按余弦相似度降序排列。[SigLIP 2 模型卡](https://huggingface.co/google/siglip2-base-patch16-224)
- 自动归档使用前六个正文片段的均值，和各主题的文本向量比较。内置 CV、NLP、RL、Multimodal、Generative、Robotics 的主题描述，也接受自定义的中文或英文主题。主题重叠的论文会被分入得分最高的一个文件夹。
- 文件路径、页码、原文片段和 float32 向量保存在 SQLite。查询按批次做矩阵乘法，适合课程规模的本地资料库。相似度用于同一模态内排序。

## 复现实验

```bash
python evaluation/download_data.py demo-data
python main.py index_papers demo-data/papers
python main.py index_images demo-data/coco128/images/train2017
python evaluation/evaluate.py --db .mm-library/index.sqlite3 --labels demo-data/coco128/labels/train2017
python evaluation/compare_rankings.py --db .mm-library/index.sqlite3 --labels demo-data/coco128/labels/train2017
```

参考集包含附录中的 50 篇论文与全部 128 张 COCO128 图片。`evaluation/queries.json` 固定了 6 条论文查询和 6 条图像查询。论文按预设 arXiv 编号判断命中，图像按 COCO 实例类别判断。COCO 标注只在评估脚本中读取。[COCO128 数据说明](https://docs.ultralytics.com/datasets/detect/coco128/)
