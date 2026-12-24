# 作业一 · 基于多模态模型的噪声标签检测

提交清单见 `results/noisy_labels.json`，每条包含原文件名 `filename` 与修正后的完整类别 `true_label`。实验报告提供[可编辑 Word 版](report.docx)和 [PDF 版](report.pdf)，包括同一分数矩阵上的排序对照、复核预算分析和原图案例。

## 复现

使用 Python 3.11。在具备 CUDA 或 CPU 版 PyTorch 的环境中安装依赖，然后从本目录执行。将课程提供的 Experiment1.zip 放在仓库根目录，代码直接读取其中的标注和内层图片压缩包。

```bash
python -m pip install -r requirements.txt
python detect.py ../Experiment1.zip --review visual_review.json
```

首次运行从 Hugging Face 下载固定版本的 SigLIP 2。离线运行时，将下方模型路径指向本机的权重目录。

```bash
python detect.py ../Experiment1.zip --model ../实验资源/models/siglip2-base-patch16-224 --review visual_review.json
```

只运行自动基线时可省略 `--review` 并指定 `--output baseline`。默认每批 16 张，可用 `--batch-size` 调整。输出排序文件 `results/model_ranking.json` 保存全部 441 张图的原标签、最佳替代标签、余弦相似度和两者之差。`visual_review.json` 记录一条肉眼复核后的类别修订。最终 JSON 按文件名排序。

## 模型来源

Google SigLIP 2，ViT-B/16，224 像素输入。模型版本与文本模板在 `detect.py` 中固定。[模型卡](https://huggingface.co/google/siglip2-base-patch16-224)
