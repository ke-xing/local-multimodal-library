# 多模态机器学习大作业一、二

两次实验的代码、可编辑报告、PDF 报告和结果文件分别存放在下列目录。

| 作业 | 代码与运行说明 | 实验报告 | 结果文件 |
| --- | --- | --- | --- |
| 一 · 图像错标检测 | [作业一](作业一/) · [运行说明](作业一/README.md) | [PDF](作业一/report.pdf) · [Word](作业一/report.docx) | [50 条修正标签](作业一/results/noisy_labels.json) · [441 张图像的完整排序](作业一/results/model_ranking.json) |
| 二 · 本地论文与图像检索 | [作业二](作业二/) · [运行说明](作业二/README.md) | [PDF（含运行截图）](作业二/report.pdf) · [Word](作业二/report.docx) | [逐条检索结果](作业二/results/retrieval.json) · [排序对照实验](作业二/results/comparison.json) · [归档与运行记录](作业二/results/demo.json) |

作业一使用 SigLIP 2 从 97 类中筛选错标，并比较两种候选排序规则。运行代码时，将课程提供的 `Experiment1.zip` 放在本仓库根目录，再进入 `作业一/` 按说明执行。

作业二使用多语言 E5 和 SigLIP 2，在 50 篇论文和 128 张图片上验证中英文检索与主题归档。进入 `作业二/` 后可通过 `python main.py --help` 查看命令，通过 `evaluation/download_data.py` 获取实验所用的公开语料。

也可在仓库根目录运行 `python -m pip install -r requirements.txt`，再通过 `python main.py --help` 调用作业二的统一入口。
