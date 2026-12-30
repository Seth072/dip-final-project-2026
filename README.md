# 数字图像处理期末大作业

[阅读完整实验报告](report/report.md) · [PDF 报告](report/report.pdf) · [Word 可编辑版](report/report.docx)

姓名：________________　学号：________________  
公开仓库：https://github.com/Seth072/dip-final-project-2026

本项目包含卷积与频谱分析、完整 Canny、五张电梯厅自拍图的特征匹配与透视拼接。姓名和学号按要求暂留空白。课程截止说明为 1 月 11 日 08:00，结合本次发布时间对应 2027 年 1 月 11 日；以课程平台正式通知为准。

## 环境与运行

实测：Windows-11-10.0.26300-SP0，AMD Ryzen 7 7745HX with Radeon Graphics，内存 15.29 GiB，Python 3.13.5。依赖固定在 requirements.txt。核心算法使用 NumPy，OpenCV 用于允许的 SIFT/ORB、匹配、参照实验与图像编解码。

```bash
python -m pip install -r requirements.txt
python run_all.py
python -m unittest discover -s tests -v
python verify_project.py
python build_report.py
```

分题运行：

```bash
python q1_conv_freq/main.py --data data/q1 --out results/q1 --repeats 5
python q2_edge/main.py --data data/q2 --out results/q2
python q3_stitching/main.py --data data/q3 --out results/q3 --max-side 1100
```

程序已兼容含中文路径。第三题按文件名排序读入 01.jpg～05.jpg，以第 3 帧为基准。测试照片和课程数据已包含在仓库，运行无需重新下载；prepare_photos.py 只用于记录初次整理过程，复现时无需执行。所有输入图与结果均小于 50 MB。

## 目录

```text
q1_conv_freq/       自实现直接、可分离卷积，Sobel，DFT 幅相实验
q2_edge/            Canny 五步、插值 NMS、LoG 过零和噪声实验
q3_stitching/       SIFT/ORB、匹配、归一化 DLT、RANSAC、逆向投影和羽化
data/               课程固定测试图、五张用户自拍图及来源清单
results/            原始数值 CSV/JSON、各步图像和全景
report/             六章节实验报告与工具说明
tests/              针对方向、连通和几何的独立数值用例
run_all.py          依次执行三题
build_report.py     从实际 JSON 生成 Markdown 报告与本 README
verify_project.py   核验输入校验值、结果和报告资源
```

## 主要结果

31×31 复制边界高斯核：直接与分离最大误差 8.242e-13，实测加速 18.84 倍。Canny 共享梯度参考 IoU：建筑 0.9733，村镇 0.9346。五帧拼接画布 1723×825，主模型各相邻对内点平均重投影误差 0.305～0.498 px。

![直接覆盖全景](results/q3/panorama.jpg)

照片中的电梯门、墙面和突出面板不完全共面，直接覆盖仍有局部错位和亮度阶跃；羽化减轻硬接缝但会产生重影。报告包含这些缺陷、与 OpenCV 的独立对照、普通 DLT 抗粗差失败案例以及参考帧敏感性，不把小的内点误差当成全局无误差。

## 自实现与对照边界

- 核心卷积没有调用 filter2D/GaussianBlur/sepFilter2D；filter2D 只在第一题独立数值参照使用。
- Canny 核心的平滑、梯度、NMS、双阈值和 BFS 全部直接实现；官方 Canny 仅在对照中调用。
- DLT/RANSAC 主结果来自 geometry.py；findHomography 只用于参考模型。
- 自实现逆向双线性透视变换与 warpPerspective 的内部区域比较，MAE 约 0～0.027 灰度级；另输出羽化融合。
- 报告使用原始 CSV/JSON 生成。重新跑实验会改变耗时，请随后运行 build_report.py 同步报告；Word/PDF 是本次冻结版本，重新排版需 Pandoc 和 Word/LibreOffice。

## 来源和工具说明

课程要求与数据：zhangshaoming-tongji/DIP 的 exam 目录，原说明保留在 course_requirements/ 和 data/SOURCES.md；自拍图由用户提供，原文件名和 SHA-256 见 data/q3/provenance.json。数据按原许可使用，尤其 pan_town 的 CC BY-NC-SA 4.0 不改变。

本项目使用 OpenAI Codex 辅助编写、调试、实验执行、图表与报告生成，具体范围及尚需作者复核的事项见报告末尾《参考资料与工具使用说明》。没有把 AI 辅助写成“未使用”，也没有使用外部现成实验结果。
