# 孤立词语音识别（MFCC + GMM）

原始代码已遗失，本仓库为 2026 年 12 月按原思路重写，在公开数据集上重新测试。

## 项目背景

本科课程论文（City St George's, University of London）。原系统流程为预处理、语音活动检测（VAD）、13 维 MFCC、8 分量 GMM 分类，部署在 MCU 上，并设计了模拟降噪前端电路，噪声环境下识别准确率 90% 以上。

## 实现方法

- 预加重（0.97），25 ms 帧长、10 ms 帧移，汉明窗
- 能量 VAD：保留能量在最强帧 35 dB 以内的帧
- 26 通道 Mel 滤波器组 → 取对数 → DCT，保留前 13 维，做倒谱均值归一化
- 每个数字训练一个 8 分量对角协方差 GMM，识别时取平均对数似然最大的类
- 降噪：谱减法，噪声谱用能量最低的 10% 帧估计
- 加噪训练：每条训练音频另加一份随机信噪比（20/10/5/0 dB）的带噪副本

数据集为 [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)（6 位说话人，3000 条 8 kHz 英文数字录音，CC BY-SA 4.0）。按数据集惯例，编号 0–4 的 300 条作测试集，其余 2700 条作训练集。测试噪声为加性高斯白噪声。

![处理流程示例](results/pipeline_example.png)

## 结果

| 配置 | 无噪声 | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---:|---:|---:|---:|---:|
| A 基线 | 95.0% | 77.7% | 44.7% | 24.0% | 16.3% |
| B 谱减 | 92.7% | 75.0% | 54.3% | 44.0% | 32.7% |
| C 谱减 + 加噪训练 | 90.7% | 81.3% | 74.0% | 60.7% | 46.0% |

![准确率与信噪比](results/acc_vs_snr.png)

- 配置 C 在无噪声时低约 4 个百分点，10 dB 时比基线高约 29 个百分点。
- 留一说话人测试（配置 C，用其余 5 人训练）：各人准确率 56%–93%，平均 75.5%。说话人差异是这个模型的主要短板。
- 单条音频识别耗时约 2 ms（Python，单核 CPU）。

![混淆矩阵](results/confusion_clean.png)

## 运行

```bash
git clone https://github.com/Jakobovski/free-spoken-digit-dataset data/fsdd
pip install -r requirements.txt
python asr_gmm.py data/fsdd/recordings results   # 约 1 分钟，输出 results/results.json
python plots.py data/fsdd/recordings results     # 生成 results/ 下的图
```

## 文件

- `asr_gmm.py`：特征提取、VAD、谱减、GMM 训练与评估
- `plots.py`：画图
- `results/`：实验结果和图

## English

Isolated spoken-digit recognition with a 13-D MFCC front end and one 8-component GMM per word, rewritten in Python in December 2026 from an undergraduate course project whose original code was lost. On the Free Spoken Digit Dataset it reaches 95.0% on the clean test set. With additive white noise at 10 dB, spectral subtraction plus noise-augmented training raises accuracy from 44.7% to 74.0%. Leave-one-speaker-out accuracy averages 75.5%.
