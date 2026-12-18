"""Draw the figures in results/. Usage: python plots.py <fsdd-recordings-dir> <results-dir>"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Chinese labels: use a CJK font if one is installed
for f in font_manager.findSystemFonts():
    if any(k in f.lower() for k in ("wqy", "notosanscjk", "notosanssc", "msyh", "simhei", "pingfang")):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

rec, d = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asr_gmm as A

res = json.load(open(os.path.join(d, "results.json")))
C = res["configs"]
keys = ["clean", "20 dB", "10 dB", "5 dB", "0 dB"]
xl = ["无噪声", "20 dB", "10 dB", "5 dB", "0 dB"]
names = {"A_baseline": "A 基线", "B_spectral_subtraction": "B + 谱减降噪",
         "C_subtraction_plus_noisy_training": "C + 谱减 + 加噪训练"}
cols = {"A_baseline": "#9aa4b8", "B_spectral_subtraction": "#5b7cf0", "C_subtraction_plus_noisy_training": "#1240e0"}

fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
for k, r in C.items():
    y = [100 * r["acc"][s] for s in keys]
    ax.plot(xl, y, marker="o", lw=2.2, color=cols[k], label=names[k])
    for xi, yi in zip(xl, y):
        if k != "B_spectral_subtraction":
            ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points", xytext=(0, -13 if k == "A_baseline" else 7), ha="center", fontsize=8, color=cols[k])
ax.set_ylabel("测试集准确率 (%)")
ax.set_xlabel("测试音频加白噪声后的信噪比")
ax.set_ylim(0, 105)
ax.grid(alpha=.3)
ax.legend(frameon=False, fontsize=9, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(d, "acc_vs_snr.png"))

cm = np.array(C["A_baseline"]["confusion_clean"])
fig, ax = plt.subplots(figsize=(4.4, 4), dpi=150)
ax.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 15 else "#222")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("识别结果"); ax.set_ylabel("真实数字")
ax.set_title(f"混淆矩阵（无噪声，300 条测试音频，准确率 {100*C['A_baseline']['acc']['clean']:.0f}%）", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(d, "confusion_clean.png"))

x = A.load(os.path.join(rec, "7_jackson_0.wav"))
xe = np.append(x[0], x[1:] - 0.97 * x[:-1])
fr = A.frames(xe)
spec = np.abs(np.fft.rfft(fr * A.WIN, A.NFFT)) ** 2 / A.NFFT
keep = A.vad_spec(spec)
A.DENOISE = False
m = A.mfcc(x)
fig, axs = plt.subplots(3, 1, figsize=(7, 5), dpi=150, gridspec_kw={"height_ratios": [1, 1.2, 1]})
t = np.arange(len(x)) / A.SR
axs[0].plot(t, x, lw=.6, color="#1240e0")
ft = (np.arange(len(keep)) * A.HOP + A.FRAME / 2) / A.SR
axs[0].fill_between(ft, -1, 1, where=keep, color="#ffb020", alpha=.25, step="mid", label="VAD 判为语音的帧")
axs[0].set_xlim(0, t[-1]); axs[0].set_ylim(-1.05, 1.05)
axs[0].set_title("① 波形与语音活动检测（数字 7）", fontsize=9, loc="left")
axs[0].legend(frameon=False, fontsize=8, loc="upper right")
axs[1].imshow(np.log(spec.T + 1e-10), origin="lower", aspect="auto", cmap="magma",
              extent=[0, t[-1], 0, A.SR / 2])
axs[1].set_ylabel("Hz"); axs[1].set_title("② 功率谱（25 ms 帧，10 ms 帧移）", fontsize=9, loc="left")
axs[2].imshow(m.T, origin="lower", aspect="auto", cmap="coolwarm")
axs[2].set_ylabel("MFCC 维"); axs[2].set_xlabel("语音帧序号")
axs[2].set_title("③ 13 维 MFCC（倒谱均值归一化后）→ 送入 10 个 GMM 打分", fontsize=9, loc="left")
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(d, "pipeline_example.png"))
print("ok")
