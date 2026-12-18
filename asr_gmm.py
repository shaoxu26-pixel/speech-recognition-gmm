"""
Isolated spoken-digit recognition: VAD -> 13-D MFCC -> one 8-component GMM per word.
Rewritten in December 2026; the original course-project code was lost.

Data: Free Spoken Digit Dataset (FSDD), CC BY-SA 4.0,
      https://github.com/Jakobovski/free-spoken-digit-dataset
Split: the dataset's standard split, recordings with index 0-4 are test (300 clips),
       index 5-49 are training (2700 clips); all 6 speakers appear in both.
Extra check: leave-one-speaker-out (train on 5 speakers, test on the unseen 6th).
Noise test: white Gaussian noise is added to the test clips at 20/10/5/0 dB SNR.
Three configurations are compared:
  A baseline; B + spectral subtraction (software stand-in for the original analogue
  noise-reduction front end); C = B + multi-condition training (one noisy copy of every
  training clip). Noise is drawn from a seeded generator, so runs are repeatable.

Usage: python asr_gmm.py <fsdd-recordings-dir> <results-dir>
"""
import sys, os, glob, json, time
import numpy as np
import soundfile as sf
from scipy.fft import dct
from sklearn.mixture import GaussianMixture

SR = 8000
FRAME = int(0.025 * SR)   # 25 ms
HOP = int(0.010 * SR)     # 10 ms
NFFT = 256
NMEL = 26
NCEP = 13
NMIX = 8
RNG = np.random.default_rng(0)


def mel_filterbank(sr=SR, nfft=NFFT, nmel=NMEL):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    mels = np.linspace(hz2mel(0), hz2mel(sr / 2), nmel + 2)
    bins = np.floor((nfft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((nmel, nfft // 2 + 1))
    for i in range(1, nmel + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        for k in range(l, c):
            fb[i - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[i - 1, k] = (r - k) / max(r - c, 1)
    return fb


FB = mel_filterbank()
WIN = np.hamming(FRAME)


def frames(x):
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx]


def vad_spec(spec, thresh_db=-35):
    """Energy VAD: keep frames within `thresh_db` of the loudest frame."""
    e = 10 * np.log10(np.sum(spec, axis=1) + 1e-10)
    keep = e > (e.max() + thresh_db)
    return keep if keep.sum() >= 5 else np.ones_like(keep)


DENOISE = False


def spectral_subtraction(spec):
    """Estimate the noise floor from the quietest 10% of frames and subtract it."""
    e = spec.sum(axis=1)
    q = spec[e <= np.quantile(e, 0.1)]
    noise = q.mean(axis=0) if len(q) else spec.min(axis=0)
    return np.maximum(spec - 1.5 * noise, 0.02 * spec)


def mfcc(x):
    x = x - np.mean(x)
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])          # pre-emphasis
    fr = frames(x)
    spec = np.abs(np.fft.rfft(fr * WIN, NFFT)) ** 2 / NFFT
    if DENOISE:
        spec = spectral_subtraction(spec)
    spec = spec[vad_spec(spec)]
    logmel = np.log(spec @ FB.T + 1e-10)
    c = dct(logmel, type=2, axis=1, norm="ortho")[:, :NCEP]
    return c - c.mean(axis=0)                             # cepstral mean normalisation


def load(path):
    x, sr = sf.read(path, dtype="float64")
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, (path, sr)
    return x / (np.max(np.abs(x)) + 1e-9)


def add_noise(x, snr_db):
    if snr_db is None:
        return x
    p = np.mean(x ** 2)
    n = RNG.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(x))
    return x + n


def train(items, multi_condition=False):
    models = {}
    for d in range(10):
        xs = [x for (x, lab, _) in items if lab == d]
        if multi_condition:   # add one noisy copy of each clip at a random SNR in {20, 10, 5, 0} dB
            xs = xs + [add_noise(x, int(RNG.choice([20, 10, 5, 0]))) for x in xs]
        X = np.vstack([mfcc(x) for x in xs])
        g = GaussianMixture(NMIX, covariance_type="diag", max_iter=200, random_state=0, reg_covar=1e-3)
        models[d] = g.fit(X)
    return models


def predict(models, x):
    f = mfcc(x)
    scores = [models[d].score(f) for d in range(10)]  # mean log-likelihood per frame
    return int(np.argmax(scores))


def evaluate(models, items, snr=None):
    cm = np.zeros((10, 10), int)
    for (x, lab, _) in items:
        cm[lab, predict(models, add_noise(x, snr))] += 1
    return cm


def main(rec_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    data = []
    for p in sorted(glob.glob(os.path.join(rec_dir, "*.wav"))):
        lab, spk, idx = os.path.basename(p)[:-4].split("_")
        data.append((load(p), int(lab), spk, int(idx)))
    tr = [(x, l, s) for (x, l, s, i) in data if i >= 5]
    te = [(x, l, s) for (x, l, s, i) in data if i < 5]
    speakers = sorted({s for (_, _, s, _) in data})
    res = {"dataset": "FSDD", "n_clips": len(data), "speakers": len(speakers),
           "n_train": len(tr), "n_test": len(te), "mfcc": NCEP, "gmm_components": NMIX}

    global DENOISE
    configs = [("A_baseline", False, False), ("B_spectral_subtraction", True, False),
               ("C_subtraction_plus_noisy_training", True, True)]
    res["configs"] = {}
    for name, den, mc in configs:
        DENOISE = den
        t0 = time.time()
        models = train(tr, multi_condition=mc)
        r = {"denoise": den, "multi_condition_training": mc, "train_seconds": round(time.time() - t0, 1), "acc": {}}
        for snr in [None, 20, 10, 5, 0]:
            cm = evaluate(models, te, snr)
            key = "clean" if snr is None else f"{snr} dB"
            r["acc"][key] = round(float(np.trace(cm) / cm.sum()), 4)
            if snr is None:
                r["confusion_clean"] = cm.tolist()
            if snr == 10:
                r["confusion_10dB"] = cm.tolist()
            print(name, key, r["acc"][key], flush=True)
        res["configs"][name] = r
    # final system = config C; timing + leave-one-speaker-out use it
    DENOISE = True
    x0 = te[0][0]
    t0 = time.time()
    for _ in range(50):
        predict(models, x0)
    res["ms_per_clip"] = round((time.time() - t0) / 50 * 1000, 2)

    loso = {}
    for spk in speakers:
        trs = [(x, l, s) for (x, l, s, _) in data if s != spk]
        tes = [(x, l, s) for (x, l, s, _) in data if s == spk]
        cm = evaluate(train(trs, multi_condition=True), tes)
        loso[spk] = round(float(np.trace(cm) / cm.sum()), 4)
        print("LOSO", spk, loso[spk], flush=True)
    res["leave_one_speaker_out"] = loso
    res["loso_mean"] = round(float(np.mean(list(loso.values()))), 4)

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
