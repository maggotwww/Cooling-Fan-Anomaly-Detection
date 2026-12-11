# -*- coding: utf-8 -*-
"""真实声学常态模型：滑动窗口扩增 + 宽松单类 RBF 边界。"""
import glob
import os
import sys

import joblib
import numpy as np
from sklearn.svm import OneClassSVM

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DATA_DIR = r"C:\Users\lyh20\Desktop\实际数据"
MODELS_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "model_acoustic_baseline.pkl")
AUDIO_EXT = (".m4a", ".wav", ".mp3", ".flac", ".ogg")
TRAIN_NORMAL_NAMES = (
    "12月10日.m4a", "ROG电脑.m4a", "cwx电脑.m4a", "我的.m4a",
    "我的2.m4a", "盐龙大道.m4a", "卢雨轩.m4a", "cb的拯救者.m4a",
)
WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
OCS_NU = 0.05
OCS_GAMMA = 0.005
THRESHOLD_SIGMA = 2.5


def acoustic_transform(features):
    feats = np.asarray(features, dtype=float)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    log = np.log1p(feats)
    return (log - log.mean(axis=1, keepdims=True)) / (log.std(axis=1, keepdims=True) + 1e-9)


def slice_windows(y, sr):
    size = max(1, int(WINDOW_SECONDS * sr))
    step = max(1, int(HOP_SECONDS * sr))
    if y.size < size:
        return [y]
    return [y[s:s + size] for s in range(0, y.size - size + 1, step)]


def acoustic_score(model, features):
    estimator = model["estimator"]
    threshold = model["threshold"]
    raw = estimator.score_samples(acoustic_transform(features))[0]
    return float(raw - threshold)


def acoustic_score_windows(model, y, sr):
    from app import audio_features_from_signal

    windows = slice_windows(y, sr)
    feats = np.asarray([audio_features_from_signal(w, sr) for w in windows])
    raw = model["estimator"].score_samples(acoustic_transform(feats))
    return float(np.mean(raw - model["threshold"]))


def train():
    from app import audio_features_from_signal, load_audio

    files = sorted(
        f for f in glob.glob(os.path.join(DATA_DIR, "*"))
        if f.lower().endswith(AUDIO_EXT)
    )
    by_name = {os.path.basename(f): f for f in files}
    normal_files = [by_name[n] for n in TRAIN_NORMAL_NAMES if n in by_name]
    if len(normal_files) != len(TRAIN_NORMAL_NAMES):
        missing = [n for n in TRAIN_NORMAL_NAMES if n not in by_name]
        raise RuntimeError(f"缺少训练常态音频：{missing}")

    window_feats = []
    for f in normal_files:
        y, sr = load_audio(f)
        windows = slice_windows(y, sr)
        print(f"{os.path.basename(f):<20s} 时长 {len(y) / sr:5.2f}s -> {len(windows):3d} 个窗口")
        for w in windows:
            window_feats.append(audio_features_from_signal(w, sr))

    x = np.asarray(window_feats)
    transformed = acoustic_transform(x)
    estimator = OneClassSVM(nu=OCS_NU, kernel="rbf", gamma=OCS_GAMMA).fit(transformed)
    raw_train = estimator.score_samples(transformed)
    threshold = float(raw_train.mean() - THRESHOLD_SIGMA * raw_train.std())
    model = {
        "estimator": estimator,
        "threshold": threshold,
        "window_seconds": WINDOW_SECONDS,
        "hop_seconds": HOP_SECONDS,
        "train_windows": len(window_feats),
        "normal_files": list(TRAIN_NORMAL_NAMES),
        "nu": OCS_NU,
        "gamma": OCS_GAMMA,
        "threshold_sigma": THRESHOLD_SIGMA,
    }
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("=" * 54)
    print(f"扩增后训练样本 {len(window_feats)} 条（{WINDOW_SECONDS:g}s 窗口 / {HOP_SECONDS:g}s 步长）")
    print(f"模型 = OneClassSVM(nu={OCS_NU}, kernel=rbf, gamma={OCS_GAMMA})")
    print(f"阈值 = 正常窗口均值 - {THRESHOLD_SIGMA:g}×标准差 = {threshold:.4f}")
    print("=" * 54)
    for f in files:
        y, sr = load_audio(f)
        score = acoustic_score_windows(model, y, sr)
        label = "正常" if score >= 0 else "异常"
        print(f"{os.path.basename(f):<20s} score={score:+.4f}  {label}")
    print("=" * 54)


if __name__ == "__main__":
    train()
