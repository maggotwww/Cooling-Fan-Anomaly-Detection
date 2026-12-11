# -*- coding: utf-8 -*-
"""声学模型全量测试：8 个常态文件 + damage + 吹风机（窗口均值评分）。"""
import glob
import os
import sys

import joblib
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
for _path in (ROOT_DIR, SCRIPT_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app import load_audio
from train_acoustic import DATA_DIR, MODEL_PATH, TRAIN_NORMAL_NAMES, acoustic_score_windows

ABNORMAL_NAMES = ("damage1.m4a", "吹风机.m4a")


def test():
    model = joblib.load(MODEL_PATH)
    files = sorted(
        f for f in glob.glob(os.path.join(DATA_DIR, "*"))
        if f.lower().endswith((".m4a", ".wav", ".mp3", ".flac", ".ogg"))
    )
    print("=" * 62)
    print(f"模型: {os.path.basename(MODEL_PATH)}  阈值: {model['threshold']:.4f}")
    print(f"训练窗口: {model.get('train_windows', '-')}  判定方式: 窗口得分均值")
    print("=" * 62)
    passed = 0
    for path in files:
        name = os.path.basename(path)
        y, sr = load_audio(path)
        score = acoustic_score_windows(model, y, sr)
        if name in TRAIN_NORMAL_NAMES:
            expected, label = "正常", "正常" if score >= 0 else "异常"
        elif name in ABNORMAL_NAMES:
            expected, label = "异常", "异常" if score < 0 else "正常"
        else:
            expected, label = "未标注", "正常" if score >= 0 else "异常"
        ok = (label == expected) if expected != "未标注" else None
        if ok is True:
            passed += 1
        flag = "PASS" if ok is True else ("FAIL" if ok is False else "INFO")
        print(f"{flag:<4s} {name:<20s} score={score:+.4f}  预期={expected}  判定={label}")
    print("=" * 62)
    print(f"标注样本通过: {passed}/{len(TRAIN_NORMAL_NAMES) + len(ABNORMAL_NAMES)}")


if __name__ == "__main__":
    test()
