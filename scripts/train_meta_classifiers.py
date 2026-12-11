# -*- coding: utf-8 -*-
"""训练元分类器：clf_size.pkl(尺寸) 与 clf_speed.pkl(转速)。

数据来源：DATA 下所有 normal 样本(512维频谱)。
尺寸分类器使用全部 normal 数据；转速分类器只使用文件名明确标注单转速的数据。
"""
import os
import re

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(ROOT_DIR, "models")
DATA_ROOT = os.path.join(os.path.expanduser("~"), "Desktop", "cooling-fan-main", "DATA")
N_POINTS = 512
SIZES = ("8cm", "12cm", "14cm")
SPEEDS = ("h", "m", "l")

PAIR_RE = re.compile(r"(\d+),\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
NAME_RE = re.compile(r"^(\d+cm)_([hmlo]|hmlo)_normal_")


def parse_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        values = [float(v) for _, v in PAIR_RE.findall(f.read())]
    return values if len(values) == N_POINTS else None


def iter_normal_samples():
    for folder in sorted(os.listdir(DATA_ROOT)):
        full = os.path.join(DATA_ROOT, folder)
        if not os.path.isdir(full):
            continue
        m = NAME_RE.match(folder)
        if not m:
            continue
        size, speed = m.group(1), m.group(2)
        rows = []
        for root, _, files in os.walk(full):
            for fn in sorted(files):
                if fn.lower().endswith((".csv", ".txt")):
                    v = parse_file(os.path.join(root, fn))
                    if v is not None:
                        rows.append(v)
        if rows:
            print(f"[normal] {folder}: {len(rows)} 样本 (size={size}, speed={speed})")
        yield size, speed, np.asarray(rows, dtype=float)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    size_x, size_y = [], []
    speed_x, speed_y = [], []
    for size, speed, rows in iter_normal_samples():
        if len(rows) == 0:
            continue
        size_x.append(rows)
        size_y += [size] * len(rows)
        if speed in SPEEDS:
            speed_x.append(rows)
            speed_y += [speed] * len(rows)

    X_size = np.vstack(size_x)
    X_speed = np.vstack(speed_x)
    print(f"\n尺寸分类器样本: {X_size.shape}, 标签分布: "
          f"{ {k: size_y.count(k) for k in SIZES} }")
    print(f"转速分类器样本: {X_speed.shape}, 标签分布: "
          f"{ {k: speed_y.count(k) for k in SPEEDS} }")

    for name, X, y, labels, path in [
        ("size", X_size, size_y, SIZES, "clf_size.pkl"),
        ("speed", X_speed, speed_y, SPEEDS, "clf_speed.pkl"),
    ]:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y)
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        clf.fit(Xtr, ytr)
        acc = clf.score(Xte, yte)
        full = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        full.fit(X, y)
        out = os.path.join(MODELS_DIR, path)
        joblib.dump(full, out)
        print(f"[{name}] holdout 准确率={acc * 100:.2f}% "
              f"(classes={list(full.classes_)}) -> {out}")


if __name__ == "__main__":
    main()
