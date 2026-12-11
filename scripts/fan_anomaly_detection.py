# -*- coding: utf-8 -*-
"""按尺寸(8cm/12cm/14cm)分别训练 IsolationForest 风扇异常检测模型。

遍历 DATA 目录下所有 .zip 与已解压文件夹，zip 内文件用 zipfile 直接读取。
名称含 normal -> 训练集，含 damage -> 测试集。
"""
import os
import re
import glob
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(ROOT_DIR, "models")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_ROOT = os.path.join(os.path.expanduser("~"), "Desktop", "cooling-fan-main", "DATA")
N_POINTS = 512
SIZES = ("8cm", "12cm", "14cm")

PAIR_RE = re.compile(r"(\d+),\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_text(content):
    values = [float(v) for _, v in PAIR_RE.findall(content)]
    return values if len(values) == N_POINTS else None


def read_zip(path, stats):
    rows = []
    names = []
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist()
                     if n.lower().endswith((".csv", ".txt")) and not n.endswith("/")]
            for n in names:
                v = parse_text(zf.read(n).decode("utf-8", errors="ignore"))
                if v is None:
                    stats["bad"] += 1
                    print(f"  [警告] 跳过 {os.path.basename(path)}!{n}: 点数 != {N_POINTS}")
                else:
                    rows.append(v)
    except zipfile.BadZipFile:
        print(f"  [警告] 无法读取 zip: {path}")
        stats["bad"] += 1
    stats["files"] += len(names)
    return rows


def read_folder(path, stats):
    rows = []
    files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
                   + glob.glob(os.path.join(path, "**", "*.txt"), recursive=True))
    for f in files:
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            v = parse_text(fh.read())
        if v is None:
            stats["bad"] += 1
            print(f"  [警告] 跳过 {f}: 点数 != {N_POINTS}")
        else:
            rows.append(v)
    stats["files"] += len(files)
    return rows


def classify(name):
    low = name.lower()
    if low.endswith(".zip"):
        low = low[:-4]
    size = next((s for s in SIZES if s in low), None)
    if size is None:
        return None, None
    if "normal" in low:
        kind = "train"
    elif "damage" in low:
        kind = "test"
    else:
        kind = None
    return size, kind


def collect():
    datasets = {s: {"train": [], "test": []} for s in SIZES}
    stats = {"files": 0, "bad": 0, "read": 0}
    entries = sorted(os.listdir(DATA_ROOT))
    seen = set()

    for entry in entries:
        full = os.path.join(DATA_ROOT, entry)
        size, kind = classify(entry)
        if size is None or kind is None:
            continue

        base = entry.lower()
        if base.endswith(".zip"):
            base = base[:-4]
        if os.path.isdir(full) and os.path.exists(os.path.join(DATA_ROOT, base + ".zip")):
            print(f"[跳过] {entry} (同名 zip 将被读取)")
            continue
        if base in seen:
            continue
        seen.add(base)

        if os.path.isdir(full):
            rows = read_folder(full, stats)
            src = f"文件夹 {entry}"
        elif full.lower().endswith(".zip"):
            rows = read_zip(full, stats)
            src = f"zip {entry}"
        else:
            continue

        stats["read"] += 1
        datasets[size][kind].extend(rows)
        print(f"[{size}/{kind}] {src}: {len(rows)} 样本")
    return datasets, stats


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"数据根目录: {DATA_ROOT}")
    datasets, stats = collect()

    total_zip = sum(1 for e in os.listdir(DATA_ROOT) if e.lower().endswith(".zip"))
    print(f"\n共读取数据源 {stats['read']} 个 (zip 文件总数: {total_zip}), "
          f"解析文件 {stats['files']} 个, 跳过 {stats['bad']} 个")

    for size in SIZES:
        train = np.asarray(datasets[size]["train"], dtype=float)
        test = np.asarray(datasets[size]["test"], dtype=float)
        print(f"\n=== {size} ===")
        print(f"训练集(normal): {train.shape[0]} 样本, 测试集(damage): {test.shape[0]} 样本")

        if train.shape[0] == 0:
            print(f"[跳过] {size} 无正常数据，不训练")
            continue

        model = IsolationForest(n_estimators=200, contamination=0.05,
                                random_state=42, n_jobs=-1)
        model.fit(train)
        model_path = os.path.join(MODELS_DIR, f"model_{size}.pkl")
        joblib.dump(model, model_path)
        print(f"模型已保存: {model_path}")

        train_scores = model.score_samples(train)
        mean_train = float(np.mean(train_scores))
        print(f"正常平均分: {mean_train:.4f}")

        if test.shape[0] == 0:
            print(f"[注意] {size} 无损伤数据，跳过直方图")
            continue

        test_scores = model.score_samples(test)
        thresh = float(np.percentile(train_scores, 5))
        rate = float(np.mean(test_scores < thresh))
        print(f"损伤平均分: {float(np.mean(test_scores)):.4f}, "
              f"5%分位阈值: {thresh:.4f}, 检出率: {rate * 100:.2f}%")

        bins = np.linspace(min(train_scores.min(), test_scores.min()),
                           max(train_scores.max(), test_scores.max()), 50)
        plt.figure(figsize=(9, 5))
        plt.hist(train_scores, bins=bins, alpha=0.65,
                 label=f"Normal (n={len(train_scores)}, mean={mean_train:.3f})")
        plt.hist(test_scores, bins=bins, alpha=0.65,
                 label=f"Damage (n={len(test_scores)}, mean={float(np.mean(test_scores)):.3f})")
        plt.axvline(thresh, color="red", linestyle="--", linewidth=1.5,
                    label=f"5% threshold={thresh:.3f}")
        plt.xlabel("IsolationForest score (higher = more normal)")
        plt.ylabel("Count")
        plt.title(f"{size} fan: normal vs damage score distribution")
        plt.legend()
        plt.tight_layout()
        fig_path = os.path.join(RESULTS_DIR, f"score_{size}.png")
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"直方图已保存: {fig_path}")


if __name__ == "__main__":
    main()
