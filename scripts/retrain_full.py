# -*- coding: utf-8 -*-
"""全量数据重训：遍历 DATA 下所有 12cm 的 normal/damage 数据重新训练 IsolationForest。"""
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
MODEL_PATH = os.path.join(MODELS_DIR, "anomaly_model.pkl")
FIG_PATH = os.path.join(RESULTS_DIR, "score_distribution.png")

PAIR_RE = re.compile(r"(\d+),\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_text(content):
    values = [float(v) for _, v in PAIR_RE.findall(content)]
    if len(values) != N_POINTS:
        return None
    return values


def load_zip(path):
    rows = []
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist()
                     if n.lower().endswith((".csv", ".txt")) and not n.endswith("/")]
            for n in names:
                content = zf.read(n).decode("utf-8", errors="ignore")
                v = parse_text(content)
                if v is None:
                    print(f"  [警告] 跳过 {path}!{n}: 点数 != {N_POINTS}")
                else:
                    rows.append(v)
    except zipfile.BadZipFile:
        print(f"  [警告] 无法读取 zip: {path}")
    return rows


def load_folder(path):
    rows = []
    files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
                   + glob.glob(os.path.join(path, "**", "*.txt"), recursive=True))
    for f in files:
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            v = parse_text(fh.read())
        if v is None:
            print(f"  [警告] 跳过 {f}: 点数 != {N_POINTS}")
        else:
            rows.append(v)
    return rows


def collect():
    train_rows, test_rows = [], []
    entries = sorted(os.listdir(DATA_ROOT))
    bases = {}
    for e in entries:
        full = os.path.join(DATA_ROOT, e)
        if "12cm" not in e.lower():
            continue
        base = e.lower()
        if base.endswith(".zip"):
            base = base[:-4]
        if "normal" in base:
            kind = "train"
        elif "damage" in base:
            kind = "test"
        else:
            continue
        if os.path.isdir(full) and os.path.exists(os.path.join(DATA_ROOT, base + ".zip")):
            print(f"[跳过] {e} (同名 zip 将被读取)")
            continue
        if base in bases:
            continue
        bases[base] = True
        if os.path.isdir(full):
            rows = load_folder(full)
            src = f"文件夹 {e}"
        elif full.lower().endswith(".zip"):
            rows = load_zip(full)
            src = f"zip {e}"
        else:
            continue
        if kind == "train":
            train_rows.extend(rows)
        else:
            test_rows.extend(rows)
        print(f"[{kind}] {src}: {len(rows)} 个有效样本 (累计 正常={len(train_rows)} 损伤={len(test_rows)})")
    return np.asarray(train_rows, dtype=float), np.asarray(test_rows, dtype=float)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"数据根目录: {DATA_ROOT}")
    X_train, X_test = collect()
    print(f"\nX_train (正常) 形状: {X_train.shape}")
    print(f"X_test  (损伤) 形状: {X_test.shape}")
    if X_train.size == 0 or X_test.size == 0:
        raise SystemExit("数据为空，无法训练。")

    model = IsolationForest(n_estimators=200, contamination=0.05,
                            random_state=42, n_jobs=-1)
    model.fit(X_train)
    print("模型训练完成 (IsolationForest)")

    train_scores = model.score_samples(X_train)
    test_scores = model.score_samples(X_test)

    mean_train = float(np.mean(train_scores))
    mean_test = float(np.mean(test_scores))
    thresh = float(np.percentile(train_scores, 5))
    rate = float(np.mean(test_scores < thresh))

    print(f"正常数据平均分: {mean_train:.4f}")
    print(f"损伤数据平均分: {mean_test:.4f}")
    print(f"正常数据 5% 分位阈值: {thresh:.4f}")
    print(f"检出率 (损伤低于阈值比例): {rate * 100:.2f}%")

    bins = np.linspace(min(train_scores.min(), test_scores.min()),
                       max(train_scores.max(), test_scores.max()), 60)
    plt.figure(figsize=(9, 5))
    plt.hist(train_scores, bins=bins, alpha=0.65,
             label=f"Normal (n={len(train_scores)}, mean={mean_train:.3f})")
    plt.hist(test_scores, bins=bins, alpha=0.65,
             label=f"Damage (n={len(test_scores)}, mean={mean_test:.3f})")
    plt.axvline(thresh, color="red", linestyle="--", linewidth=1.5,
                label=f"5% threshold={thresh:.3f}")
    plt.xlabel("IsolationForest score (higher = more normal)")
    plt.ylabel("Count")
    plt.title("Score distribution: normal vs damaged fan (full data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150)
    print(f"直方图已覆盖保存: {FIG_PATH}")

    joblib.dump(model, MODEL_PATH)
    print(f"模型已覆盖保存: {MODEL_PATH}")


if __name__ == "__main__":
    main()
