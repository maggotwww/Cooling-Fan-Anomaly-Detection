# -*- coding: utf-8 -*-
"""风扇异常检测 Web 演示（Flask）：全自动感知 + 人工兜底覆盖。"""
import os
import re
import subprocess
import sys
import tempfile

import joblib
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from scipy.signal import butter, sosfilt, sosfiltfilt

try:
    import imageio_ffmpeg
except Exception:
    imageio_ffmpeg = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from train_acoustic import acoustic_score_windows

N_POINTS = 512
AUDIO_SR = 16000
SIZES = ("8cm", "12cm", "14cm")
SPEEDS = ("h", "m", "l", "mixed")
MODEL_TYPES = ("vibration", "acoustic")
SPEED_LABELS = {"h": "高转速 h", "m": "中转速 m", "l": "低转速 l", "mixed": "全混合"}
SPEED_NAMES = {"h": "高转速 (h)", "m": "中转速 (m)", "l": "低转速 (l)", "mixed": "全混合"}
TEXT_EXT = (".csv", ".txt")
AUDIO_EXT = (".wav", ".mp3", ".m4a")

PAIR_RE = re.compile(r"(\d+),\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

_cache = {}
clf_size = joblib.load(os.path.join(MODELS_DIR, "clf_size.pkl"))
clf_speed = joblib.load(os.path.join(MODELS_DIR, "clf_speed.pkl"))


def get_model(path_name):
    path = os.path.join(MODELS_DIR, path_name)
    if not os.path.exists(path):
        return None, None
    if path not in _cache:
        _cache[path] = joblib.load(path)
    return _cache[path], path_name


def resolve_model(size, speed):
    if speed != "mixed":
        model, name = get_model(f"model_{size}_{speed}.pkl")
        if model is not None:
            return model, name, False
    for name in (f"model_{size}_mixed.pkl", f"model_{size}.pkl"):
        model, fname = get_model(name)
        if model is not None:
            return model, fname, (speed != "mixed")
    return None, None, False


def parse_text_content(content):
    values = [float(v) for _, v in PAIR_RE.findall(content)]
    return values if len(values) == N_POINTS else None


def load_audio(path):
    import librosa
    try:
        return librosa.load(path, sr=AUDIO_SR, mono=True)
    except Exception as exc:
        if imageio_ffmpeg is None:
            raise
        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path,
                 "-ar", str(AUDIO_SR), "-ac", "1", tmp_path],
                check=True,
            )
            return librosa.load(tmp_path, sr=AUDIO_SR, mono=True)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def audio_features_from_signal(y, sr):
    if y.size == 0:
        raise ValueError("音频为空")
    y = np.asarray(y, dtype=np.float32)
    sos = butter(4, [20.0 / (sr / 2.0), 512.0 / (sr / 2.0)], btype="band", output="sos")
    if y.size > 15:
        y = sosfiltfilt(sos, y)
    else:
        y = sosfilt(sos, y)
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = (freqs >= 1.0) & (freqs <= 512.0)
    bf, bm = freqs[mask], spec[mask]
    grid = np.arange(1, N_POINTS + 1, dtype=float)
    if bf.size >= 2:
        feats = np.interp(grid, bf, bm)
    else:
        feats = np.zeros(N_POINTS)
    baseline = float(np.percentile(feats, 10))
    feats = np.clip(feats - baseline, 0.0, None)
    mx = float(feats.max())
    if mx > 1e-12:
        feats = feats / mx
    return feats


def audio_features(path):
    y, sr = load_audio(path)
    return audio_features_from_signal(y, sr)


def extract_features(file_storage, ext, need_signal=False):
    if ext in TEXT_EXT:
        content = file_storage.read().decode("utf-8", errors="ignore")
        values = parse_text_content(content)
        if values is None:
            return None, f"解析得到的数值个数不是 {N_POINTS}，文件已跳过。", None
        return np.asarray(values, dtype=float), None, None
    suffix = ext
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_storage.read())
        tmp_path = tmp.name
    try:
        y, sr = load_audio(tmp_path)
        feats = audio_features_from_signal(y, sr)
        signal = (y, sr) if need_signal else None
    except Exception as exc:
        return None, f"音频解析失败：{exc}", None
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return feats, None, signal


def predict_meta(x):
    xs = x.reshape(1, -1)
    size = str(clf_size.predict(xs)[0])
    size_conf = float(clf_size.predict_proba(xs).max())
    speed = str(clf_speed.predict(xs)[0])
    speed_conf = float(clf_speed.predict_proba(xs).max())
    return size, size_conf, speed, speed_conf


def anomaly_percent(score, threshold):
    pct = 100.0 / (1.0 + np.exp((score - threshold) / 0.02))
    return float(np.clip(pct, 0.0, 100.0))


def render_ctx(**kw):
    ctx = dict(sizes=SIZES, speed_labels=SPEED_LABELS, sel_size="auto", sel_speed="auto", model_type="vibration")
    ctx.update(kw)
    return render_template("index.html", **ctx)


@app.route("/", methods=["GET"])
def index():
    return render_ctx()


@app.route("/results/<path:filename>")
def results_file(filename):
    return send_from_directory(RESULTS_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")
    model_type = request.form.get("model_type", "vibration")
    if model_type not in MODEL_TYPES:
        model_type = "vibration"
    if file is None or not file.filename:
        return render_ctx(error="请选择要上传的文件（.csv / .txt / .wav / .mp3 / .m4a）。", model_type=model_type)
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in TEXT_EXT + AUDIO_EXT:
        return render_ctx(error="仅支持 .csv、.txt、.wav、.mp3、.m4a 文件。", model_type=model_type)

    x, err, audio_signal = extract_features(file, ext, need_signal=(model_type == "acoustic"))
    if err:
        return render_ctx(error=err, model_type=model_type)
    is_audio = ext in AUDIO_EXT

    if model_type == "acoustic":
        if not is_audio or audio_signal is None:
            return render_ctx(error="声学常态模型仅支持音频文件（.wav / .mp3 / .m4a）。", model_type=model_type)
        acoustic_model, _ = get_model("model_acoustic_baseline.pkl")
        if acoustic_model is None:
            return render_ctx(error="未找到 model_acoustic_baseline.pkl，请先运行 train_acoustic.py。", model_type=model_type)
        score = acoustic_score_windows(acoustic_model, audio_signal[0], audio_signal[1])
        threshold = 0.0
        is_normal = score >= threshold
        return render_ctx(
            result="正常（Normal）" if is_normal else "异常/损伤（Anomaly）",
            label="normal" if is_normal else "anomaly",
            icon="✅" if is_normal else "❌",
            tone_class="text-emerald-400" if is_normal else "text-red-500",
            glow_class="glow-emerald" if is_normal else "glow-red",
            score=round(score, 4), threshold=round(threshold, 4),
            anomaly_pct=round(anomaly_percent(score, threshold), 1),
            filename=os.path.basename(file.filename),
            model_name="model_acoustic_baseline.pkl（真实声学常态）", fallback=False,
            is_audio=is_audio,
            auto_size="声学常态", auto_speed="目标设备空气声",
            size_conf=100, speed_conf=100,
            final_size="声学常态", speed_name="目标设备空气声",
            overridden=False, interventions=[],
            sel_size="auto", sel_speed="auto", model_type=model_type,
        )

    auto_size, size_conf, auto_speed, speed_conf = predict_meta(x)
    manual_size = request.form.get("size", "auto")
    manual_speed = request.form.get("speed", "auto")

    interventions = []
    size = auto_size
    if manual_size in SIZES and manual_size != auto_size:
        if size_conf > 0.90:
            interventions.append(
                f"您手动选择了 {manual_size}，但 AI 高度确信它是 {auto_size} "
                f"(置信度 {round(size_conf * 100)}%)。"
                f"系统已为您自动纠正并采用 {auto_size} 模型重新判定！")
        else:
            size = manual_size

    speed = auto_speed
    if manual_speed in SPEEDS and manual_speed != auto_speed:
        if speed_conf > 0.90:
            interventions.append(
                f"您手动选择了 {SPEED_LABELS[manual_speed]}，但 AI 高度确信它是 "
                f"{SPEED_LABELS[auto_speed]} (置信度 {round(speed_conf * 100)}%)。"
                f"系统已为您自动纠正并采用 {auto_speed} 工况重新判定！")
        else:
            speed = manual_speed

    overridden = (size != auto_size) or (speed != auto_speed)

    model, model_name, fallback = resolve_model(size, speed)
    if model is None:
        return render_ctx(error=f"未找到 {size} 的模型文件。")

    xs = x.reshape(1, -1)
    score = float(model.decision_function(xs)[0]) + float(model.offset_)
    threshold = float(model.offset_)
    is_normal = score >= threshold

    return render_ctx(
        result="正常（Normal）" if is_normal else "异常/损伤（Anomaly）",
        label="normal" if is_normal else "anomaly",
        icon="✅" if is_normal else "❌",
        tone_class="text-emerald-400" if is_normal else "text-red-500",
        glow_class="glow-emerald" if is_normal else "glow-red",
        score=round(score, 4), threshold=round(threshold, 4),
        anomaly_pct=round(anomaly_percent(score, threshold), 1),
        filename=os.path.basename(file.filename),
        model_name=model_name, fallback=fallback,
        is_audio=is_audio,
        auto_size=auto_size, auto_speed=auto_speed,
        size_conf=round(size_conf * 100), speed_conf=round(speed_conf * 100),
        final_size=size, final_speed=speed,
        speed_name=SPEED_NAMES[speed],
        overridden=overridden,
        interventions=interventions,
        sel_size=manual_size, sel_speed=manual_speed, model_type=model_type,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
