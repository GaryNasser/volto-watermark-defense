"""真实平台编解码往返工具。

支持 AAC / Opus / MP3，以及可选的编码前重采样（模拟 8 kHz 平台链路）。
所有输出都对齐回原始长度与采样率，便于逐样本比较。

用法：
    python -m improvement.codec_roundtrip --wav a.wav --codec aac --bitrate 64
    python -m improvement.codec_roundtrip --wav a.wav --chain aac:64,8k,aac:64
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

CODECS = {
    "aac": ("aac", "m4a"),
    "opus": ("libopus", "opus"),
    "mp3": ("libmp3lame", "mp3"),
}


def _read(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def _align(y, n):
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    return y[:n].astype(np.float32)


def codec_roundtrip(x, sr, codec, bitrate_kbps, encode_sr=None, decode_sr=None):
    """编码 -> 解码 -> 对齐回 (len(x), sr)。

    encode_sr: 编码前重采样到的采样率（None = 保持 sr）。
               例如 8000 模拟平台先降到 8 kHz。
    decode_sr: 解码后重采样到的采样率（默认 sr）。
    """
    if codec not in CODECS:
        raise ValueError(f"未知 codec：{codec}，可选 {list(CODECS)}")
    enc_name, ext = CODECS[codec]
    encode_sr = int(encode_sr or sr)
    decode_sr = int(decode_sr or sr)
    with tempfile.TemporaryDirectory() as td:
        wav_in = Path(td) / "in.wav"
        enc = Path(td) / f"c.{ext}"
        wav_out = Path(td) / "out.wav"
        sf.write(str(wav_in), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
        enc_cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_in),
            "-ac", "1", "-ar", str(encode_sr),
            "-c:a", enc_name, "-b:a", f"{int(bitrate_kbps)}k", str(enc),
        ]
        subprocess.run(enc_cmd, check=True)
        dec_cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(enc),
            "-ac", "1", "-ar", str(decode_sr), str(wav_out),
        ]
        subprocess.run(dec_cmd, check=True)
        y, _ = sf.read(str(wav_out), dtype="float32", always_2d=False)
    return _align(y, len(x))


def parse_chain(spec):
    """'aac:64,8k,aac:64' -> [('aac',64,None), ('aac',64,8000), ('aac',64,None)]"""
    steps = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if part.endswith("k") and ":" not in part:
            # 纯重采样步：8k
            sr = int(float(part[:-1]) * 1000)
            steps.append(("resample", sr, None))
            continue
        codec, br = part.split(":")
        steps.append((codec, int(br), None))
    return steps


def _resample_roundtrip(x, sr, target_sr):
    """先降到 target_sr 再升回 sr，模拟平台的重采样链路。"""
    with tempfile.TemporaryDirectory() as td:
        w = Path(td) / "a.wav"
        low = Path(td) / "low.wav"
        out = Path(td) / "out.wav"
        sf.write(str(w), np.clip(x, -1, 1), sr, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w),
                        "-ar", str(target_sr), "-ac", "1", str(low)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(low),
                        "-ar", str(sr), "-ac", "1", str(out)], check=True)
        y, _ = sf.read(str(out), dtype="float32", always_2d=False)
    return _align(y, len(x))


def apply_chain(x, sr, steps):
    y = x
    for step in steps:
        if step[0] == "resample":
            y = _resample_roundtrip(y, sr, step[1])
        else:
            codec, br, _ = step
            y = codec_roundtrip(y, sr, codec, br)
    return y


def quantize(x, bits):
    levels = 2 ** (bits - 1) - 1
    q = np.round(np.clip(x, -1.0, 1.0) * levels) / levels
    return q.astype(np.float32)


def apply_condition(x, cond, sr=16000):
    """none / aac:64 / opus:32 / chain:aac:64,8k,aac:64 / downsample:8000 / quantize:8"""
    if cond in ("none", "clean", ""):
        return np.asarray(x, dtype=np.float32)
    if cond.startswith("chain:"):
        return apply_chain(x, sr, parse_chain(cond[len("chain:"):]))
    mode, _, val = cond.partition(":")
    value = int(float(val or 0))
    if mode in CODECS:
        return codec_roundtrip(x, sr, mode, value)
    if mode == "downsample":
        return _resample_roundtrip(np.asarray(x, dtype=np.float32), sr, value)
    if mode == "quantize":
        return quantize(np.asarray(x, dtype=np.float32), value)
    raise ValueError(f"未知条件：{cond}")


def snr_db(ref, deg):
    n = min(len(ref), len(deg))
    ref, deg = np.asarray(ref[:n], np.float64), np.asarray(deg[:n], np.float64)
    p_sig = float(np.sum(ref ** 2))
    p_noise = float(np.sum((ref - deg) ** 2))
    return float(10 * np.log10(max(p_sig, 1e-20) / max(p_noise, 1e-20)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--codec", default="aac", choices=list(CODECS))
    ap.add_argument("--bitrate", type=int, default=64)
    ap.add_argument("--encode-sr", type=int, default=None)
    ap.add_argument("--chain", default=None, help="例如 aac:64,8k,aac:64")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    x, sr = _read(args.wav)
    if args.chain:
        y = apply_chain(x, sr, parse_chain(args.chain))
    else:
        y = codec_roundtrip(x, sr, args.codec, args.bitrate,
                            encode_sr=args.encode_sr)
    print(f"{args.wav}: {len(x)} samples @ {sr} Hz, SNR={snr_db(x, y):.2f} dB")
    if args.out:
        sf.write(args.out, np.clip(y, -1, 1), sr, subtype="PCM_16")
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
