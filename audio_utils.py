import io
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def make_test_audio(sr=48000, duration=2.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    sig = (
        0.3 * np.sin(2 * np.pi * 440 * t)
        + 0.3 * np.sin(2 * np.pi * 2500 * t)
        + 0.3 * np.sin(2 * np.pi * 6500 * t)
    )
    return sig.astype(np.float32), sr


def read_audio_file(uploaded_file):
    data, sr = sf.read(io.BytesIO(uploaded_file.getvalue()), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, sr


def array_to_wav(data, sr):
    buf = io.BytesIO()
    sf.write(buf, np.clip(data, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.getvalue()


def resample_signal(sig, orig_sr, target_sr):
    if orig_sr == target_sr:
        return sig.copy()
    g = math.gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    return resample_poly(sig, up, down).astype(np.float32)


def calc_distortion(orig, orig_sr, resampled, target_sr):
    # Bring resampled signal back to original rate to measure sample-level error
    recon = resample_signal(resampled, target_sr, orig_sr)
    n = min(len(orig), len(recon))
    orig = orig[:n]
    recon = recon[:n]
    err = orig - recon

    sig_power = float(np.mean(orig ** 2))
    err_power = float(np.mean(err ** 2))
    rmse = math.sqrt(err_power)

    if sig_power < 1e-12:
        return orig, recon, err, 0.0, rmse, 0.0
    if err_power < 1e-12:
        return orig, recon, err, float("inf"), rmse, 0.0

    snr_db = 10 * math.log10(sig_power / err_power)
    dist_pct = (rmse / math.sqrt(sig_power)) * 100
    return orig, recon, err, snr_db, rmse, dist_pct
