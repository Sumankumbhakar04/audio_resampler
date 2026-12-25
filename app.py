import math
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from audio_utils import (
    make_test_audio,
    read_audio_file,
    array_to_wav,
    resample_signal,
    calc_distortion,
)

st.set_page_config(page_title="Audio Resampler", layout="centered")
st.title("Multi-Rate Audio Resampler")
st.write("Convert audio across sampling rates and check signal distortion.")

# 1. Input source
mode = st.radio("Audio Input", ["Test Audio", "Record", "Upload"], horizontal=True)

audio, orig_sr = None, None

if mode == "Test Audio":
    audio, orig_sr = make_test_audio()
    st.caption("Test tone: 440 Hz + 2500 Hz + 6500 Hz (48 kHz, 2 seconds)")

elif mode == "Record":
    rec = st.audio_input("Record from microphone", sample_rate=48000)
    if rec is not None:
        audio, orig_sr = read_audio_file(rec)

elif mode == "Upload":
    up = st.file_uploader("Upload audio file", type=["wav", "mp3", "ogg", "flac"])
    if up is not None:
        audio, orig_sr = read_audio_file(up)

if audio is None:
    st.stop()

st.subheader("Original Audio")
st.write(f"Rate: **{orig_sr} Hz** | Length: **{len(audio) / orig_sr:.2f} s**")
st.audio(array_to_wav(audio, orig_sr), format="audio/wav")

# 2. Sample rate selection & conversion
st.subheader("Resample Audio")
sample_rates = [48000, 44100, 32000, 22050, 16000, 8000]
target_sr = st.selectbox("Select target sampling rate (Hz)", sample_rates, index=4)

resampled = resample_signal(audio, orig_sr, target_sr)
out_wav = array_to_wav(resampled, target_sr)

st.write(f"New Rate: **{target_sr} Hz** | Samples: **{len(resampled)}**")
st.audio(out_wav, format="audio/wav")
st.download_button(
    "Download Resampled WAV",
    data=out_wav,
    file_name=f"audio_{target_sr}Hz.wav",
    mime="audio/wav",
)

# 3. Distortion evaluation & graphs
st.subheader("Distortion Analysis")
orig_c, recon_c, err, snr_db, rmse, dist_pct = calc_distortion(
    audio, orig_sr, resampled, target_sr
)

c1, c2, c3 = st.columns(3)
c1.metric("SNR", "∞ dB" if math.isinf(snr_db) else f"{snr_db:.2f} dB")
c2.metric("RMSE", f"{rmse:.5f}")
c3.metric("Distortion", f"{dist_pct:.2f} %")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
plt.subplots_adjust(hspace=0.45)

# Zoomed 20 ms waveform near loudest part
win = min(int(0.02 * orig_sr), len(orig_c))
peak = int(np.argmax(np.abs(orig_c)))
start = max(0, min(peak - win // 2, len(orig_c) - win))
end = start + win
t_ms = np.arange(end - start) / orig_sr * 1000

ax1.plot(t_ms, orig_c[start:end], label="Original")
ax1.plot(t_ms, recon_c[start:end], "--", label="Resampled")
ax1.plot(t_ms, err[start:end], label="Error", color="red", alpha=0.6)
ax1.set_title("Waveform Comparison (20 ms)")
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("Amplitude")
ax1.legend(fontsize="small")
ax1.grid(alpha=0.3)

# Frequency spectrum
n_fft = min(4096, len(orig_c))
f_start = max(0, min(peak - n_fft // 2, len(orig_c) - n_fft))
w = np.hanning(n_fft)

freqs = np.fft.rfftfreq(n_fft, d=1.0 / orig_sr) / 1000
mag_orig = 20 * np.log10(np.abs(np.fft.rfft(orig_c[f_start:f_start + n_fft] * w)) + 1e-12)
mag_recon = 20 * np.log10(np.abs(np.fft.rfft(recon_c[f_start:f_start + n_fft] * w)) + 1e-12)

ax2.plot(freqs, mag_orig, label="Original")
ax2.plot(freqs, mag_recon, "--", label="Resampled")
if target_sr < orig_sr:
    ax2.axvline(target_sr / 2000, color="red", linestyle=":", label=f"Nyquist ({target_sr/2000:.1f} kHz)")
ax2.set_title("Frequency Spectrum")
ax2.set_xlabel("Frequency (kHz)")
ax2.set_ylabel("Magnitude (dB)")
ax2.legend(fontsize="small")
ax2.grid(alpha=0.3)

st.pyplot(fig)
plt.close(fig)
