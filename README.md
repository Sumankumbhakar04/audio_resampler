# audio_resampler
Design and Implementation of a  Multi-Rate Audio Resampling System Web-Based Rational Sample Rate Converter and Distortion Analysis Tool

# Multi-Rate Audio Resampler (SP12)

Simple web app to resample audio across different sampling rates (e.g., 48 kHz to 16 kHz) and evaluate distortion.

## Features
- Built-in 48 kHz multi-tone test audio
- Browser microphone recording
- Audio file upload (WAV, MP3, OGG, FLAC)
- Resampling across 48 kHz, 44.1 kHz, 32 kHz, 22.05 kHz, 16 kHz, and 8 kHz
- Distortion metrics (SNR, RMSE, Distortion %) with waveform and spectrum plots

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
