import os, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import librosa, librosa.display
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append("src")
from extract_features import extract

SR = 16000
st.set_page_config(page_title="AI Voice Impersonation Detector", layout="wide")


@st.cache_resource
def load_all():
    bundle = joblib.load("results/svm_model.joblib")
    cols = bundle["columns"]
    train = pd.read_csv("data/features/train.csv", keep_default_na=False)
    X = train[cols].values.astype(float)
    fake = (train["label"] == "spoof").values
    stats = {"real": X[~fake].mean(0), "fake": X[fake].mean(0), "std": X.std(0) + 1e-9}
    return bundle["model"], cols, stats


model, cols, stats = load_all()

st.title("AI Voice Impersonation Detector")
st.write("Upload a recording. The system checks whether the voice looks real or fake "
         "(AI-generated or voice-converted).")

left, right = st.columns(2)
with left:
    up = st.file_uploader("Upload audio (WAV, FLAC, MP3)", type=["wav", "flac", "mp3", "ogg"])
    if up is not None:
        st.audio(up)
    go = st.button("Analyze", type="primary", disabled=up is None)
    st.subheader("About the model")
    st.caption("SVM trained on ASVspoof 2019 LA (clean studio audio). "
               "Dev EER 4.6%, eval EER 13.6% on unseen attacks. "
               "Not tested on phone-call audio.")

if go and up is not None:
    suffix = Path(up.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(up.getvalue())
        path = f.name
    try:
        vec = extract(path)
        y, _ = librosa.load(path, sr=SR)
    finally:
        os.remove(path)

    if vec is None or len(y) < SR * 0.5:
        right.error("Could not read this audio, or it is shorter than 0.5 seconds.")
        st.stop()

    p_fake = float(model.predict_proba(vec.reshape(1, -1))[0, 1])
    is_fake = p_fake >= 0.5
    conf = max(p_fake, 1 - p_fake) * 100

    with right:
        st.subheader("Result")
        if is_fake:
            st.error("FAKE - Possible Voice Cloning/Synthetic Speech Detected")
        else:
            st.success("REAL - No sign of synthetic speech found")
        st.metric("Confidence", f"{conf:.0f}%")
        st.caption(f"Fake score: {p_fake:.2f} (above 0.50 means fake)")

    st.subheader("Waveform and spectrogram")
    c1, c2 = st.columns(2)
    fig1, ax1 = plt.subplots(figsize=(6, 3))
    librosa.display.waveshow(y, sr=SR, ax=ax1)
    ax1.set_title("Waveform")
    c1.pyplot(fig1)
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64), ref=np.max)
    img = librosa.display.specshow(S, sr=SR, x_axis="time", y_axis="mel", ax=ax2)
    fig2.colorbar(img, ax=ax2, format="%+2.0f dB")
    ax2.set_title("Mel spectrogram")
    c2.pyplot(fig2)

    st.subheader("Reason report")
    x = vec.astype(float)
    d = (np.abs(x - stats["real"]) - np.abs(x - stats["fake"])) / stats["std"]
    order = np.argsort(d)

    def table(idx):
        return pd.DataFrame({"Feature": [cols[i] for i in idx],
                             "This audio": [round(float(x[i]), 3) for i in idx],
                             "Typical real": [round(float(stats["real"][i]), 3) for i in idx],
                             "Typical fake": [round(float(stats["fake"][i]), 3) for i in idx]})

    r1, r2 = st.columns(2)
    r1.write("**Features closest to the typical FAKE voice**")
    r1.dataframe(table(order[::-1][:5]), hide_index=True)
    r2.write("**Features closest to the typical REAL voice**")
    r2.dataframe(table(order[:5]), hide_index=True)
    st.caption("These indicators compare the audio with the average real and fake training "
               "voices. They are evidence that supports the decision, not proof.")