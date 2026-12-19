import io
import json
import math
import os
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

try:
    import librosa
except Exception:
    librosa = None

st.set_page_config(
    page_title="MeowMind — Understand each other",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#24231f; --muted:#77756e; --paper:#f7f5ef; --card:#fffefa; --line:#e8e4da; --accent:#6f8067; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:var(--paper); color:var(--ink); }
h1,h2,h3 { font-family:'Manrope',sans-serif; letter-spacing:-.035em; color:var(--ink); }
h1 { font-size:2.5rem !important; }
.block-container { padding-top:2rem; max-width:1240px; }
[data-testid="stSidebar"] { background:#eeece4; border-right:1px solid var(--line); }
[data-testid="stMetric"] { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:16px; }
.mm-card { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:20px 22px; margin:8px 0 16px; }
.mm-eyebrow { color:var(--accent); text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; }
.mm-muted { color:var(--muted); }
.mm-pill { display:inline-block; background:#e8eee4; color:#4e6248; border-radius:999px; padding:5px 10px; font-size:.78rem; font-weight:700; }
.stButton>button, .stDownloadButton>button { border-radius:12px; font-weight:700; min-height:2.7rem; }
div[data-testid="stAudioInput"] { border-radius:14px; }
</style>
""", unsafe_allow_html=True)

DATA_DIR = Path("meowmind_data")
VOICE_DIR = DATA_DIR / "voice_cues"
LOG_FILE = DATA_DIR / "observations.csv"
CUES_FILE = DATA_DIR / "voice_cues.json"
VOICE_DIR.mkdir(parents=True, exist_ok=True)

def load_log():
    if LOG_FILE.exists():
        try:
            return pd.read_csv(LOG_FILE)
        except Exception:
            pass
    return pd.DataFrame(columns=[
        "timestamp", "cat", "recording_name", "context", "body_language",
        "owner_interpretation", "duration_sec", "rms", "pitch_hz", "centroid_hz"
    ])

def save_log(df):
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(LOG_FILE, index=False)

def audio_features(raw):
    if librosa is None:
        return None
    y, sr = librosa.load(io.BytesIO(raw), sr=22050, mono=True)
    if len(y) == 0:
        return None
    duration = float(len(y) / sr)
    rms = float(np.sqrt(np.mean(np.square(y))))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    pitch = None
    if len(y) > 2048:
        try:
            f0 = librosa.yin(y, fmin=70, fmax=1200, sr=sr)
            valid = f0[np.isfinite(f0)]
            if len(valid):
                pitch = float(np.median(valid))
        except Exception:
            pass
    return {"duration":duration, "rms":rms, "zcr":zcr, "centroid":centroid, "pitch":pitch}

def describe_features(f):
    if not f:
        return []
    notes = []
    if f["duration"] < 0.7:
        notes.append("A short vocal event")
    elif f["duration"] > 2.2:
        notes.append("A relatively long vocal event")
    else:
        notes.append("A medium-length vocal event")
    if f["rms"] < 0.025:
        notes.append("Recorded at a relatively soft level")
    elif f["rms"] > 0.12:
        notes.append("Recorded at a relatively strong level")
    else:
        notes.append("Recorded at a moderate level")
    if f["pitch"] is not None:
        if f["pitch"] > 600:
            notes.append("The estimated pitch is on the higher side")
        elif f["pitch"] < 220:
            notes.append("The estimated pitch is on the lower side")
        else:
            notes.append("The estimated pitch is in a middle range")
    return notes

if "voice_cues" not in st.session_state:
    if CUES_FILE.exists():
        try:
            st.session_state.voice_cues = json.loads(CUES_FILE.read_text(encoding="utf-8"))
        except Exception:
            st.session_state.voice_cues = []
    else:
        st.session_state.voice_cues = []
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None

with st.sidebar:
    st.markdown("## 🐾 MeowMind")
    st.caption("A calmer way to understand each other")
    page = st.radio(
        "Workspace",
        ["Home", "Understand a meow", "Talk to your cat", "Cat journal", "About & science"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Your cat profile**")
    cat_name = st.text_input("Cat's name", value=st.session_state.get("cat_name", "Noor"))
    st.session_state.cat_name = cat_name.strip() or "Your cat"
    st.caption("Your recordings and journal stay in this app's data folder. Download backups regularly.")

if page == "Home":
    st.markdown('<div class="mm-eyebrow">A two-way companion</div>', unsafe_allow_html=True)
    st.title(f"Understand each other, one sound at a time.")
    st.markdown(f"Welcome back. This is **{st.session_state.cat_name}’s** communication space.")
    a,b,c = st.columns(3)
    a.metric("Communication directions", "2")
    b.metric("Voice cues saved", len(st.session_state.voice_cues))
    c.metric("Journal entries", len(load_log()))
    st.markdown('<div class="mm-card"><span class="mm-pill">01 · CAT → HUMAN</span><h3>Listen beyond the meow</h3><p class="mm-muted">Record or upload a sound, add what was happening, and explore its acoustic features alongside your observations. Meows do not have universal word-for-word translations.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="mm-card"><span class="mm-pill">02 · HUMAN → CAT</span><h3>Build a shared vocabulary</h3><p class="mm-muted">Record your own voice cues, use the same cue consistently, and pair it with a reward or action. Your cat learns through repetition and association.</p></div>', unsafe_allow_html=True)
    st.info("MeowMind is an evidence-aware companion, not a veterinary diagnostic tool or a literal cat-language translator.")

elif page == "Understand a meow":
    st.markdown('<div class="mm-eyebrow">Cat → human</div>', unsafe_allow_html=True)
    st.title("What might your cat be telling you?")
    st.write("Start with a recording, then add the situation. Context matters as much as the sound.")
    uploaded = st.file_uploader("Upload a cat recording", type=["wav","mp3","m4a","ogg","flac"])
    recorded = st.audio_input("Or record a meow now")
    audio_file = recorded if recorded is not None else uploaded
    col1,col2 = st.columns(2)
    with col1:
        context = st.selectbox("What was happening?", [
            "Waiting for food", "Being brushed or petted", "Alone / looking for someone",
            "Playing", "Greeting someone", "Near another animal", "Unfamiliar place",
            "Resting", "Not sure"
        ])
        body = st.multiselect("What did you notice?", [
            "Tail upright", "Tail tucked or low", "Ears forward", "Ears flattened",
            "Slow blinking", "Rubbing against something", "Pacing", "Hiding",
            "Relaxed body", "Tense body", "Purring", "Hissing or growling"
        ])
    with col2:
        interpretation = st.text_area("What did it seem like to you?", placeholder="Example: Noor was standing by the food bowl.")
        recording_name = st.text_input("Recording label", value="Meow recording")
    if st.button("Analyse recording", type="primary", disabled=audio_file is None):
        raw = audio_file.getvalue()
        f = audio_features(raw)
        st.session_state.last_analysis = {
            "features": f, "raw": raw, "name": recording_name,
            "context": context, "body": body, "interpretation": interpretation
        }

    result = st.session_state.last_analysis
    if result:
        f = result["features"]
        st.markdown("### Sound profile")
        if f:
            notes = describe_features(f)
            x1,x2,x3 = st.columns(3)
            x1.metric("Duration", f"{f['duration']:.2f} sec")
            x2.metric("Loudness (RMS)", f"{f['rms']:.3f}")
            x3.metric("Estimated pitch", f"{f['pitch']:.0f} Hz" if f["pitch"] else "Unavailable")
            st.write("**What the audio measurements show:**")
            for n in notes:
                st.write("• " + n)
            st.caption(f"Spectral centroid: {f['centroid']:.0f} Hz · Zero-crossing rate: {f['zcr']:.3f}")
        else:
            st.warning("Audio analysis could not run. Install the listed audio dependencies and try a WAV or MP3 file.")
        st.markdown("### Context to consider")
        saved_context = result["context"]
        if saved_context == "Waiting for food":
            st.write("Food anticipation is a plausible explanation to investigate, especially if this happens near the usual feeding time or food area.")
        elif saved_context == "Being brushed or petted":
            st.write("The sound may be related to touch or handling. Check whether your cat approaches, stays relaxed, moves away, or shows tension.")
        elif saved_context in ["Alone / looking for someone", "Greeting someone"]:
            st.write("Social contact or attention-seeking may be relevant. Compare this with your cat's usual greeting pattern.")
        elif saved_context == "Near another animal":
            st.write("The presence of another animal may change the meaning of the vocalisation. Watch distance, posture, ears and tail.")
        elif saved_context == "Unfamiliar place":
            st.write("An unfamiliar environment can change vocal behaviour. Give your cat a safe hiding place and avoid forcing interaction.")
        else:
            st.write("There isn't enough context to suggest a likely explanation. Your observation is useful data; record what happens before and after the sound.")
        st.warning("This is not a translation or a diagnosis. The measurements describe the recording; the context notes are possibilities, not certainty.")
        if st.button("Save this observation"):
            row = {
                "timestamp":datetime.now().isoformat(timespec="seconds"),
                "cat":st.session_state.cat_name,
                "recording_name":result["name"],
                "context":result["context"],
                "body_language":", ".join(result["body"]),
                "owner_interpretation":result["interpretation"],
                "duration_sec":f["duration"] if f else None,
                "rms":f["rms"] if f else None,
                "pitch_hz":f["pitch"] if f and f["pitch"] else None,
                "centroid_hz":f["centroid"] if f else None,
            }
            df=load_log()
            df=pd.concat([df,pd.DataFrame([row])],ignore_index=True)
            save_log(df)
            st.success("Observation saved to your journal.")
    if audio_file is None:
        st.info("Add a recording to see its sound profile.")

elif page == "Talk to your cat":
    st.markdown('<div class="mm-eyebrow">Human → cat</div>', unsafe_allow_html=True)
    st.title("Use your voice. Build familiar cues.")
    st.write("Your cat can learn consistent sounds and routines. Keep cues short, use the same wording, and reward the response you want.")
    st.markdown('<div class="mm-card"><h3>How to teach a cue</h3><ol><li>Choose one short phrase, such as “come here”.</li><li>Say it in the same calm tone each time.</li><li>Immediately reward the behaviour you want with a treat, play or affection.</li><li>Practise briefly and stop before your cat loses interest.</li></ol></div>', unsafe_allow_html=True)
    cue_name = st.text_input("Cue name", placeholder="e.g. Come here")
    cue_meaning = st.text_input("What should this cue mean?", placeholder="e.g. Come towards me")
    cue_audio = st.audio_input("Record this cue in your own voice")
    if st.button("Save voice cue", type="primary", disabled=not (cue_name.strip() and cue_audio)):
        audio_bytes=cue_audio.getvalue()
        filename=f"{uuid.uuid4().hex}.wav"
        path=VOICE_DIR/filename
        path.write_bytes(audio_bytes)
        st.session_state.voice_cues.append({
            "name":cue_name.strip(),"meaning":cue_meaning.strip(),"path":str(path),
            "created":datetime.now().isoformat(timespec="seconds")
        })
        CUES_FILE.write_text(json.dumps(st.session_state.voice_cues, indent=2), encoding="utf-8")
        st.success("Voice cue saved in this app's data folder.")
    st.markdown("### Your voice cue library")
    if not st.session_state.voice_cues:
        st.caption("No voice cues saved yet.")
    for i,cue in enumerate(st.session_state.voice_cues):
        with st.container(border=True):
            st.markdown(f"**{cue['name']}**")
            if cue["meaning"]:
                st.caption(cue["meaning"])
            p=Path(cue["path"])
            if p.exists():
                st.audio(p.read_bytes(), format="audio/wav")
                st.download_button("Download voice cue", p.read_bytes(), file_name=f"meowmind_{cue['name'].replace(' ','_')}.wav", key=f"dl_{i}")
    st.caption("A saved voice recording is not automatically understood by cats. Learning happens through consistent association and reinforcement.")

elif page == "Cat journal":
    st.markdown('<div class="mm-eyebrow">Patterns over time</div>', unsafe_allow_html=True)
    st.title("Your cat's journal")
    df=load_log()
    if df.empty:
        st.info("No observations saved yet. Analyse a meow and save what you noticed.")
    else:
        st.metric("Saved observations", len(df))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download journal CSV", df.to_csv(index=False).encode("utf-8"), "meowmind_journal.csv", "text/csv")
        if st.button("Delete all journal entries"):
            if LOG_FILE.exists():
                LOG_FILE.unlink()
            st.rerun()

else:
    st.markdown('<div class="mm-eyebrow">What MeowMind can and cannot claim</div>', unsafe_allow_html=True)
    st.title("Built with curiosity. Grounded in evidence.")
    st.markdown("""
    ### What the first version does
    - Records or accepts cat audio.
    - Measures duration, relative signal energy, estimated pitch and spectral characteristics.
    - Lets you add context and body-language observations.
    - Keeps a journal so patterns can be compared over time.
    - Lets you record and replay voice cues in your own voice.

    ### What it does not do yet
    - It does not translate cat sounds into exact sentences.
    - It does not diagnose pain, illness, fear or stress.
    - It does not prove that a cat understands a human phrase.
    - It does not yet contain a validated, personalised cat-language model.

    ### Research starting point
    The CatMeows research dataset contains 440 meows from 21 cats recorded in three eliciting contexts: brushing, unfamiliar-environment isolation and waiting for food. Those labels describe the recording setup, not a universal meaning dictionary. Dataset use and attribution requirements must be respected.

    ### Privacy and storage
    This app stores journal entries and voice recordings in its app data folder. On hosted services, local files may be temporary and may be visible to the service operator. Do not upload sensitive recordings. Download backups before closing a hosted session.
    """)
    st.markdown("[CatMeows dataset on Zenodo](https://zenodo.org/records/4008297) · [Prepared dataset on Hugging Face](https://huggingface.co/datasets/oliveirabruno01/openfarm-catmeows)")
    st.caption("MeowMind is an experimental companion tool, not a substitute for veterinary care. Sudden changes in vocalisation or behaviour deserve a vet's attention.")
