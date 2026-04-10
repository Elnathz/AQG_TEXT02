"""
=============================================================================
AQG Streamlit App — Improving Question Generation from Unstructured
Indonesian Lecture Text Using NLP-Based Preprocessing
Kelompok: Farros Rifantiarno R. | Naia Syafina H. | Onalla Aldeanuva
=============================================================================
MODEL CONFIG (Fine-tuned local):
  Base model   : cahya/t5-base-indonesian-summarization-cased
  Architecture : T5ForConditionalGeneration
  d_model      : 768  |  num_heads: 12  |  num_layers: 12  (T5-base size)
  vocab_size   : 32128
  inputs_length: 1024  →  MAX_INPUT_LEN = 1024
  pad_token_id : 0  |  eos_token_id: 1  |  decoder_start: 0
  Tokenizer    : T5Tokenizer  (tokenizer.json + tokenizer_config.json)
  Weights file : model.safetensors
  Input prefix : "generate question: answer: {answer} context: {context}"
  Training set : IDK-MRC fine-tuning | TyDiQA-ID evaluation
  Results      : BLEU-1=61.71 | BLEU=31.19 | ROUGE-L=53.80
=============================================================================
STRUKTUR FOLDER (wajib):
  app.py
  requirements.txt
  model/
    config.json
    generation_config.json
    tokenizer.json
    tokenizer_config.json
    model.safetensors      ← letakkan file ini di sini
=============================================================================
"""

import os
import re
import io
import json
import unicodedata
import warnings
from typing import List, Dict, Optional

import streamlit as st
import torch

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# KONSTANTA MODEL
# ─────────────────────────────────────────
MODEL_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MAX_INPUT_LEN  = 1024   # dari inputs_length & n_positions di config.json
MAX_TARGET_LEN = 64
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# Generation params — sesuai generation_config.json model fine-tuned
GEN_CONFIG = dict(
    decoder_start_token_id = 0,
    eos_token_id           = 1,
    pad_token_id           = 0,
    use_cache              = True,   # override config.json (use_cache:false hanya saat train)
    max_new_tokens         = MAX_TARGET_LEN,
    num_beams              = 4,
    repetition_penalty     = 2.5,
    length_penalty         = 1.0,
    early_stopping         = True,
    no_repeat_ngram_size   = 3,
)

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="AQG – Indonesian Lecture Q-Generator",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(160deg, #0f172a 0%, #1e293b 100%);
    }
    section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    .hero-banner {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a4f 100%);
        border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem; color: white;
    }
    .hero-banner h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .hero-banner p  { margin: 0.5rem 0 0; opacity: 0.85; font-size: 0.95rem; }

    .step-card {
        background: #f8fafc; border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb; border-radius: 10px;
        padding: 1rem 1.25rem; margin-bottom: 0.75rem;
    }
    .step-card h4 { margin: 0 0 0.3rem; color: #1e40af; font-size: 0.92rem; }
    .step-card p  { margin: 0; color: #475569; font-size: 0.88rem; }

    .q-card {
        background: white; border: 1px solid #dbeafe; border-radius: 12px;
        padding: 1.2rem 1.5rem; margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .q-card:hover { box-shadow: 0 4px 12px rgba(37,99,235,0.12); }
    .q-num  { font-size: 0.75rem; font-weight: 600; color: #6366f1; text-transform: uppercase; letter-spacing: 0.05em; }
    .q-text { font-size: 1rem; font-weight: 500; color: #1e293b; margin: 0.3rem 0 0.6rem; }
    .q-ctx  { font-size: 0.82rem; color: #64748b; border-left: 3px solid #e2e8f0; padding-left: 0.75rem; }
    .ans-badge {
        display: inline-block; background: #dcfce7; color: #166534;
        border-radius: 6px; padding: 0.2rem 0.6rem;
        font-size: 0.8rem; font-weight: 600; margin-top: 0.5rem;
    }

    .compare-raw  { background: #fff1f2; border-left: 4px solid #f43f5e; border-radius: 8px; padding: 0.8rem; margin-bottom: 0.5rem; }
    .compare-proc { background: #f0fdf4; border-left: 4px solid #22c55e; border-radius: 8px; padding: 0.8rem; }
    .compare-raw p, .compare-proc p { margin: 0; font-size: 0.9rem; }
    .label-raw  { font-size: 0.72rem; font-weight: 700; color: #f43f5e; text-transform: uppercase; }
    .label-proc { font-size: 0.72rem; font-weight: 700; color: #22c55e; text-transform: uppercase; }

    .metric-box { background: #1e3a5f; color: white; border-radius: 12px; padding: 1rem; text-align: center; }
    .metric-box .val { font-size: 2rem; font-weight: 700; }
    .metric-box .lbl { font-size: 0.8rem; opacity: 0.8; margin-top: 0.2rem; }

    .quiz-question { background: white; border: 2px solid #bfdbfe; border-radius: 14px; padding: 1.5rem; margin-bottom: 1.2rem; }
    .quiz-correct   { border-color: #22c55e !important; background: #f0fdf4 !important; }
    .quiz-incorrect { border-color: #f43f5e !important; background: #fff1f2 !important; }

    .scroll-box {
        max-height: 280px; overflow-y: auto; background: #f1f5f9;
        border-radius: 8px; padding: 1rem; font-size: 0.88rem;
        color: #334155; line-height: 1.6; border: 1px solid #e2e8f0;
    }

    .info-chip {
        display: inline-block; background: #eff6ff; color: #1d4ed8;
        border: 1px solid #bfdbfe; border-radius: 6px;
        padding: 0.2rem 0.6rem; font-size: 0.78rem; font-weight: 600; margin: 0.1rem;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────
# ██  PREPROCESSING PIPELINE
# ─────────────────────────────────────────────────────
from preprocess import full_preprocess_pipeline, pick_answer


# ─────────────────────────────────────────────────────
# ██  EXTRACT TEXT
# ─────────────────────────────────────────────────────
def extract_text_from_pdf(b: bytes) -> str:
    try:
        import pdfplumber
        parts = []
        with pdfplumber.open(io.BytesIO(b)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t: parts.append(t)
        return "\n\n".join(parts)
    except Exception as e: return f"[Error PDF: {e}]"


def extract_text_from_docx(b: bytes) -> str:
    try:
        from docx import Document
        doc = Document(io.BytesIO(b))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e: return f"[Error DOCX: {e}]"


def extract_text_from_pptx(b: bytes) -> str:
    try:
        from pptx import Presentation
        prs = Presentation(io.BytesIO(b))
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame: parts.append(shape.text_frame.text)
        return "\n".join(parts)
    except Exception as e: return f"[Error PPTX: {e}]"


# ─────────────────────────────────────────────────────
# ██  MODEL LOADING — LOCAL FINE-TUNED
# ─────────────────────────────────────────────────────
REQUIRED_FILES = ["config.json", "generation_config.json",
                  "tokenizer.json", "tokenizer_config.json", "model.safetensors"]


def check_model_files():
    missing = [f for f in REQUIRED_FILES if not os.path.exists(os.path.join(MODEL_DIR, f))]
    return len(missing) == 0, missing


@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load fine-tuned T5 dari folder model/ secara lokal.
    - T5Tokenizer (tokenizer.json + tokenizer_config.json)
    - T5ForConditionalGeneration via model.safetensors
    - MAX_INPUT_LEN = 1024 (dari inputs_length di config.json)
    - use_cache di-override True untuk inference
    """
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    ok, missing = check_model_files()
    if not ok:
        return None, None, (
            f"File model tidak ditemukan di `model/`: **{', '.join(missing)}**\n\n"
            "Salin semua file model ke folder `model/` di samping `app.py`."
        )
    try:
        tokenizer = T5Tokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        model     = T5ForConditionalGeneration.from_pretrained(
            MODEL_DIR,
            local_files_only = True,
            use_safetensors  = True,
            torch_dtype      = torch.float32,
        )
        model.config.use_cache = True   # override: False hanya untuk training
        model.to(DEVICE)
        model.eval()
        return tokenizer, model, None
    except Exception as e:
        return None, None, str(e)


def generate_question(context: str, answer: str, tokenizer, model) -> str:
    """
    Format input WAJIB konsisten dengan training (notebook STEP 10):
        'generate question: answer: {answer} context: {context}'
    MAX_INPUT_LEN = 1024 sesuai config.json fine-tuned model.
    padding=False — tidak pad ke max_length saat inference, hemat compute.
    """
    # FORMAT HARUS SAMA PERSIS DENGAN input_prefix di MODEL_CONFIGS notebook:
    # 'generate question: answer: {answer} context: {context}'
    input_text = f"generate question: answer: {answer.strip()} context: {context.strip()}"
    try:
        inputs = tokenizer(
            input_text,
            max_length     = MAX_INPUT_LEN,
            truncation     = True,
            padding        = False,
            return_tensors = "pt",
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(input_ids=inputs["input_ids"],
                                     attention_mask=inputs["attention_mask"],
                                     **GEN_CONFIG)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return result if result else "[pertanyaan tidak dapat di-generate]"
    except Exception as e:
        return f"[Error: {e}]"


# (pick_answer moved to preprocess.py)


def generate_questions_from_chunks(chunks, tokenizer, model, max_chunks=20, progress_cb=None):
    results, seen = [], set()
    for idx, ch in enumerate(chunks[:max_chunks]):
        text   = ch.get("text", "").strip()
        answer = pick_answer(text)
        q      = generate_question(text, answer, tokenizer, model)
        q_norm = q.lower().strip()
        if q_norm not in seen and len(q_norm) >= 8 and not q_norm.startswith("[error"):
            seen.add(q_norm)
            results.append({"chunk_id": ch.get("chunk_id", idx), "question": q, "context": text, "pseudo_answer": answer})
        if progress_cb: progress_cb((idx + 1) / len(chunks[:max_chunks]))
    return results


# ─────────────────────────────────────────────────────
# ██  SIDEBAR
# ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 AQG System")
    st.markdown("**Indonesian Lecture Q-Generator**")
    st.divider()

    page = st.radio("Nav", ["🏠 Beranda", "📄 Generate Pertanyaan", "🎯 Kuis Interaktif",
                             "🔬 Analisis Preprocessing", "ℹ️ Tentang Project"],
                    label_visibility="collapsed")

    st.divider()
    ok, miss = check_model_files()
    color = "#22c55e" if ok else "#f43f5e"
    label = "✅ Model siap" if ok else "❌ File belum lengkap"
    st.markdown(f"""
    <div style="background:#0f172a;border-radius:10px;padding:0.8rem;border:1px solid #1e293b">
        <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:0.4rem">FINE-TUNED MODEL</div>
        <div style="font-size:0.8rem;color:#38bdf8;font-family:monospace">T5ForConditionalGeneration</div>
        <div style="font-size:0.73rem;color:#64748b;margin-top:0.25rem">base: cahya/t5-base-indo</div>
        <div style="font-size:0.73rem;color:#64748b">d_model: 768 · layers: 12+12</div>
        <div style="font-size:0.73rem;color:#64748b">vocab: 32,128 · max_len: 1024</div>
        <div style="font-size:0.73rem;color:#64748b">weights: model.safetensors</div>
        <div style="font-size:0.78rem;color:{color};margin-top:0.5rem;font-weight:600">{label}</div>
    </div>
    """, unsafe_allow_html=True)
    if not ok:
        st.warning(f"Kurang: `{'`, `'.join(miss)}`")

    st.markdown(f"**Device:** `{DEVICE.upper()}`")
    st.divider()
    st.markdown("<small style='color:#94a3b8'>© 2024 · Kelompok TEXT-02<br>Universitas Dian Nuswantoro</small>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────
# ██  BERANDA
# ─────────────────────────────────────────────────────
if page == "🏠 Beranda":
    st.markdown("""
    <div class="hero-banner">
        <h1>🎓 AQG — Automatic Question Generation</h1>
        <p>Generasi pertanyaan otomatis dari materi kuliah Indonesia yang tidak terstruktur.<br>
        Fine-tuned T5 (cahya/t5-base-indo) · pipeline preprocessing 6 tahap · ROUGE-L 53.80%</p>
    </div>""", unsafe_allow_html=True)

    for col, val, lbl, color in zip(
        st.columns(4),
        ["T5-base", "1024",    "IDK-MRC",  "6 Tahap"],
        ["Fine-tuned Model", "Max Input Tokens", "Dataset Training", "Pipeline Preprocessing"],
        ["#2563eb", "#7c3aed", "#16a34a",   "#dc2626"],
    ):
        col.markdown(f"""
        <div style="background:{color};border-radius:12px;padding:1rem;text-align:center;color:white">
            <div style="font-size:1.5rem;font-weight:700">{val}</div>
            <div style="font-size:0.78rem;opacity:0.85;margin-top:0.2rem">{lbl}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### 🤖 Spesifikasi Fine-tuned Model")
    c1, c2 = st.columns(2)
    for col, specs in [
        (c1, {"Architecture":"T5ForConditionalGeneration", "Tokenizer":"T5Tokenizer",
              "d_model":"768", "d_ff":"3072", "num_heads":"12", "num_layers":"12+12"}),
        (c2, {"Max input length":"1024 tokens", "pad_token_id":"0", "eos_token_id":"1",
              "decoder_start_token_id":"0", "Weights format":"SafeTensors", "Device":DEVICE.upper()}),
    ]:
        for k, v in specs.items():
            col.markdown(f'<span class="info-chip">{k}: <b>{v}</b></span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔄 Alur Kerja")
    for col, (icon, title, desc) in zip(st.columns(6), [
        ("📤","Upload","PDF / DOCX / PPT / Teks"),
        ("🔍","Ekstraksi","Ekstrak teks dari dokumen"),
        ("🧹","Cleaning","Normalisasi & hapus noise"),
        ("🔧","Rekonstruksi","Bullet → kalimat naratif"),
        ("✏️","Tanda Baca","Punctuation restoration"),
        ("❓","Generate","Fine-tuned IndoT5 → pertanyaan"),
    ]):
        col.markdown(f"""
        <div style="text-align:center;background:#f8fafc;border-radius:10px;padding:1rem;border:1px solid #e2e8f0">
            <div style="font-size:1.8rem">{icon}</div>
            <div style="font-weight:600;color:#1e293b;font-size:0.88rem;margin-top:0.3rem">{title}</div>
            <div style="color:#64748b;font-size:0.76rem;margin-top:0.2rem">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 📂 Setup Model")
    ok2, miss2 = check_model_files()
    st.info("""
**Letakkan semua file model di folder `model/` (sejajar dengan `app.py`):**
```
app.py
requirements.txt
model/
├── config.json
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
└── model.safetensors    ← file weights utama
```
    """)
    if ok2: st.success("✅ Semua file model terdeteksi. Siap digunakan!")
    else:   st.error(f"❌ File belum ada di `model/`: `{'`, `'.join(miss2)}`")


# ─────────────────────────────────────────────────────
# ██  GENERATE PERTANYAAN
# ─────────────────────────────────────────────────────
elif page == "📄 Generate Pertanyaan":
    st.markdown("## 📄 Generate Pertanyaan dari Materi Kuliah")

    ok, miss = check_model_files()
    if not ok:
        st.error(f"❌ File model belum lengkap: `{'`, `'.join(miss)}`\nLetakkan di folder `model/`.")
        st.stop()

    raw_text = ""
    tab_file, tab_text = st.tabs(["📁 Upload File", "✍️ Input Teks Langsung"])

    with tab_file:
        uploaded = st.file_uploader("Upload materi (PDF, DOCX, PPTX)", type=["pdf","docx","pptx"])
        if uploaded:
            ftype = uploaded.name.split(".")[-1].lower()
            fbytes = uploaded.read()
            with st.spinner("Mengekstrak teks..."):
                raw_text = {"pdf": extract_text_from_pdf, "docx": extract_text_from_docx, "pptx": extract_text_from_pptx}[ftype](fbytes)
            if raw_text and not raw_text.startswith("[Error"):
                st.success(f"✅ {len(raw_text):,} karakter dari `{uploaded.name}`")
                with st.expander("Preview"):
                    st.markdown(f'<div class="scroll-box">{raw_text[:3000].replace(chr(10),"<br>")}{"..." if len(raw_text)>3000 else ""}</div>', unsafe_allow_html=True)
            else:
                st.error(raw_text); raw_text = ""

    with tab_text:
        inp = st.text_area("Masukkan teks materi kuliah", placeholder="Tempel teks dari slide / modul...", height=200)
        if inp.strip(): raw_text = inp

    st.markdown("---")
    c1, c2 = st.columns(2)
    max_q    = c1.slider("Jumlah pertanyaan maksimum", 1, 30, 10)
    show_cmp = c2.checkbox("Tampilkan perbandingan raw vs preprocessed", value=True)

    if raw_text.strip():
        if st.button("🚀 Generate Pertanyaan", type="primary", use_container_width=True):
            ph = st.empty()
            ph.info("⏳ Memuat fine-tuned model dari `model/`...")
            tokenizer, model, err = load_model()
            if err:
                st.error(f"❌ {err}"); st.stop()
            ph.success("✅ Fine-tuned model berhasil dimuat!")

            with st.spinner("🔄 Menjalankan preprocessing pipeline..."):
                res = full_preprocess_pipeline(raw_text)

            st.markdown(f"**{len(res['chunks'])} chunks** siap di-generate")
            pb = st.progress(0.0, text="Generating...")

            questions = generate_questions_from_chunks(
                res["chunks"], tokenizer, model, max_chunks=max_q,
                progress_cb=lambda v: pb.progress(v, text=f"Generating... {int(v*100)}%")
            )
            pb.empty()
            st.session_state.update({"questions": questions, "pipeline_result": res, "raw_text": raw_text})

            if not questions:
                st.warning("Tidak ada pertanyaan yang berhasil. Coba teks yang lebih panjang.")
            else:
                st.success(f"✅ {len(questions)} pertanyaan berhasil di-generate!")
                for i, q in enumerate(questions, 1):
                    st.markdown(f"""
                    <div class="q-card">
                        <div class="q-num">Pertanyaan {i}</div>
                        <div class="q-text">{q['question']}</div>
                        <div class="q-ctx"><b>Konteks:</b> {q['context'][:250]}{"..." if len(q['context'])>250 else ""}</div>
                        <span class="ans-badge">💡 {q['pseudo_answer'][:100]}{"..." if len(q['pseudo_answer'])>100 else ""}</span>
                    </div>""", unsafe_allow_html=True)

                if show_cmp and len(questions) >= 2:
                    st.markdown("### 📊 Perbandingan: Tanpa vs Dengan Preprocessing")
                    for i, q in enumerate(questions[:3], 1):
                        raw_q = generate_question(q["context"], q["pseudo_answer"], tokenizer, model)
                        st.markdown(f"**Sampel {i}**")
                        st.markdown(f"""
                        <div class="compare-raw">
                            <div class="label-raw">❌ Tanpa Preprocessing</div>
                            <p>{raw_q}</p>
                        </div>
                        <div class="compare-proc">
                            <div class="label-proc">✅ Dengan Preprocessing Pipeline</div>
                            <p>{q['question']}</p>
                        </div>""", unsafe_allow_html=True)

                st.markdown("---")
                st.download_button("📥 Download (JSON)",
                    data=json.dumps([{"no":i+1,"question":q["question"],"answer":q["pseudo_answer"],"context":q["context"]} for i,q in enumerate(questions)], ensure_ascii=False, indent=2),
                    file_name="questions_aqg.json", mime="application/json")
    else:
        st.info("👆 Upload file atau masukkan teks terlebih dahulu.")


# ─────────────────────────────────────────────────────
# ██  KUIS INTERAKTIF
# ─────────────────────────────────────────────────────
elif page == "🎯 Kuis Interaktif":
    st.markdown("## 🎯 Kuis Interaktif")
    if not st.session_state.get("questions"):
        st.warning("⚠️ Belum ada pertanyaan. Generate dulu di **Generate Pertanyaan**."); st.stop()

    questions = st.session_state["questions"]
    for k, v in [("quiz_submitted", False), ("quiz_answers", {}), ("quiz_score", 0)]:
        if k not in st.session_state: st.session_state[k] = v

    st.markdown(f"**Total:** {len(questions)} pertanyaan  |  **Status:** {'✅ Selesai' if st.session_state['quiz_submitted'] else '🟡 Berlangsung'}")
    st.divider()

    if not st.session_state["quiz_submitted"]:
        with st.form("quiz_form"):
            for i, q in enumerate(questions):
                st.markdown(f"""
                <div class="quiz-question">
                    <div style="font-size:0.78rem;font-weight:600;color:#6366f1;margin-bottom:0.4rem">PERTANYAAN {i+1}</div>
                    <div style="font-size:1rem;font-weight:500;color:#1e293b">{q['question']}</div>
                    <div style="font-size:0.8rem;color:#64748b;margin-top:0.5rem;border-left:3px solid #e2e8f0;padding-left:0.7rem">{q['context'][:150]}...</div>
                </div>""", unsafe_allow_html=True)
                st.text_input("Jawaban:", key=f"ans_{i}", label_visibility="collapsed", placeholder="Ketik jawaban kamu...")
            if st.form_submit_button("✅ Kumpulkan Jawaban", type="primary", use_container_width=True):
                score = 0
                for i, q in enumerate(questions):
                    usr = st.session_state.get(f"ans_{i}", "").strip().lower()
                    ref = q["pseudo_answer"].strip().lower()
                    rw, uw = set(re.findall(r"\w+", ref)), set(re.findall(r"\w+", usr))
                    if rw and uw and len(uw & rw) / len(rw) >= 0.4: score += 1
                    st.session_state["quiz_answers"][i] = usr
                st.session_state.update({"quiz_score": score, "quiz_submitted": True})
                st.rerun()
    else:
        score = st.session_state["quiz_score"]
        total = len(questions)
        pct   = round(score / total * 100)
        grade = "A" if pct >= 85 else "B" if pct >= 70 else "C" if pct >= 55 else "D"
        for col, val, lbl in zip(st.columns(3), [f"{score}/{total}", f"{pct}%", grade], ["Benar","Skor","Grade"]):
            col.markdown(f'<div class="metric-box"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        for i, q in enumerate(questions):
            usr = st.session_state["quiz_answers"].get(i, "")
            ref = q["pseudo_answer"]
            rw, uw = set(re.findall(r"\w+", ref.lower())), set(re.findall(r"\w+", usr.lower()))
            correct = rw and uw and len(uw & rw) / len(rw) >= 0.4
            cls  = "quiz-correct" if correct else "quiz-incorrect"
            icon = "✅" if correct else "❌"
            st.markdown(f"""
            <div class="quiz-question {cls}">
                <div style="font-size:0.78rem;font-weight:600;color:#6366f1">{icon} PERTANYAAN {i+1}</div>
                <div style="font-size:1rem;font-weight:500;margin:0.3rem 0">{q['question']}</div>
                <div style="font-size:0.85rem;color:#475569"><b>Jawabanmu:</b> {usr or "(tidak dijawab)"}</div>
                <div style="font-size:0.85rem;color:#166534;margin-top:0.3rem"><b>Referensi:</b> {ref[:150]}</div>
            </div>""", unsafe_allow_html=True)
        if st.button("🔄 Ulangi Kuis", use_container_width=True):
            st.session_state.update({"quiz_submitted": False, "quiz_answers": {}, "quiz_score": 0})
            st.rerun()


# ─────────────────────────────────────────────────────
# ██  ANALISIS PREPROCESSING
# ─────────────────────────────────────────────────────
elif page == "🔬 Analisis Preprocessing":
    st.markdown("## 🔬 Analisis Pipeline Preprocessing")
    sample = """Sistem informasi adalah suatu sistem yang menyediakan informasi untuk manajemen.

Komponen sistem informasi:
- Perangkat keras (hardware)
- Perangkat lunak (software)
- Data dan informasi

1. Perangkat keras merupakan komponen fisik komputer
2. Perangkat lunak adalah program yang dijalankan komputer
3. Data merupakan bahan mentah yang diolah menjadi informasi"""

    inp = st.text_area("Masukkan teks untuk dianalisis", value=sample, height=180)
    if st.button("🔬 Analisis", type="primary"):
        res = full_preprocess_pipeline(inp)
        for tab, key, label, prev_key in zip(
            st.tabs(["1️⃣ Raw","2️⃣ Cleaned","3️⃣ Rekonstruksi","4️⃣ Punct.Restore","5️⃣ Chunks"]),
            ["raw","cleaned","reconstructed","restored","chunks"],
            ["Teks mentah asli","Setelah Text Cleaning","Setelah Rekonstruksi","Setelah Punctuation Restore","Hasil Chunking"],
            [None,"raw","cleaned","reconstructed",None],
        ):
            with tab:
                st.markdown(f"**{label}**")
                if key == "chunks":
                    st.markdown(f"{len(res['chunks'])} chunks (max ~450 tok, overlap 50)")
                    for ch in res["chunks"]:
                        with st.expander(f"Chunk {ch['chunk_id']+1} · {ch['n_sents']} kalimat · ~{ch['n_tokens']} token"):
                            st.write(ch["text"])
                else:
                    st.markdown(f'<div class="scroll-box">{res[key].replace(chr(10),"<br>")}</div>', unsafe_allow_html=True)
                    if prev_key:
                        c1, c2 = st.columns(2)
                        c1.metric("Karakter sebelum", len(res[prev_key]))
                        c2.metric("Karakter sesudah", len(res[key]), delta=len(res[key])-len(res[prev_key]))


# ─────────────────────────────────────────────────────
# ██  TENTANG PROJECT
# ─────────────────────────────────────────────────────
elif page == "ℹ️ Tentang Project":
    st.markdown("## ℹ️ Tentang Project")
    st.markdown("""
    <div class="hero-banner">
        <h1>Improving Question Generation from Unstructured Indonesian Lecture Text</h1>
        <p>NLP-Based Preprocessing · Fine-tuned T5 · IDK-MRC · TyDiQA-ID · 2024</p>
    </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 👥 Tim Peneliti")
        for name, nim in [("Farros Rifantiarno Ramadhani","A11.2024.15694"),
                           ("Naia Syafina Hikmayanti","A11.2024.15554"),
                           ("Onalla Aldeanuva","A11.2024.15952")]:
            st.markdown(f"""<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:0.8rem 1rem;margin-bottom:0.5rem">
                <div style="font-weight:600">{name}</div><div style="font-size:0.82rem;color:#64748b">{nim}</div></div>""", unsafe_allow_html=True)

        st.markdown("### 🤖 Spesifikasi Model")
        for k, v in {"Base model":"cahya/t5-base-indonesian-summ","Architecture":"T5ForConditionalGeneration","Tokenizer":"T5Tokenizer",
                      "d_model":"768","d_ff":"3072","num_heads/layers":"12/12",
                      "vocab_size":"32,128","max_input_length":"1024",
                      "Training format":"generate question: answer: ... context: ...",
                      "weights":"model.safetensors",
                      "pad/eos/decoder_start":"0/1/0"}.items():
            st.markdown(f'<span class="info-chip">{k}: <b>{v}</b></span>', unsafe_allow_html=True)

    with c2:
        st.markdown("### 🎯 Masalah & Solusi")
        for p, s in [
            ("QG hanya bekerja pada teks terstruktur","Pipeline preprocessing 6 tahap"),
            ("Bullet point tidak bisa diproses langsung","Rekonstruksi bullet → kalimat naratif"),
            ("Teks kuliah minim tanda baca","Punctuation restoration otomatis"),
            ("Dokumen panjang > batas token","Chunking max 900 tok — model support 1024"),
            ("Dataset Indonesia terbatas","Fine-tune pada IDK-MRC + TyDiQA-ID"),
        ]:
            st.markdown(f'<div class="step-card"><h4>❌ {p}</h4><p>✅ {s}</p></div>', unsafe_allow_html=True)

        st.markdown("### 📚 Paper Rujukan")
        for paper, year, url in [
            ("Towards Automatic QG for Bahasa Indonesia","2024","https://link.springer.com/article/10.1007/s10639-024-12717-9"),
            ("Automatic QG using CopyNet","2024","https://www.sciencedirect.com/science/article/pii/S1877050924031314"),
            ("Enhancing QG in Bahasa Using PLMs","2024","https://www.iieta.org/journals/ria/paper/10.18280/ria.380421"),
        ]:
            st.markdown(f"- [{paper} ({year})]({url})")
