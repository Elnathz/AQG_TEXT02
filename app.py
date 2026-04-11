"""
AQG — Automatic Question Generator
Single-page UX: Upload → Popup → Quiz (one by one)
Kelompok: Farros Rifantiarno R. | Naia Syafina H. | Onalla Aldeanuva
"""

import os, re, io, json, random, warnings
import streamlit as st
import torch
import difflib

warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────────
MODEL_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MAX_INPUT_LEN  = 1024
MAX_TARGET_LEN = 64
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
GEN_CONFIG     = dict(
    decoder_start_token_id=0, eos_token_id=1, pad_token_id=0,
    use_cache=True, max_new_tokens=MAX_TARGET_LEN, num_beams=4,
    repetition_penalty=2.5, length_penalty=1.0,
    early_stopping=True, no_repeat_ngram_size=3,
)
# REQUIRED_FILES = [
#     "config.json", "generation_config.json",
#     "tokenizer.json", "tokenizer_config.json", "model.safetensors"
# ]

# ── PAGE CONFIG ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQG — Question Generator",
    page_icon="✦",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── SIDEBAR ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <style>
    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #1E3A5F 0%, #2563A8 100%) !important;
    }
    [data-testid="stSidebar"] { color: #E8F4FF !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(147,196,238,0.25) !important; }
    </style>

    <div style="padding: 1.4rem 0.4rem 0.6rem;">
        <div style="font-size:0.6rem;letter-spacing:0.22em;text-transform:uppercase;
                    color:#93C4EE;font-weight:600;margin-bottom:0.5rem;">✦ NLP Project · 2026</div>
        <div style="font-family:'Georgia',serif;font-size:1.5rem;font-weight:700;
                    color:#FFFFFF;line-height:1.2;margin-bottom:0.3rem;">
            Automatic<br>Question<br>Generator
        </div>
        <div style="font-size:0.75rem;color:rgba(147,196,238,0.8);margin-top:0.4rem;">
            Fine-tuned IndoT5 untuk pembangkitan soal otomatis dari teks kuliah Bahasa Indonesia.
        </div>
    </div>
    <hr style="margin: 1.2rem 0;">

    <div style="font-size:0.6rem;letter-spacing:0.18em;text-transform:uppercase;
                color:#93C4EE;font-weight:600;margin-bottom:0.8rem;">👥 Anggota Tim</div>
    """, unsafe_allow_html=True)

    members = [
        ("Farros Rifantiarno R.", "A11.2024.15694"),
        ("Naia Syafina H.",       "A11.2024.15554"),
        ("Onalla Aldeanuva",      "A11.2024.15952"),
    ]
    for name, role in members:
        st.markdown(f"""
        <div style="display:flex;flex-direction:column;margin-bottom:0.75rem;
                    background:rgba(255,255,255,0.07);border-radius:10px;
                    padding:0.6rem 0.8rem;">
            <span style="font-size:0.83rem;font-weight:600;color:#FFFFFF;">{name}</span>
            <span style="font-size:0.7rem;color:rgba(147,196,238,0.75);margin-top:1px;">{role}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <hr style="margin: 1.2rem 0;">
    <div style="font-size:0.6rem;letter-spacing:0.18em;text-transform:uppercase;
                color:#93C4EE;font-weight:600;margin-bottom:0.8rem;">🤖 Informasi Model</div>
    """, unsafe_allow_html=True)

    model_info = [
        ("Model",       "IndoT5-base"),
        ("Task",        "Question Generation"),
        ("Dataset",     "IDK-MRC + TyDiQA-ID"),
        ("Pipeline",    "6-stage preprocessing"),
        ("Framework",   "HuggingFace Transformers"),
        ("Device",      DEVICE.upper()),
    ]
    for label, val in model_info:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    margin-bottom:0.45rem;">
            <span style="font-size:0.72rem;color:rgba(147,196,238,0.75);">{label}</span>
            <span style="font-size:0.72rem;font-weight:600;color:#FFFFFF;
                         background:rgba(255,255,255,0.1);border-radius:6px;
                         padding:0.15rem 0.5rem;">{val}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:2rem;font-size:0.65rem;color:rgba(147,196,238,0.5);text-align:center;">
        © 2026 · Kelompok AQG
    </div>
    """, unsafe_allow_html=True)

# ── JS FIX: paksa sidebar tetap visible setiap rerun ─────────────────────────
st.markdown("""
<script>
(function(){
    if(document.getElementById('aqg-sb-fix'))return;
    var s=document.createElement('style');
    s.id='aqg-sb-fix';
    s.textContent=
        '[data-testid="stSidebarCollapseButton"],'
        +'[data-testid="stSidebarOpenButton"],'
        +'[data-testid="collapsedControl"]'
        +'{visibility:visible!important;display:flex!important;opacity:1!important;pointer-events:auto!important;}';
    document.head.appendChild(s);
    function fix(){
        document.querySelectorAll(
            '[data-testid="stSidebarCollapseButton"],'
            +'[data-testid="stSidebarOpenButton"],'
            +'[data-testid="collapsedControl"]'
        ).forEach(function(e){
            e.style.setProperty('visibility','visible','important');
            e.style.setProperty('opacity','1','important');
            e.style.setProperty('display','flex','important');
            e.style.setProperty('pointer-events','auto','important');
        });
    }
    fix();
    new MutationObserver(fix).observe(document.body,{childList:true,subtree:true});
})();
</script>
""", unsafe_allow_html=True)

# ── GLOBAL CSS ────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Lora:ital,wght@0,400;0,600;1,400&display=swap');

:root {
    --blue-900: #1E3A5F;
    --blue-700: #2563A8;
    --blue-500: #4A90D9;
    --blue-300: #93C4EE;
    --blue-100: #DBEAFE;
    --blue-50:  #EFF6FF;
    --bg-main:  #F0F6FF;
    --bg-card:  #FFFFFF;
    --bg-muted: #E8F0FD;
    --text-dark: #1A2B45;
    --text-mid:  #3D5A80;
    --text-soft: #6B87A8;
    --border:    #C8DCF5;
    --border-soft: #DDEAF9;
    --green-bg: #E8F7F2;
    --red-bg:   #FEF2F2;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: var(--text-dark);
}

#MainMenu { visibility: hidden; }


.main .block-container {
    background: var(--bg-main);
    padding-top: 2.5rem;
    padding-bottom: 4rem;
    max-width: 720px;
}

/* ── HERO ── */
.hero {
    background: linear-gradient(135deg, var(--blue-900) 0%, var(--blue-700) 100%);
    border-radius: 20px;
    padding: 1.8rem 1.6rem 1.4rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content:''; position:absolute; top:-40px; right:-40px;
    width:180px; height:180px; background:rgba(255,255,255,0.04); border-radius:50%;
}
.hero::after {
    content:''; position:absolute; bottom:-60px; left:-20px;
    width:220px; height:220px; background:rgba(255,255,255,0.03); border-radius:50%;
}
.hero-eyebrow {
    font-size:0.62rem; letter-spacing:0.22em; text-transform:uppercase;
    color:var(--blue-300); font-weight:600; margin-bottom:0.6rem;
}
.hero-title {
    font-family:'Lora',serif; font-size:1.6rem; line-height:1.18;
    color:#FFF; font-weight:600; margin:0 0 0.4rem;
}
.hero-title em { font-style:italic; color:#93C4EE; font-weight:400; }
.hero-sub { font-size:0.8rem; color:rgba(147,196,238,0.85); font-weight:300; margin-top:0.5rem; }

/* ── SECTION LABEL ── */
.sec-label {
    font-size:0.65rem; letter-spacing:0.16em; text-transform:uppercase;
    color:var(--text-soft); border-left:3px solid var(--blue-500);
    padding-left:0.7rem; margin-bottom:1rem; font-weight:600;
}

/* ── CARD ── */
.card {
    background:var(--bg-card); border:1px solid var(--border-soft);
    border-radius:14px; padding:1.6rem 1.8rem; margin-bottom:1rem;
}

/* ── POPUP ── */
@keyframes popIn {
    from { opacity:0; transform:scale(0.82) translateY(24px); }
    to   { opacity:1; transform:scale(1) translateY(0); }
}

/* ── QUIZ ── */
.quiz-meta {
    display:flex; align-items:center; justify-content:space-between;
    margin-bottom:0.9rem;
}
.quiz-meta-label {
    font-size:0.63rem; letter-spacing:0.16em; text-transform:uppercase;
    color:var(--text-soft); font-weight:600;
}
.quiz-meta-counter {
    font-family:'Lora',serif; font-size:1rem;
    color:var(--blue-700); font-weight:600;
}
.progress-bar-wrap {
    background:var(--blue-100); border-radius:99px;
    height:5px; margin-bottom:1.8rem; overflow:hidden;
}
.progress-bar-fill {
    height:100%;
    background:linear-gradient(90deg, var(--blue-700), var(--blue-500));
    border-radius:99px; transition:width 0.45s ease;
}
.quiz-q-label {
    font-size:0.62rem; letter-spacing:0.16em; text-transform:uppercase;
    color:var(--blue-500); font-weight:600; margin-bottom:0.55rem;
}
.quiz-q-text {
    font-family:'Lora',serif; font-size:1.15rem;
    color:var(--text-dark); line-height:1.58; margin-bottom:1.5rem;
}

/* ── RADIO ── */
div[data-testid="stRadio"] > div > label * {
    color: var(--text-dark) !important;
}
div[data-testid="stRadio"] label {
    color: var(--text-dark) !important;
}
div[data-testid="stRadio"] > label { display:none !important; }
div[data-testid="stRadio"] > div { gap:9px !important; flex-direction:column !important; }
div[data-testid="stRadio"] > div > label {
    background:var(--bg-card) !important;
    border:1.5px solid var(--border) !important;
    border-radius:10px !important; padding:0.82rem 1.1rem !important;
    cursor:pointer !important;
    transition:border-color 0.15s, background 0.15s !important;
    color:var(--text-dark) !important; font-size:0.88rem !important;
    width:100% !important;
}
div[data-testid="stRadio"] > div > label:hover {
    border-color:var(--blue-500) !important;
    background:var(--blue-50) !important;
}
div[data-testid="stRadio"] > div > label[data-checked="true"] {
    border-color:var(--blue-700) !important;
    background:var(--blue-50) !important;
    color:var(--blue-700) !important; font-weight:600 !important;
}

/* ── RESULT ── */
.result-card {
    background:var(--bg-card); border:1px solid var(--border-soft);
    border-radius:12px; padding:1.1rem 1.4rem; margin-bottom:0.7rem;
    border-left:4px solid var(--border);
}
.result-card.correct { border-left-color:#16A34A; background:var(--green-bg); }
.result-card.wrong   { border-left-color:#DC2626; background:var(--red-bg); }
.result-q {
    font-family:'Lora',serif; font-size:0.93rem;
    color:var(--text-dark); margin-bottom:0.35rem;
}
.result-ans { font-size:0.8rem; color:var(--text-mid); }

/* ── SCORE ── */
.score-wrap { text-align:center; padding:1.8rem 0 1.4rem; }
.score-big {
    font-family:'Lora',serif; font-size:4.5rem;
    font-weight:600; color:var(--blue-700); line-height:1;
}
.score-label {
    font-size:0.68rem; letter-spacing:0.16em; text-transform:uppercase;
    color:var(--text-soft); margin-top:0.4rem; font-weight:600;
}
.score-grade {
    display:inline-block; background:var(--blue-50); color:var(--blue-700);
    border:1.5px solid var(--blue-100); border-radius:99px;
    font-size:0.74rem; font-weight:700; padding:0.28rem 1.2rem;
    margin-top:0.7rem; letter-spacing:0.08em; text-transform:uppercase;
}

/* ── BUTTONS ── */
.stButton > button {
    background:var(--blue-700) !important; color:#FFF !important;
    border:none !important; border-radius:10px !important;
    font-family:'Plus Jakarta Sans',sans-serif !important;
    font-size:0.87rem !important; font-weight:600 !important;
    padding:0.65rem 1.8rem !important;
    transition:background 0.15s, transform 0.1s !important;
    letter-spacing:0.01em !important;
}
.stButton > button:hover {
    background:var(--blue-900) !important;
    transform:translateY(-1px) !important;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploader"] {
    background:var(--bg-card) !important;
    border:2px dashed var(--border) !important;
    border-radius:14px !important;
    transition:border-color 0.2s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color:var(--blue-500) !important;
}

/* progress bar */
div[data-testid="stProgress"] > div > div {
    background:var(--blue-500) !important;
}

/* slider */
.stSlider [data-baseweb="slider"] [data-testid="stThumbValue"] {
    background:var(--blue-700) !important;
}
</style>
""", unsafe_allow_html=True)

# ── HELPERS ─────────────────────────────────────────────────────────────
from preprocess import full_preprocess_pipeline, pick_answer

def extract_text_from_pdf(b):
    try:
        import pdfplumber
        parts = []
        with pdfplumber.open(io.BytesIO(b)) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    parts.append(t)
        return "\n\n".join(parts)
    except Exception as e:
        return f"[Error PDF: {e}]"

def extract_text_from_docx(b):
    try:
        from docx import Document
        doc = Document(io.BytesIO(b))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        return f"[Error DOCX: {e}]"

def extract_text_from_pptx(b):
    try:
        from pptx import Presentation
        prs = Presentation(io.BytesIO(b))
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
        return "\n".join(parts)
    except Exception as e:
        return f"[Error PPTX: {e}]"

# def check_model_files():
#     missing = [f for f in REQUIRED_FILES
#                if not os.path.exists(os.path.join(MODEL_DIR, f))]
#     return len(missing) == 0, missing

@st.cache_resource(show_spinner=False)
def load_model():
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    repo_id = "elnathzzz/idT5AQG"
    try:
        tokenizer = T5Tokenizer.from_pretrained(repo_id)
        model = T5ForConditionalGeneration.from_pretrained(
            repo_id,
            use_safetensors=True,
            torch_dtype=torch.float32
        )
        model.config.use_cache = True
        model.to(DEVICE).eval()
        return tokenizer, model, None
    except Exception as e:
        return None, None, str(e)

def generate_question(context, answer, tokenizer, model):
    input_text = f"generate question: answer: {answer.strip()} context: {context.strip()}" 
    try:
        inputs = tokenizer(
            input_text, max_length=MAX_INPUT_LEN,
            truncation=True, padding=False, return_tensors="pt"
        ).to(DEVICE)
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                **GEN_CONFIG
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return result if result else "[tidak dapat di-generate]"
    except Exception as e:
        return f"[Error: {e}]"

def build_choices(questions):
    # Mengambil semua jawaban dan memastikan semuanya unik (menghapus duplikat)
    unique_all_answers = list(set([q["pseudo_answer"].strip() for q in questions]))
    choices_all = []
    
    for i, q in enumerate(questions):
        correct = q["pseudo_answer"].strip()
        
        # Membuat kumpulan pengecoh yang TIDAK BOLEH SAMA dengan jawaban benar
        pool = [a for a in unique_all_answers if a.lower() != correct.lower()]
        random.shuffle(pool)
        
        # Ambil maksimal 3 pengecoh
        distractors = pool[:3]
        
        # Jika pengecoh dari teks kurang dari 3, tambahkan opsi fallback ini
        fallbacks = [
            "Semua jawaban di atas benar", 
            "Tidak ada jawaban yang tepat", 
            "Informasi tidak disebutkan"
        ]
        
        fallback_idx = 0
        while len(distractors) < 3:
            distractors.append(fallbacks[fallback_idx])
            fallback_idx += 1
            
        # Gabungkan pengecoh dengan jawaban yang benar lalu acak urutannya
        opts = distractors + [correct]
        random.shuffle(opts)
        choices_all.append(opts)
        
    return choices_all

# ── SESSION STATE ────────────────────────────────────────────────────────
defaults = {
    "phase":        "upload",
    "questions":    [],
    "quiz_choices": [],
    "quiz_idx":     0,
    "quiz_answers": {},
    "quiz_score":   0,
    "raw_text":     "",
    "file_name":    "",
    "max_q":        8,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── HERO (always visible) ────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">✦ Automatic Question Generation · 2026</div>
    <h1 class="hero-title">Dari teks kuliah<br>ke pertanyaan <em>bermakna</em></h1>
    <p class="hero-sub">Fine-tuned IndoT5 · Pipeline preprocessing 6 tahap · IDK-MRC &amp; TyDiQA-ID</p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════
# PHASE: UPLOAD
# ════════════════════════════════════════════════════
if st.session_state.phase == "upload":

    # ok_model, miss = check_model_files()
    # if not ok_model:
    #     st.error(f"❌ File model belum lengkap: `{'`, `'.join(miss)}`")
    #     st.stop()

    st.markdown('<div class="sec-label">Upload materi kuliah</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drag & drop atau klik — PDF, DOCX, atau PPTX",
        type=["pdf", "docx", "pptx"],
        label_visibility="collapsed",
    )

    if uploaded:
        ftype  = uploaded.name.split(".")[-1].lower()
        fbytes = uploaded.read()

        col_q, col_btn = st.columns([3, 1])
        with col_q:
            max_q = st.slider("Jumlah soal", 3, 20, 8)
        with col_btn:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Generate →", use_container_width=True, type="primary"):
                with st.spinner("📄 Membaca file..."):
                    extractor = {
                        "pdf":  extract_text_from_pdf,
                        "docx": extract_text_from_docx,
                        "pptx": extract_text_from_pptx,
                    }
                    raw_text = extractor[ftype](fbytes)

                if raw_text.startswith("[Error"):
                    st.error(raw_text)
                else:
                    st.session_state.raw_text  = raw_text
                    st.session_state.file_name = uploaded.name
                    st.session_state.max_q     = max_q
                    st.session_state.phase     = "generating"
                    st.rerun()


# ════════════════════════════════════════════════════
# PHASE: GENERATING
# ════════════════════════════════════════════════════
elif st.session_state.phase == "generating":

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### ⚙️ Sedang memproses materi...")
    st.markdown('</div>', unsafe_allow_html=True)

    with st.spinner("Memuat model AI..."):
        tokenizer, model, err = load_model()

    if err:
        st.error(f"❌ {err}")
        if st.button("← Kembali"):
            st.session_state.phase = "upload"
            st.rerun()
        st.stop()

    with st.spinner("Menjalankan preprocessing..."):
        res = full_preprocess_pipeline(st.session_state.raw_text)

    import difflib
    max_q = st.session_state.max_q
    chunks = res.get("chunks", [])
    pb = st.progress(0.0, text="Generating soal...")

    results = []
    seen_questions = []

    for idx, ch in enumerate(chunks):
        if len(results) >= max_q:
            break

        text = ch.get("text", "").strip()
        if not text:
            continue

        answer = pick_answer(text)
        q = generate_question(text, answer, tokenizer, model)
        q_norm = q.lower().strip()

        if len(q_norm) >= 8 and not q_norm.startswith("[error"):
            is_duplicate = False
            for seen_q in seen_questions:
                similarity = difflib.SequenceMatcher(None, q_norm, seen_q).ratio()
                if similarity > 0.90:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                seen_questions.append(q_norm)
                results.append({
                    "chunk_id": ch.get("chunk_id", idx),
                    "question": q,
                    "context": text,
                    "pseudo_answer": answer,
                })
                
        pb.progress(min(len(results) / max_q, 1.0), text=f"Generating soal... {len(results)}/{max_q}")

    pb.empty()

    if len(results) == 0:
        st.error("Gagal membuat soal. Materi mungkin terlalu pendek atau format PDF tidak terbaca.")
        if st.button("Kembali"):
            st.session_state.phase = "upload"
            st.rerun()
        st.stop()

    st.session_state.questions = results
    st.session_state.quiz_choices = build_choices(results)
    st.session_state.quiz_idx = 0
    st.session_state.quiz_answers = {}
    st.session_state.quiz_score = 0
    st.session_state.phase = "popup"
    st.rerun()


# ════════════════════════════════════════════════════
# PHASE: POPUP
# ════════════════════════════════════════════════════
elif st.session_state.phase == "popup":
    n = len(st.session_state.questions)

    st.markdown("""
    <style>
    .main .block-container { background: rgba(10,20,40,0.55) !important; }
    </style>
    """, unsafe_allow_html=True)

    _, col_mid, _ = st.columns([1, 3, 1])
    with col_mid:
        st.markdown(f"""
        <div style="
            background:#FFF;
            border-radius:22px;
            padding:2.6rem 2.4rem 1.6rem;
            text-align:center;
            box-shadow:0 28px 70px rgba(30,58,95,0.28);
            border-top:4px solid #4A90D9;
            margin-top:2rem;
            animation:popIn 0.38s cubic-bezier(0.34,1.56,0.64,1);
        ">
            <div style="font-size:3rem;margin-bottom:0.9rem;">🎉</div>
            <div style="font-family:'Lora',serif;font-size:1.6rem;font-weight:600;
                        color:#1A2B45;margin-bottom:0.5rem;">Soal siap!</div>
            <p style="font-size:0.84rem;color:#6B87A8;line-height:1.65;margin-bottom:1.4rem;">
                Materi dari <b style="color:#1A2B45;">{st.session_state.file_name}</b><br>
                berhasil diproses menjadi soal pilihan ganda.
            </p>
            <div style="display:inline-flex;align-items:center;gap:0.4rem;
                        background:#EFF6FF;color:#2563A8;
                        border:1.5px solid #DBEAFE;border-radius:99px;
                        font-size:0.74rem;font-weight:700;padding:0.3rem 1.1rem;
                        margin-bottom:1.8rem;letter-spacing:0.04em;">
                ✦ &nbsp;{n} soal pilihan ganda
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

        if st.button("🚀  Mulai Kuis", use_container_width=True, type="primary"):
            st.session_state.phase = "quiz"
            st.rerun()

        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

        if st.button("↩  Upload ulang", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()


# ════════════════════════════════════════════════════
# PHASE: QUIZ — satu per satu
# ════════════════════════════════════════════════════
elif st.session_state.phase == "quiz":
    questions   = st.session_state.questions
    choices_all = st.session_state.quiz_choices
    idx         = st.session_state.quiz_idx
    total       = len(questions)

    if idx >= total:
        st.session_state.phase = "result"
        st.rerun()

    q    = questions[idx]
    opts = choices_all[idx]
    pct  = idx / total * 100

    st.markdown(f"""
    <div class="quiz-meta">
        <span class="quiz-meta-label">Progress kuis</span>
        <span class="quiz-meta-counter">{idx + 1} / {total}</span>
    </div>
    <div class="progress-bar-wrap">
        <div class="progress-bar-fill" style="width:{pct:.1f}%"></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card">
        <div class="quiz-q-label">Pertanyaan {idx + 1:02d}</div>
        <div class="quiz-q-text">{q['question']}</div>
    </div>
    """, unsafe_allow_html=True)

    selected = st.radio(
        "Pilih jawaban:",
        options=opts,
        key=f"quiz_radio_{idx}",
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col_back, col_spacer, col_next = st.columns([1, 2, 1])
    with col_back:
        if idx > 0:
            if st.button("← Kembali", use_container_width=True):
                st.session_state.quiz_idx = idx - 1
                st.rerun()
    with col_next:
        btn_label = "Selesai ✓" if idx == total - 1 else "Lanjut →"
        if st.button(btn_label, use_container_width=True, type="primary"):
            st.session_state.quiz_answers[idx] = selected
            if selected.strip().lower() == q["pseudo_answer"].strip().lower():
                st.session_state.quiz_score += 1
            st.session_state.quiz_idx = idx + 1
            if st.session_state.quiz_idx >= total:
                st.session_state.phase = "result"
            st.rerun()


# ════════════════════════════════════════════════════
# PHASE: RESULT
# ════════════════════════════════════════════════════
elif st.session_state.phase == "result":
    questions = st.session_state.questions
    answers   = st.session_state.quiz_answers
    score     = st.session_state.quiz_score
    total     = len(questions)
    pct       = round(score / total * 100) if total else 0
    grade     = "A" if pct >= 85 else "B" if pct >= 70 else "C" if pct >= 55 else "D"

    st.markdown(f"""
    <div class="score-wrap">
        <div class="score-big">{pct}%</div>
        <div class="score-label">Skor akhir · {score} dari {total} benar</div>
        <div class="score-grade">Grade {grade}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="sec-label">Rekap jawaban</div>', unsafe_allow_html=True)

    for i, q in enumerate(questions):
        usr   = answers.get(i, "(tidak dijawab)")
        is_ok = usr.strip().lower() == q["pseudo_answer"].strip().lower()
        cls   = "correct" if is_ok else "wrong"
        icon  = "✓" if is_ok else "✕"
        color = "#0F7B55" if is_ok else "#B91C1C"
        st.markdown(f"""
        <div class="result-card {cls}">
            <div style="font-size:0.62rem;letter-spacing:0.14em;text-transform:uppercase;
                        color:{color};font-weight:700;margin-bottom:0.35rem;">{icon} Soal {i+1:02d}</div>
            <div class="result-q">{q['question']}</div>
            <div class="result-ans">Jawabanmu: <b>{usr}</b></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔄 Ulangi Kuis", use_container_width=True):
            st.session_state.quiz_idx     = 0
            st.session_state.quiz_answers = {}
            st.session_state.quiz_score   = 0
            st.session_state.quiz_choices = build_choices(questions)
            st.session_state.phase        = "quiz"
            st.rerun()
    with col2:
        if st.button("📤 Upload Materi Baru", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            st.rerun()