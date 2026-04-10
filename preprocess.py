import re
import unicodedata
from typing import List, Dict, Optional
import nltk
import streamlit as st

for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ── Pre-compiled regex ───────────────────────────────────────────────────────
_NOISE_RE = [
    re.compile(r"^\d+\s*$"),
    re.compile(r"^[ivxIVX]+\s*$"),
    re.compile(r"\f"),
    re.compile(r"^\d+\s+Bahan\s+Ajar", re.IGNORECASE),
    re.compile(r"Bahan\s+Ajar.*Komputer\s*$", re.IGNORECASE),
    re.compile(r"Frizka\s+Fitriana", re.IGNORECASE),
]
BULLET_RE       = re.compile(r"^[•\-\*\–\→●○►]\s+")
BULLET_CAP_RE   = re.compile(r"^[•\-\*\–\→●○►]\s+(.*)")
NUMBER_RE       = re.compile(r"^(\d+\.\s+|[a-zA-Z]\.\s+)")
NUMBER_CAP_RE   = re.compile(r"^(\d+)\.\s+(.*)")
COMPLETE_RE     = re.compile(r"[.!?]\s*$")
NEXT_LINE_RE    = re.compile(r"^(\d+\.|[•\-\*])")
CTRL_CHAR_RE    = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_SPACE_RE  = re.compile(r" {2,}")
DEHYPHEN_RE     = re.compile(r"(\w)-\n(\w)")
PUNCT_AFTER_RE  = re.compile(r"([.,;:!?])([^\s\"'])")
PUNCT_BEFORE_RE = re.compile(r"\s+([.,;:!?])")
CAPITALIZE_RE   = re.compile(r"(?<=[.!?])\s+([a-z])")
STRIP_NUM_RE    = re.compile(r"^(\d+\.|[a-zA-Z]\.)\s*")  # untuk heading strip

_ABBR = r"(?<!dll)(?<!dsb)(?<!dkk)(?<!yth)(?<!sdr)(?<!no)(?<!vol)(?<!hal)(?<!hlm)(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Prof)(?<!Jr)(?<!Sr)"
SENT_SPLIT    = re.compile(_ABBR + r"(?<=[.!?])\s+")
PARA_SPLIT_RE = re.compile(r"\n{2,}")

_TASK_KEYWORDS = frozenset({"tugas", "latihan", "soal", "buatlah",
                            "presentasikan", "kerjakan", "diskusikan"})

ORDINALS = {
    "1":"Pertama","2":"Kedua","3":"Ketiga","4":"Keempat",
    "5":"Kelima","6":"Keenam","7":"Ketujuh","8":"Kedelapan","9":"Kesembilan",
}
CONJUNCTIONS = frozenset({"dan","atau","serta","yang","untuk","dengan","pada",
                          "ke","dari","oleh","dalam","ini","itu","juga","namun"})


# ════════════════════════════════════════════════════════════════════════════
# FUNGSI BARU — 4 tambahan di atas pipeline sebelumnya
# ════════════════════════════════════════════════════════════════════════════

# ── 1. Abbreviation/Jargon Expansion ────────────────────────────────────────
# Mengapa penting untuk QG:
#   Teks slide sering hanya tulis "CPU" tanpa penjelasan. Model QG yang
#   dilatih pada teks naratif tidak bisa generate pertanyaan spesifik dari
#   singkatan saja. Dengan expand ke "Central Processing Unit (CPU)",
#   model bisa generate: "Apa fungsi Central Processing Unit dalam komputer?"
#
#   Strategi: expand hanya kemunculan PERTAMA agar tidak redundan di teks panjang.

_ABBR_MAP = {
    r"\bCPU\b":   "Central Processing Unit (CPU)",
    r"\bGPU\b":   "Graphics Processing Unit (GPU)",
    r"\bRAM\b":   "Random Access Memory (RAM)",
    r"\bROM\b":   "Read-Only Memory (ROM)",
    r"\bHDD\b":   "Hard Disk Drive (HDD)",
    r"\bSSD\b":   "Solid State Drive (SSD)",
    r"\bOS\b":    "Operating System (OS)",
    r"\bUI\b":    "User Interface (UI)",
    r"\bUX\b":    "User Experience (UX)",
    r"\bAPI\b":   "Application Programming Interface (API)",
    r"\bSQL\b":   "Structured Query Language (SQL)",
    r"\bHTML\b":  "HyperText Markup Language (HTML)",
    r"\bCSS\b":   "Cascading Style Sheets (CSS)",
    r"\bLAN\b":   "Local Area Network (LAN)",
    r"\bWAN\b":   "Wide Area Network (WAN)",
    r"\bISP\b":   "Internet Service Provider (ISP)",
    r"\bI/O\b":   "Input/Output (I/O)",
    r"\bALU\b":   "Arithmetic Logic Unit (ALU)",
    r"\bCU\b":    "Control Unit (CU)",
    r"\bBIOS\b":  "Basic Input Output System (BIOS)",
    r"\bNLP\b":   "Natural Language Processing (NLP)",
    r"\bAI\b":    "Artificial Intelligence (AI)",
    r"\bML\b":    "Machine Learning (ML)",
    r"\bDL\b":    "Deep Learning (DL)",
    r"\bPPT\b":   "presentasi (PPT)",
    r"\bCCU\b":   "Central Control Unit (CCU)",
    r"\bMB\b":    "Motherboard (MB)",
}
_ABBR_PATTERNS = [(re.compile(pat), repl) for pat, repl in _ABBR_MAP.items()]


def expand_abbreviations(text: str) -> str:
    """Expand singkatan teknis ke bentuk lengkap, hanya kemunculan pertama."""
    expanded = set()
    for pattern, replacement in _ABBR_PATTERNS:
        m = re.search(r"\b([A-Z/]+)\b", replacement)
        key = m.group(1) if m else replacement
        if key not in expanded:
            new_text, n = pattern.subn(replacement, text, count=1)
            if n > 0:
                text = new_text
                expanded.add(key)
    return text


# ── 2. Heading-to-Sentence Conversion ───────────────────────────────────────
# Mengapa penting:
#   Heading seperti "SISTEM KOMPUTER" di slide tidak bisa langsung jadi
#   context untuk QG. Tanpa kalimat penuh, model tidak punya anchor semantik.
#   Konversi ke: "Berikut adalah penjelasan tentang Sistem Komputer."
#   sehingga chunk yang mengikutinya punya konteks yang jelas.
#
#   Tidak dikonversi jika sudah kalimat lengkap (ada .!?)

def heading_to_sentence(text: str) -> str:
    """Konversi heading/judul pendek menjadi kalimat pengantar."""
    stripped = text.strip()
    if COMPLETE_RE.search(stripped):
        return text
    words = stripped.split()
    if len(words) > 8:
        return text
    # Hapus nomor/huruf di depan (1. atau a.)
    cleaned = STRIP_NUM_RE.sub("", stripped).strip()
    if not cleaned:
        return text
    return f"Berikut adalah penjelasan tentang {cleaned.title()}."


# ── 3. Post-Reconstruction Quality Filter ───────────────────────────────────
# Mengapa penting:
#   Setelah rekonstruksi numbered list, fragmen seperti "Pertama, input."
#   atau "Kedua, data." masih tersisa — terlalu pendek untuk jadi context QG.
#   Filter ini membuang kalimat < min_words kata setelah rekonstruksi.

def filter_reconstructed_sentences(text: str, min_words: int = 6) -> str:
    """Buang kalimat terlalu pendek hasil rekonstruksi."""
    try:
        sents = nltk.sent_tokenize(text)
    except Exception:
        sents = SENT_SPLIT.split(text)
    filtered = [s for s in sents if len(s.split()) >= min_words]
    return " ".join(filtered) if filtered else text


# ── 4. Section Context Stitching ────────────────────────────────────────────
# Mengapa penting untuk QG:
#   Chunk "Terdiri dari tiga komponen yaitu input, proses, output."
#   tanpa konteks section akan generate pertanyaan ambigu.
#   Dengan prefix section "Sistem Komputer. Terdiri dari...",
#   model generate: "Apa saja komponen Sistem Komputer?"
#
#   Cara kerja: track heading terakhir, prefix-kan ke chunk berikutnya.

def attach_section_context(chunks: List[Dict], max_prefix_words: int = 12) -> List[Dict]:
    """Tambahkan prefix konteks section ke setiap chunk."""
    current_section = ""
    enriched = []
    for ch in chunks:
        text  = ch.get("text", "")
        words = text.split()
        # Deteksi heading — pendek dan tidak ada tanda baca akhir
        if len(words) <= max_prefix_words and not COMPLETE_RE.search(text.strip()):
            current_section = text.strip()
            enriched.append(ch)
            continue
        ch = dict(ch)
        if current_section:
            section_short = " ".join(current_section.split()[:max_prefix_words])
            if not text.startswith(section_short[:15]):
                ch["text"] = f"{section_short}. {text}"
        ch["section"] = current_section
        enriched.append(ch)
    return enriched


# ════════════════════════════════════════════════════════════════════════════
# FUNGSI LAMA — tidak diubah, hanya reconstruct_paragraph ditambah heading
# ════════════════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """Hapus noise, normalisasi unicode, dehyphenation, line-joining, spasi."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = CTRL_CHAR_RE.sub(" ", text)
    text = DEHYPHEN_RE.sub(r"\1\2", text)
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        line = line.strip()
        if line and not any(p.search(line) for p in _NOISE_RE):
            clean_lines.append(line)
    joined = []
    for line in clean_lines:
        if not joined:
            joined.append(line)
            continue
        prev = joined[-1].strip()
        if not prev:
            joined.append(line)
            continue
        if prev[-1] in ".!?" and (line[0].isupper() or line[0].isdigit() or line.startswith(("•", "-", "*"))):
            joined.append(line)
        elif prev[-1] not in ".!?:" and (line[0].islower() or (line.split()[0].lower() in CONJUNCTIONS if line.split() else False)):
            joined[-1] = joined[-1] + " " + line
        else:
            joined[-1] = joined[-1] + "\n" + line
    text = "\n\n".join(joined)
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def is_content_page(text: str) -> bool:
    skip_kw = ("kata pengantar", "daftar isi", "isbn", "hak cipta",
               "cetakan", "diterbitkan", "perancang sampul", "ikapi")
    low = text.lower()
    if len(text.split()) < 20:
        return False
    if sum(1 for kw in skip_kw if kw in low) >= 2:
        return False
    return True


def is_educational_content(text: str) -> bool:
    if not text or not text.strip():
        return False
    low   = text.lower().strip()
    words = low.split()
    if not words:
        return False
    if words[0] in _TASK_KEYWORDS:
        return False
    lines_lower = [l.strip() for l in low.split("\n") if l.strip()]
    if lines_lower and lines_lower[0] in _TASK_KEYWORDS:
        return False
    if len(set(words) & _TASK_KEYWORDS) >= 3:
        return False
    return True


def merge_short_paragraphs(paras: List[str], min_words: int = 30) -> List[str]:
    if not paras:
        return paras
    merged = []
    for p in paras:
        if merged and len(merged[-1].split()) < min_words:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    if len(merged) > 1 and len(merged[-1].split()) < min_words:
        merged[-2] = merged[-2] + " " + merged[-1]
        merged.pop()
    return merged


def classify_paragraph(text: str) -> Dict:
    lines  = [l.strip() for l in text.split("\n") if l.strip()]
    total  = max(len(lines), 1)
    n_bul  = sum(1 for l in lines if BULLET_RE.match(l))
    n_num  = sum(1 for l in lines if NUMBER_RE.match(l))
    n_comp = sum(1 for l in lines if COMPLETE_RE.search(l))
    if   n_bul / total > 0.5:  ptype = "bullet"
    elif n_num / total > 0.4:  ptype = "numbered_list"
    elif n_comp / total > 0.6: ptype = "structured"
    elif len(lines) <= 2:      ptype = "heading"
    else:                      ptype = "mixed"
    return {"type": ptype, "has_bullet": n_bul > 0, "has_numbered": n_num > 0,
            "word_count": len(text.split()), "lines": lines}


def reconstruct_numbered(text: str) -> str:
    lines  = text.split("\n")
    result = []
    cur_num, cur_item = "", ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = NUMBER_CAP_RE.match(line)
        if m:
            if cur_item:
                content = cur_item.strip().rstrip(".")
                ordinal = ORDINALS.get(cur_num, f"Poin {cur_num}")
                result.append(f"{ordinal}, {content[0].lower()+content[1:]}.")
            cur_num, cur_item = m.group(1), m.group(2).strip()
        else:
            cur_item += " " + line if cur_item else line
    if cur_item:
        content = cur_item.strip().rstrip(".")
        ordinal = ORDINALS.get(cur_num, f"Poin {cur_num}")
        result.append(f"{ordinal}, {content[0].lower()+content[1:]}.")
    return " ".join(result)


def reconstruct_bullets(text: str) -> str:
    lines = text.split("\n")
    items, prefix = [], ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = BULLET_CAP_RE.match(line)
        if m:
            items.append(m.group(1).strip().rstrip("."))
        else:
            prefix += line + " "
    if not items:
        return text
    if len(items) == 1:
        joined = items[0]
    elif len(items) == 2:
        joined = f"{items[0]} dan {items[1]}"
    else:
        joined = ", ".join(items[:-1]) + f", dan {items[-1]}"
    prefix = prefix.strip()
    return (f"{prefix} Hal-hal tersebut meliputi: {joined}." if prefix
            else f"Terdapat beberapa hal, yaitu: {joined}.")


def reconstruct_paragraph(text: str, info: Dict) -> str:
    """Dispatch rekonstruksi. Heading sekarang dikonversi ke kalimat pengantar."""
    ptype = info["type"]
    if ptype == "heading":
        return heading_to_sentence(text)      # BARU: heading → kalimat
    if ptype == "numbered_list":
        return reconstruct_numbered(text)
    elif ptype == "bullet":
        return reconstruct_bullets(text)
    elif ptype == "mixed":
        if info["has_numbered"]: return reconstruct_numbered(text)
        if info["has_bullet"]:   return reconstruct_bullets(text)
    return text


def restore_punctuation(text: str) -> str:
    if not text or not text.strip():
        return text
    text = PUNCT_AFTER_RE.sub(r"\1 \2", text)
    text = PUNCT_BEFORE_RE.sub(r"\1", text)
    lines  = text.split("\n")
    merged = []
    i      = 0
    while i < len(lines):
        cur = lines[i].strip()
        if not cur:
            merged.append("")
            i += 1
            continue
        while (i + 1 < len(lines)
               and cur and cur[-1] not in ".!?:"
               and lines[i+1].strip()
               and not NEXT_LINE_RE.match(lines[i+1].strip())):
            i += 1
            nxt = lines[i].strip()
            if nxt and (nxt[0].islower() or nxt.split()[0].lower() in CONJUNCTIONS):
                cur = cur + " " + nxt
            else:
                merged.append(cur)
                cur = nxt
                break
        merged.append(cur)
        i += 1
    text = "\n".join(merged)
    paras = []
    for p in text.split("\n\n"):
        p = p.strip()
        if p and p[-1] not in ".!?" and len(p.split()) > 5:
            p += "."
        paras.append(p)
    text = "\n\n".join(paras)
    text = CAPITALIZE_RE.sub(lambda m: m.group(0)[:-1] + m.group(0)[-1].upper(), text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    return int(len(text.split()) * 1.3)


def chunk_text(text: str, max_tok: int = 450, overlap: int = 50, meta: Dict = None) -> List[Dict]:
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]
    if not sents:
        return []
    chunks, cid, start = [], 0, 0
    while start < len(sents):
        curr_sents, curr_tok, end = [], 0, start
        while end < len(sents):
            stok = estimate_tokens(sents[end])
            if curr_tok + stok > max_tok and curr_sents:
                break
            curr_sents.append(sents[end])
            curr_tok += stok
            end      += 1
        body = " ".join(curr_sents)
        if body.strip():
            entry = {"chunk_id": cid, "text": body, "n_tokens": curr_tok,
                     "n_sents": len(curr_sents), "word_count": len(body.split())}
            if meta:
                entry.update(meta)
            chunks.append(entry)
            cid += 1
        ov_tok, ov_cnt = 0, 0
        for s in reversed(curr_sents):
            ov_tok += estimate_tokens(s)
            ov_cnt += 1
            if ov_tok >= overlap:
                break
        start = max(end - ov_cnt, start + 1)
    return chunks


@st.cache_data(show_spinner=False)
def full_preprocess_pipeline(raw_text: str) -> Dict:
    """
    Full pipeline 7 tahap (naik dari 5 tahap versi lama):

    Tahap 1 — clean_text()
        Noise removal, normalisasi unicode, dehyphenation PDF, line joining.

    Tahap 2 — Filter halaman & konten non-edukatif
        is_content_page(): buang halaman cover/daftar isi.
        is_educational_content(): buang paragraf instruksi tugas/latihan.

    Tahap 3 — merge_short_paragraphs()
        Gabungkan paragraf < 30 kata agar chunk lebih bermakna.

    Tahap 4 — reconstruct_paragraph() [termasuk heading_to_sentence() BARU]
        bullet/numbered list → narasi.
        heading → kalimat pengantar (BARU).

    Tahap 5 — filter_reconstructed_sentences() [BARU]
        Buang fragmen pendek (< 6 kata) sisa rekonstruksi yang gagal.

    Tahap 6 — expand_abbreviations() [BARU]
        CPU→Central Processing Unit, NLP→Natural Language Processing, dst.
        Dilakukan SEBELUM punctuation restore agar tanda baca di singkatan
        tidak mengganggu restore logic.

    Tahap 7 — restore_punctuation()
        Tambah tanda baca, kapitalisasi, line merging.

    Tahap 8 — chunk_text() + attach_section_context() [BARU]
        Chunking sentence-aware + prefix section ke setiap chunk.
    """
    cleaned = clean_text(raw_text)
    if not is_content_page(cleaned):
        return {"raw": raw_text, "cleaned": cleaned, "reconstructed": "",
                "expanded": "", "restored": "", "chunks": [], "pipeline_stages": []}

    paras = [p.strip() for p in PARA_SPLIT_RE.split(cleaned) if p.strip()]

    # Tahap 2 lanjut: filter non-edukatif
    filtered_paras, in_task_block = [], False
    for p in paras:
        if not is_educational_content(p):
            in_task_block = True
            continue
        if in_task_block and (p.startswith(("•", "-", "*")) or
                               (len(p) > 1 and p[0].isdigit() and p[1] == ".")):
            continue
        in_task_block = False
        filtered_paras.append(p)

    paras = merge_short_paragraphs(filtered_paras, min_words=30)

    # Tahap 4: Rekonstruksi (termasuk heading → kalimat)
    recon_paras = []
    for p in paras:
        r = reconstruct_paragraph(p, classify_paragraph(p))
        recon_paras.append(r)
    recon = "\n\n".join(recon_paras)

    # Tahap 5: Buang fragmen pendek post-rekonstruksi
    filtered_recon = []
    for p in recon.split("\n\n"):
        p = p.strip()
        if p:
            filtered_recon.append(filter_reconstructed_sentences(p, min_words=6))
    recon = "\n\n".join(p for p in filtered_recon if p.strip())

    # Tahap 6: Expand abbreviations
    expanded = expand_abbreviations(recon)

    # Tahap 7: Punctuation restoration
    restored = restore_punctuation(expanded)

    # Tahap 8: Chunking + section context
    chunks = chunk_text(restored)
    chunks = attach_section_context(chunks)

    pipeline_stages = [
        {"stage": "1. Raw Input",             "text": raw_text},
        {"stage": "2. Cleaned",               "text": cleaned},
        {"stage": "3. Reconstructed",         "text": recon},
        {"stage": "4. Abbreviation Expanded", "text": expanded},
        {"stage": "5. Punct. Restored",       "text": restored},
    ]

    return {
        "raw"            : raw_text,
        "cleaned"        : cleaned,
        "reconstructed"  : recon,
        "expanded"       : expanded,
        "restored"       : restored,
        "chunks"         : chunks,
        "pipeline_stages": pipeline_stages,
    }


# ── Answer Selection ──────────────────────────────────────────────────────────
_BAD_ANSWER_STARTS = re.compile(
    r"^(bab|gambar|tabel|pertama|kedua|ketiga|keempat|kelima|keenam|"
    r"ketujuh|kedelapan|berikut|adalah|kemudian|selain|adapun|oleh|"
    r"berikut adalah penjelasan tentang)",
    re.IGNORECASE)
_DIGIT_START_RE = re.compile(r"^\d+")


def _answer_score(sent: str) -> float:
    words = sent.split()
    n     = len(words)
    if n < 6:
        return -1
    if _BAD_ANSWER_STARTS.match(sent) or _DIGIT_START_RE.match(sent):
        return -1
    score = 0.0
    if "adalah" in words or "merupakan" in words or "yaitu" in words:
        score += 3.0
    # Bonus: kalimat dengan singkatan yang sudah diexpand → lebih informatif
    if re.search(r"\([A-Z]{2,}\)", sent):
        score += 1.5
    if 8 <= n <= 30:
        score += 2.0
    elif n > 30:
        score += 0.5
    if sent.rstrip()[-1] in ".!?":
        score += 1.0
    score += n * 0.05
    return score


def pick_answer(text: str) -> str:
    """Pilih kalimat terbaik sebagai pseudo-answer berdasarkan informativeness."""
    try:
        sents = nltk.sent_tokenize(text)
    except Exception:
        sents = SENT_SPLIT.split(text)
    if not sents:
        return text
    scored = [(s, _answer_score(s)) for s in sents]
    best   = max(scored, key=lambda x: x[1])
    if best[1] < 0:
        return max(sents, key=len)
    return best[0]
