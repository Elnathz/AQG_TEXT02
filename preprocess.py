import re
import unicodedata
from typing import List, Dict
import nltk
import streamlit as st

for pkg in ["punkt", "punkt_tab"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)

# ── Pre-compiled regex (compiled ONCE at module load, not per-call) ──
_NOISE_RE = [
    re.compile(r"^\d+\s*$"),                                  # Standalone page number
    re.compile(r"^[ivxIVX]+\s*$"),                             # Standalone roman numeral
    re.compile(r"\f"),                                          # Form feed
    re.compile(r"^\d+\s+Bahan\s+Ajar", re.IGNORECASE),         # "2 Bahan Ajar Aplikasi Komputer"
    re.compile(r"Bahan\s+Ajar.*Komputer\s*$", re.IGNORECASE),  # Footer variant
    re.compile(r"Frizka\s+Fitriana", re.IGNORECASE),            # Author name + page number
]
BULLET_RE      = re.compile(r"^[•\-\*\–\→●○►]\s+")
BULLET_CAP_RE  = re.compile(r"^[•\-\*\–\→●○►]\s+(.*)")
NUMBER_RE      = re.compile(r"^(\d+\.\s+|[a-zA-Z]\.\s+)")
NUMBER_CAP_RE  = re.compile(r"^(\d+)\.\s+(.*)")
COMPLETE_RE    = re.compile(r"[.!?]\s*$")
NEXT_LINE_RE   = re.compile(r"^(\d+\.|[•\-\*])")
CTRL_CHAR_RE   = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_SPACE_RE = re.compile(r" {2,}")
MULTI_NL_RE    = re.compile(r"\n{3,}")
DEHYPHEN_RE    = re.compile(r"(\w)-\n(\w)")             # PDF line-break hyphenation
PUNCT_AFTER_RE = re.compile(r"([.,;:!?])([^\s\"'])")
PUNCT_BEFORE_RE= re.compile(r"\s+([.,;:!?])")
CAPITALIZE_RE  = re.compile(r"(?<=[.!?])\s+([a-z])")

# ── Abbreviation-safe sentence splitting ─────────────
# Jangan pecah kalimat pada singkatan umum Indonesia
_ABBR = r"(?<!dll)(?<!dsb)(?<!dkk)(?<!yth)(?<!sdr)(?<!no)(?<!vol)(?<!hal)(?<!hlm)(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Prof)(?<!Jr)(?<!Sr)"
SENT_SPLIT = re.compile(_ABBR + r"(?<=[.!?])\s+")

PARA_SPLIT_RE = re.compile(r"\n{2,}")

# ── Filter konten non-edukatif (Tugas/Latihan/Soal → skip) ─────────
_TASK_KEYWORDS = frozenset({"tugas", "latihan", "soal", "buatlah",
                            "presentasikan", "kerjakan", "diskusikan"})

ORDINALS = {
    "1":"Pertama","2":"Kedua","3":"Ketiga","4":"Keempat",
    "5":"Kelima","6":"Keenam","7":"Ketujuh","8":"Kedelapan","9":"Kesembilan",
}
CONJUNCTIONS = frozenset({"dan","atau","serta","yang","untuk","dengan","pada",
                          "ke","dari","oleh","dalam","ini","itu","juga","namun"})


def clean_text(text: str) -> str:
    """Hapus noise, normalisasi unicode, dehyphenation, line-joining, spasi."""
    if not text:
        return ""
    # 1. Normalisasi unicode
    text = unicodedata.normalize("NFKC", text)
    # 2. Hapus karakter kontrol
    text = CTRL_CHAR_RE.sub(" ", text)
    # 3. Dehyphenation — gabungkan kata yang terpotong di akhir baris PDF
    text = DEHYPHEN_RE.sub(r"\1\2", text)
    # 4. Filter baris noise (header, footer, author name, page numbers)
    lines = text.split("\n")
    clean_lines = []
    for line in lines:
        line = line.strip()
        if line and not any(p.search(line) for p in _NOISE_RE):
            clean_lines.append(line)
    # 5. Line-joining & Paragraph Grouping
    joined = []
    for line in clean_lines:
        if not joined:
            joined.append(line)
            continue
            
        prev = joined[-1].strip()
        if not prev:
            joined.append(line)
            continue
            
        # Kasus 1: Baris baru & paragraf baru
        if prev[-1] in '.!?' and (line[0].isupper() or line[0].isdigit() or line.startswith(('•', '-', '*'))):
            joined.append(line)
        # Kasus 2: Line wrap
        elif prev[-1] not in '.!?:' and (line[0].islower() or (line.split()[0].lower() in CONJUNCTIONS if line.split() else False)):
            joined[-1] = joined[-1] + ' ' + line
        # Kasus 3: Header diikuti list, atau title
        else:
            joined[-1] = joined[-1] + '\n' + line

    text = "\n\n".join(joined)
    # 6. Normalisasi spasi
    text = MULTI_SPACE_RE.sub(" ", text)
    return text.strip()


def is_content_page(text: str) -> bool:
    """Saring halaman non-konten (cover, daftar isi, kata pengantar)."""
    skip_kw = ('kata pengantar', 'daftar isi', 'isbn', 'hak cipta',
               'cetakan', 'diterbitkan', 'perancang sampul', 'ikapi')
    low = text.lower()
    if len(text.split()) < 20:
        return False
    if sum(1 for kw in skip_kw if kw in low) >= 2:
        return False
    return True


def is_educational_content(text: str) -> bool:
    """Filter paragraf non-edukatif: instruksi tugas/PR/latihan."""
    if not text or not text.strip():
        return False
    low = text.lower().strip()
    words = low.split()
    if not words:
        return False
    # Skip jika paragraf (atau baris pertama) dimulai dengan kata kunci tugas
    if words[0] in _TASK_KEYWORDS:
        return False
    
    # Deteksi "Tugas" sebagai header di dalam blok teks
    lines_lower = [l.strip() for l in low.split('\n') if l.strip()]
    if lines_lower and lines_lower[0] in _TASK_KEYWORDS:
        return False

    # Skip jika banyak kata-kata instruksi (>= 3 hits)
    if len(set(words) & _TASK_KEYWORDS) >= 3:
        return False
    return True


def merge_short_paragraphs(paras: List[str], min_words: int = 30) -> List[str]:
    """Merge paragraf pendek (<min_words) dengan paragraf tetangganya."""
    if not paras:
        return paras
    merged = []
    for p in paras:
        if merged and len(merged[-1].split()) < min_words:
            merged[-1] = merged[-1] + ' ' + p
        else:
            merged.append(p)
    # Merge paragraf terakhir jika terlalu pendek
    if len(merged) > 1 and len(merged[-1].split()) < min_words:
        merged[-2] = merged[-2] + ' ' + merged[-1]
        merged.pop()
    return merged


def classify_paragraph(text: str) -> Dict:
    """Klasifikasi tipe paragraf: bullet, numbered_list, structured, heading, atau mixed."""
    lines  = [l.strip() for l in text.split("\n") if l.strip()]
    total  = max(len(lines), 1)
    n_bul  = sum(1 for l in lines if BULLET_RE.match(l))
    n_num  = sum(1 for l in lines if NUMBER_RE.match(l))
    n_comp = sum(1 for l in lines if COMPLETE_RE.search(l))

    if   n_bul / total > 0.5             : ptype = "bullet"
    elif n_num / total > 0.4             : ptype = "numbered_list"
    elif n_comp / total > 0.6            : ptype = "structured"
    elif len(lines) <= 2                 : ptype = "heading"
    else                                 : ptype = "mixed"

    return {
        "type"        : ptype,
        "has_bullet"  : n_bul > 0,
        "has_numbered": n_num > 0,
        "word_count"  : len(text.split()),
        "lines"       : lines,
    }


def reconstruct_numbered(text: str) -> str:
    """Numbered list → narasi dengan ordinal."""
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
    """Bullet list → kalimat dengan konjungsi."""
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
    """Dispatch rekonstruksi berdasarkan tipe paragraf."""
    ptype = info["type"]
    if ptype == "numbered_list":
        return reconstruct_numbered(text)
    elif ptype == "bullet":
        return reconstruct_bullets(text)
    elif ptype == "mixed":
        if info["has_numbered"]: return reconstruct_numbered(text)
        if info["has_bullet"]  : return reconstruct_bullets(text)
    return text


def restore_punctuation(text: str) -> str:
    if not text or not text.strip():
        return text

    # 1. Perbaiki spasi setelah tanda baca
    text = PUNCT_AFTER_RE.sub(r"\1 \2", text)
    # 2. Hapus spasi sebelum tanda baca
    text = PUNCT_BEFORE_RE.sub(r"\1", text)

    # 3. Gabungkan baris yang terputus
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

    # 4. Tambahkan titik di akhir paragraf jika perlu
    paras = []
    for p in text.split("\n\n"):
        p = p.strip()
        if p and p[-1] not in ".!?" and len(p.split()) > 5:
            p += "."
        paras.append(p)
    text = "\n\n".join(paras)

    # 5. Kapitalisasi setelah titik
    text = CAPITALIZE_RE.sub(
        lambda m: m.group(0)[:-1] + m.group(0)[-1].upper(), text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    """Estimasi token (1 kata ≈ 1.3 token untuk Bahasa Indonesia)."""
    return int(len(text.split()) * 1.3)


def chunk_text(text: str, max_tok: int = 450, overlap: int = 50, meta: Dict = None) -> List[Dict]:
    """
    Memecah teks menjadi chunks dengan overlap.
    Pemotongan di batas kalimat (tidak di tengah kalimat).
    max_tok=450 — sesuai notebook, aman untuk MAX_INPUT_LEN=1024
    """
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
            entry = {
                "chunk_id"  : cid,
                "text"      : body,
                "n_tokens"  : curr_tok,
                "n_sents"   : len(curr_sents),
                "word_count": len(body.split()),
            }
            if meta:
                entry.update(meta)
            chunks.append(entry)
            cid += 1

        # Hitung start berikutnya dengan overlap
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
    """Full pipeline dengan caching — skip recomputation pada Streamlit rerun."""
    cleaned = clean_text(raw_text)
    # Filter halaman non-konten (cover, daftar isi, etc.) jika teks terlalu pendek
    if not is_content_page(cleaned):
        return {"raw": raw_text, "cleaned": cleaned, "reconstructed": "", "restored": "", "chunks": []}
    # Split paragraf
    paras = [p.strip() for p in PARA_SPLIT_RE.split(cleaned) if p.strip()]
    
    # Filter non-edukatif (Tugas/Latihan/Soal) dengan state tracker
    filtered_paras = []
    in_task_block = False
    for p in paras:
        if not is_educational_content(p):
            in_task_block = True
            continue
            
        # Jika ini item lanjutan dari block tugas (dimulai angka/bullet), lewati
        if in_task_block and (p.startswith(('•', '-', '*')) or (len(p) > 1 and p[0].isdigit() and p[1] == '.')):
            continue
            
        # Jika paragraf normal, reset state dan ambil
        in_task_block = False
        filtered_paras.append(p)
        
    # Merge paragraf pendek agar chunk lebih bermakna
    paras = merge_short_paragraphs(filtered_paras, min_words=30)
    recon    = "\n\n".join(reconstruct_paragraph(p, classify_paragraph(p)) for p in paras)
    restored = restore_punctuation(recon)
    chunks   = chunk_text(restored)
    return {"raw": raw_text, "cleaned": cleaned, "reconstructed": recon, "restored": restored, "chunks": chunks}


# Kata-kata awal kalimat yang BURUK dijadikan jawaban pseudo
_BAD_ANSWER_STARTS = re.compile(
    r"^(bab|gambar|tabel|pertama|kedua|ketiga|keempat|kelima|keenam|"
    r"ketujuh|kedelapan|berikut|adalah|kemudian|selain|adapun|oleh)",
    re.IGNORECASE)
_DIGIT_START_RE = re.compile(r"^\d+")


def _answer_score(sent: str) -> float:
    """Skor kualitas kalimat sebagai pseudo-answer. Lebih tinggi = lebih baik."""
    words = sent.split()
    n = len(words)
    if n < 6:
        return -1
    if _BAD_ANSWER_STARTS.match(sent) or _DIGIT_START_RE.match(sent):
        return -1
    score = 0.0
    # Prefer kalimat yang mengandung kata benda / definisi
    if "adalah" in words or "merupakan" in words or "yaitu" in words:
        score += 3.0
    # Prefer kalimat medium-length (terlalu pendek kurang info, terlalu panjang noise)
    if 8 <= n <= 30:
        score += 2.0
    elif n > 30:
        score += 0.5
    # Prefer kalimat yang berakhir dengan titik (complete thought)
    if sent.rstrip()[-1] in ".!?":
        score += 1.0
    # Basis: word count (tiebreaker)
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
    best = max(scored, key=lambda x: x[1])
    if best[1] < 0:
        return max(sents, key=len)  # fallback: kalimat terpanjang
    return best[0]
