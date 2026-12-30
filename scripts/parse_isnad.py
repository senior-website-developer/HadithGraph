"""Arabic Hadith Sanad/Matn splitter and chronological Rawi chain extractor."""

from __future__ import annotations

import hashlib
import re
from typing import Any

TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL_RE = re.compile(r"\u0640+")

# Classical Arabic transmission connectors ordered roughly longest-first
TRANSMISSION_MARKERS = [
    r"حَدَّثَنَا",
    r"حدثنا",
    r"حَدَّثَنِي",
    r"حدثني",
    r"أَخْبَرَنَا",
    r"أخبرنا",
    r"اخبرنا",
    r"أَخْبَرَنِي",
    r"أخبرني",
    r"أَنْبَأَنَا",
    r"أنبأنا",
    r"سَمِعْتُ",
    r"سمعت",
    r"قَالَ",
    r"قال",
    r"أَنَّ",
    r"أن",
    r"عَنْ",
    r"عن",
]

# Phrases that typically mark the transition from the Isnad into the Matn
MATN_BOUNDARY_RE = re.compile(
    r"(?:قَالَ\s+(?:رَسُولُ\s+اللَّهِ|النَّبِيُّ|رَسُولُ\s+اللهِ|نَبِيُّ\s+اللَّهِ)"
    r"|(?:صَلَّى\s+اللَّهُ\s+عَلَيْهِ\s+وَسَلَّمَ|عَلَيْهِ\s+وَسَلَّمَ)\s*(?:قَالَ|يَقُولُ|:|ـ)?)"
)

ENGLISH_NARRATED_RE = re.compile(
    r"^\s*(?:Narrated|It was narrated (?:on the authority of|from|that)|"
    r"On the authority of)\s+([^:,\n]{3,90}?)(?:\s*\([^)]*\))?\s*[:\-]\s*(.+)$",
    flags=re.IGNORECASE | re.DOTALL,
)

# Normalized regex for splitting Sanad text at transmission markers
_MARKER_ALT = "|".join(
    sorted(
        {re.sub(r"[\u064B-\u065F\u0670]", "", m) for m in TRANSMISSION_MARKERS},
        key=len,
        reverse=True,
    )
)
# Also strip Alef variants & Hamza for matching unvocalized/vocalized text uniformly
def strip_tashkeel(text: str) -> str:
    """Remove Arabic diacritics and tatweel while keeping base letters."""
    text = TATWEEL_RE.sub("", text or "")
    return TASHKEEL_RE.sub("", text)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic letters (alef/ya/ta-marbuta) for reliable narrator matching."""
    cleaned = strip_tashkeel(text)
    cleaned = re.sub(r"[أإآٱ]", "ا", cleaned)
    cleaned = re.sub(r"ى", "ي", cleaned)
    cleaned = re.sub(r"ة", "ه", cleaned)
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def make_rawi_uid(name: str) -> str:
    """Create a deterministic Rawi node UID from a normalized Arabic or English name."""
    norm = normalize_arabic(name).lower()
    norm = re.sub(r"^(?:ابو|بن|ابن)\s+", "", norm) or norm
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:10]
    ascii_slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
    if ascii_slug:
        return f"rawi_{ascii_slug[:32]}_{digest[:6]}"
    return f"rawi_{digest}"


def split_sanad_matn(arabic_text: str, english_text: str = "") -> dict[str, str]:
    """Separate a Hadith into sanad_text and matn_text."""
    ar = (arabic_text or "").strip()
    en = (english_text or "").strip()

    sanad_ar = ""
    matn_ar = ar

    if ar:
        # Look for canonical Prophet (PBUH) / Messenger speech boundary
        plain = strip_tashkeel(ar)
        boundary_plain = re.search(
            r"(?:صلى الله عليه وسلم|عليه السلام|رسول الله|النبي)\s*(?:قال|يقول|انه قال|:)?\s*",
            plain,
        )
        # Map boundary position safely when diacritics are present by scanning tokens
        words_raw = ar.split()
        split_idx = None
        for idx in range(len(words_raw)):
            window = normalize_arabic(" ".join(words_raw[max(0, idx - 4) : idx + 1]))
            if any(
                phrase in window
                for phrase in (
                    "صلي الله عليه وسلم قال",
                    "صلي الله عليه وسلم يقول",
                    "صلي الله عليه وسلم ان",
                    "صلي الله عليه وسلم",
                )
            ):
                # Only split if this occurs in the first 75% of the hadith (avoid splitting quotes near the end)
                if idx < max(8, int(len(words_raw) * 0.75)):
                    split_idx = idx + 1
                    # Include trailing "قال" or "يقول" in the sanad boundary if immediately following
                    if split_idx < len(words_raw) and normalize_arabic(words_raw[split_idx]) in (
                        "قال",
                        "يقول",
                        "انه",
                        "ان",
                    ):
                        split_idx += 1
                    break

        if split_idx and split_idx < len(words_raw):
            sanad_ar = " ".join(words_raw[:split_idx]).strip(" ،؛:-")
            matn_ar = " ".join(words_raw[split_idx:]).strip(" ،؛:-")
        elif boundary_plain and boundary_plain.end() < len(plain) * 0.75:
            # Fallback if phrase appeared without spaces
            pass

    sanad_en = ""
    matn_en = en
    if en:
        m = ENGLISH_NARRATED_RE.match(en)
        if m:
            sanad_en = m.group(1).strip()
            matn_en = m.group(2).strip()

    return {
        "sanad_text": sanad_ar,
        "matn_text": matn_ar or ar,
        "english_narrator": sanad_en,
        "english_matn": matn_en or en,
    }


def _clean_narrator_fragment(fragment: str) -> str:
    text = re.sub(r"[«»\"'()\[\]{}،؛:\.!؟\-]+", " ", fragment)
    text = re.sub(r"\s+", " ", text).strip()
    # Drop trailing honorifics / speech verbs
    noise_prefixes = (
        "رضي الله عنه",
        "رضي الله عنها",
        "رضي الله عنهما",
        "رضي الله عنهم",
        "رحمه الله",
        "انه سمع",
        "انه قال",
        "ان رسول الله",
        "رسول الله",
        "صلى الله عليه وسلم",
        "صلي الله عليه وسلم",
        "عن النبي",
        "النبي",
    )
    norm = normalize_arabic(text)
    for noise in noise_prefixes:
        if norm.endswith(noise):
            # Trim matching word count from original vocalized string
            drop_words = len(noise.split())
            parts = text.split()
            if len(parts) > drop_words:
                text = " ".join(parts[:-drop_words]).strip()
                norm = normalize_arabic(text)
    return text.strip()


def extract_rawi_chain(sanad_text: str, english_narrator: str = "") -> list[dict[str, Any]]:
    """
    Extract an ordered list of narrators (earliest Sahabi -> latest transmitter)
    from an Arabic Sanad string (falling back to English narrator if no Arabic chain found).
    """
    chain_desc: list[str] = []
    if sanad_text and sanad_text.strip():
        # Split using normalized marker regex on word boundaries
        tokens = sanad_text.split()
        marker_set = {
            "حدثنا",
            "حدثني",
            "اخبرنا",
            "اخبرني",
            "انبانا",
            "سمعت",
            "عن",
            "قال",
            "يقول",
            "ان",
        }
        buf: list[str] = []
        for tok in tokens:
            norm_tok = normalize_arabic(tok)
            if norm_tok in marker_set or norm_tok.rstrip("و") in marker_set:
                if buf:
                    candidate = _clean_narrator_fragment(" ".join(buf))
                    if len(normalize_arabic(candidate)) >= 3:
                        chain_desc.append(candidate)
                    buf = []
                continue
            # Stop before Prophet (PBUH) attribution
            if norm_tok in ("صلي", "رسول", "النبي") and buf:
                candidate = _clean_narrator_fragment(" ".join(buf))
                if len(normalize_arabic(candidate)) >= 3:
                    chain_desc.append(candidate)
                buf = []
                break
            buf.append(tok)
        if buf:
            candidate = _clean_narrator_fragment(" ".join(buf))
            if len(normalize_arabic(candidate)) >= 3:
                chain_desc.append(candidate)

    # Filter non-person fragments (e.g. single prepositions or honorifics)
    filtered: list[str] = []
    seen_norm: set[str] = set()
    skip_exact = {
        "رضي الله عنه",
        "رضي الله عنها",
        "رسول الله",
        "النبي",
        "الله",
        "انه",
        "انها",
        "انهم",
        "قال",
        "يقول",
    }
    for name in chain_desc:
        norm = normalize_arabic(name)
        if not norm or norm in skip_exact or len(norm) < 4:
            continue
        if len(norm.split()) > 7:
            # Trim overly long fragments to likely person name
            name = " ".join(name.split()[:5])
            norm = normalize_arabic(name)
        if norm not in seen_norm:
            seen_norm.add(norm)
            filtered.append(name)

    if not filtered and english_narrator:
        cleaned_en = re.sub(r"\s*\([^)]*\)", "", english_narrator).strip(" :-,")
        if len(cleaned_en) >= 3:
            filtered = [cleaned_en]

    # Classical Arabic Sanad lists compiler's shaykh first -> Sahabi last;
    # reverse so chronological order matches Sahabi -> ... -> latest Rawi -> Hadith
    if sanad_text and len(filtered) > 1:
        chronological = list(reversed(filtered))
    else:
        chronological = filtered

    return [
        {
            "uid": make_rawi_uid(name),
            "name": name,
            "normalized_name": normalize_arabic(name),
        }
        for name in chronological
    ]
