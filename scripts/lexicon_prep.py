"""Phase 2 foundation: Arabic root, grammar tag, and multi-meaning lexical lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

from config import DATASETS_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from parse_isnad import normalize_arabic

LEXICON_PATH = DATASETS_DIR / "lexicon_seed.json"

SEED_LEXICON: list[dict[str, Any]] = [
    {
        "word": "الاعمال",
        "root": "ع-م-ل",
        "pos": "Noun (plural of عمل)",
        "grammar": "Subject (مبتدأ) in bukhari_1; plural of action/deed",
        "english_meanings": ["actions", "deeds", "works", "conduct"],
        "urdu_meanings": ["اعمال", "کام", "کردار", "افعال"],
        "note": "Covers physical actions, speech, and inner acts of the heart.",
    },
    {
        "word": "بالنيات",
        "root": "ن-و-ي",
        "pos": "Preposition + Noun (plural of نية)",
        "grammar": "بـ (cause/measure) + النيات (intentions)",
        "english_meanings": ["by intentions", "according to aims", "based on resolve"],
        "urdu_meanings": ["نیتوں پر", "ارادوں کے مطابق", "دل کے قصد سے"],
        "note": "Niyyah means conscious heart resolve, not merely spoken words.",
    },
    {
        "word": "نية",
        "root": "ن-و-ي",
        "pos": "Noun (singular)",
        "grammar": "Masdar / verbal noun indicating inner aim",
        "english_meanings": ["intention", "purpose", "resolve", "aim"],
        "urdu_meanings": ["نیت", "ارادہ", "قصد", "مقصد"],
        "note": "Distinguishes habitual acts from worship.",
    },
    {
        "word": "شمس",
        "root": "ش-م-س",
        "pos": "Noun (feminine)",
        "grammar": "Concrete / metaphorical noun",
        "english_meanings": ["sun", "solar light", "radiance", "clarity"],
        "urdu_meanings": ["سورج", "آفتاب", "دھوپ", "چمک (مجازی)"],
        "note": "Example where literal and contextual synonyms help select exact tone.",
    },
    {
        "word": "قلب",
        "root": "ق-ل-ب",
        "pos": "Noun",
        "grammar": "Derived from turning/revolving",
        "english_meanings": ["heart", "mind", "inner core", "spiritual center"],
        "urdu_meanings": ["دل", "قلب", "باطن", "سمجھ بوجھ کا مرکز"],
        "note": "In Hadith, qalb often combines intellect, emotion, and moral intent.",
    },
    {
        "word": "مضغة",
        "root": "م-ض-غ",
        "pos": "Noun",
        "grammar": "Literally a chewable morsel-sized piece",
        "english_meanings": ["morsel of flesh", "small lump", "bit"],
        "urdu_meanings": ["گوشت کا لوتھڑا", "چھوٹا ٹکڑا", "بوٹی"],
        "note": "No single modern Urdu noun captures 'chew-sized lump', so descriptive candidates are shown.",
    },
    {
        "word": "علم",
        "root": "ع-ل-م",
        "pos": "Noun / Masdar",
        "grammar": "Verbal noun",
        "english_meanings": ["knowledge", "sacred learning", "certainty", "insight"],
        "urdu_meanings": ["علم", "معرفت", "آگہی", "سمجھ"],
        "note": "Refers especially to revealed and beneficial understanding.",
    },
    {
        "word": "ايمان",
        "root": "أ-م-ن",
        "pos": "Masdar (Form IV)",
        "grammar": "Verbal noun of آمن (to believe / feel secure)",
        "english_meanings": ["faith", "conviction", "trust", "belief"],
        "urdu_meanings": ["ایمان", "یقین", "اعتقاد", "بھروسہ"],
        "note": "Carries both inner conviction and outer commitment.",
    },
    {
        "word": "اخلاص",
        "root": "خ-ل-ص",
        "pos": "Masdar (Form IV)",
        "grammar": "Verbal noun meaning purification from mixture",
        "english_meanings": ["sincerity", "pure devotion", "unmixed loyalty"],
        "urdu_meanings": ["اخلاص", "خالص نیت", "بے لوث بندگی"],
        "note": "Literally purifying gold or milk of impurities.",
    },
    {
        "word": "حدثنا",
        "root": "ح-د-ث",
        "pos": "Verb + Pronoun (Form II)",
        "grammar": "Isnad technical marker: he narrated directly to us",
        "english_meanings": ["narrated to us", "related directly to us"],
        "urdu_meanings": ["ہم سے بیان کیا", "ہمیں براہِ راست حدیث سنائی"],
        "note": "Indicates direct face-to-face hearing (sama') from teacher to student.",
    },
    {
        "word": "اخبرنا",
        "root": "خ-ب-ر",
        "pos": "Verb + Pronoun (Form IV)",
        "grammar": "Isnad technical marker: he informed us / read to us",
        "english_meanings": ["informed us", "reported to us"],
        "urdu_meanings": ["ہمیں خبر دی", "ہمارے سامنے پڑھا یا سنایا"],
        "note": "Often indicates qira'ah (student reading back to the shaykh).",
    },
    {
        "word": "رحمة",
        "root": "ر-ح-م",
        "pos": "Noun / Masdar",
        "grammar": "Related to womb (رحم) — nurturing care",
        "english_meanings": ["mercy", "compassion", "loving-kindness", "grace"],
        "urdu_meanings": ["رحمت", "مہربانی", "شفقت", "کرم"],
        "note": "Deeper than simple pity; implies active nurturing and care.",
    },
    {
        "word": "تقوى",
        "root": "و-ق-ي",
        "pos": "Noun / Masdar",
        "grammar": "Protecting oneself spiritually",
        "english_meanings": ["God-consciousness", "mindfulness", "piety", "moral shield"],
        "urdu_meanings": ["تقویٰ", "پرہیزگاری", "خدا ترسی", "بچاؤ"],
        "note": "No single English word covers 'protective awareness of Allah'.",
    },
]


def ensure_lexicon_file() -> Path:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    if not LEXICON_PATH.exists():
        LEXICON_PATH.write_text(
            json.dumps(SEED_LEXICON, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return LEXICON_PATH


def _load_lexicon_map() -> dict[str, dict[str, Any]]:
    ensure_lexicon_file()
    entries = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    mapping: dict[str, dict[str, Any]] = {}
    for entry in entries:
        key = normalize_arabic(entry.get("word", ""))
        if key:
            mapping[key] = entry
    return mapping


_LEXICON_MAP = _load_lexicon_map()


def lookup_word_meanings(word: str) -> dict[str, Any]:
    """Look up candidate English/Urdu meanings, Arabic root, and grammar note for a word."""
    norm = normalize_arabic(word)
    candidates = [norm]
    # Strip common Arabic prefixes (و, ف, ب, ل, ال) to match base nouns/verbs
    stripped = norm
    for prefix in ("و", "ف", "ب", "ك", "ل"):
        if stripped.startswith(prefix) and len(stripped) > 3:
            candidates.append(stripped[1:])
    for cand in list(candidates):
        if cand.startswith("ال") and len(cand) > 4:
            candidates.append(cand[2:])

    for cand in candidates:
        if cand in _LEXICON_MAP:
            return {"found": True, "query": word, "normalized": norm, **_LEXICON_MAP[cand]}

    return {
        "found": False,
        "query": word,
        "normalized": norm,
        "root": "",
        "pos": "",
        "grammar": "",
        "english_meanings": [],
        "urdu_meanings": [],
        "note": "Word not yet in local lexicon seed; Phase 2 will add full Arabic morphological dictionary + GPU candidate ranking.",
    }


def seed_lexicon_to_neo4j(
    uri: str = NEO4J_URI,
    user: str = NEO4J_USER,
    password: str = NEO4J_PASSWORD,
) -> dict[str, int]:
    """Persist seed :Root and :Lexeme nodes into Neo4j for Phase 2 lexical exploration."""
    ensure_lexicon_file()
    entries = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    with GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5.0) as driver:
        with driver.session() as session:
            session.run(
                """
                UNWIND $rows AS row
                MERGE (rt:Root {letters: row.root})
                MERGE (lx:Lexeme {word: row.word})
                SET lx.pos = row.pos,
                    lx.grammar = row.grammar,
                    lx.english_meanings = row.english_meanings,
                    lx.urdu_meanings = row.urdu_meanings,
                    lx.note = row.note
                MERGE (lx)-[:HAS_ROOT]->(rt)
                """,
                rows=entries,
            )
    return {"lexemes": len(entries)}


if __name__ == "__main__":
    path = ensure_lexicon_file()
    print(f"Lexicon seed ready at {path} ({len(SEED_LEXICON)} entries).")
