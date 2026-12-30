"""Jarh wa Ta'dil (narrator reliability) lookup and Neo4j Rawi enrichment."""

from __future__ import annotations

import json
from typing import Any

from neo4j import GraphDatabase

from config import DATASETS_DIR, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from parse_isnad import normalize_arabic

CUSTOM_BIO_FILE = DATASETS_DIR / "rawis_biographies.json"

# Curated historical profiles for canonical narrators (Ilm al-Rijal)
CURATED_RAWIS: list[dict[str, Any]] = [
    {
        "canonical_uid": "rawi_umar",
        "name": "Umar ibn al-Khattab",
        "arabic_name": "عمر بن الخطاب",
        "aliases": ["عمر", "عمر بن الخطاب", "umar", "umar bin al-khattab", "omar"],
        "kunya": "Abu Hafs",
        "tabaqah": "Sahabi",
        "death_year_ah": 23,
        "reliability": "Thiqah",
        "reliability_reason": "Senior Companion (Sahabi) and second Caliph; all Companions are universally deemed upright (Udool) by Sunni Hadith scholarship.",
    },
    {
        "canonical_uid": "rawi_abu_hurayrah",
        "name": "Abu Hurayrah",
        "arabic_name": "أبو هريرة",
        "aliases": ["ابو هريره", "أبو هريرة", "abu huraira", "abu hurayrah", "abu hurairah"],
        "kunya": "Abu Hurayrah",
        "tabaqah": "Sahabi",
        "death_year_ah": 59,
        "reliability": "Thiqah",
        "reliability_reason": "Companion (Sahabi) and the most prolific narrator of Hadith; dedicated his time to memorizing from the Prophet (PBUH).",
    },
    {
        "canonical_uid": "rawi_aishah",
        "name": "A'ishah bint Abi Bakr",
        "arabic_name": "عائشة",
        "aliases": ["عائشه", "عائشة أم المؤمنين", "aisha", "aishah", "a'ishah"],
        "kunya": "Umm Abdillah",
        "tabaqah": "Sahabi",
        "death_year_ah": 58,
        "reliability": "Thiqah",
        "reliability_reason": "Mother of the Believers (Sahabiyyah) and foremost jurist among the Companions, known for precise narration and critical verification.",
    },
    {
        "canonical_uid": "rawi_anas",
        "name": "Anas ibn Malik",
        "arabic_name": "أنس بن مالك",
        "aliases": ["انس", "انس بن مالك", "أنس", "anas", "anas bin malik"],
        "kunya": "Abu Hamzah",
        "tabaqah": "Sahabi",
        "death_year_ah": 93,
        "reliability": "Thiqah",
        "reliability_reason": "Companion (Sahabi) who served the Prophet (PBUH) for ten years in Madinah; major primary transmitter.",
    },
    {
        "canonical_uid": "rawi_ibn_umar",
        "name": "Abdullah ibn Umar",
        "arabic_name": "عبد الله بن عمر",
        "aliases": ["ابن عمر", "عبد الله بن عمر", "ibn umar", "abdullah bin umar"],
        "kunya": "Abu Abdur-Rahman",
        "tabaqah": "Sahabi",
        "death_year_ah": 73,
        "reliability": "Thiqah",
        "reliability_reason": "Companion (Sahabi) renowned for strict adherence to exact wording and Prophetic practice.",
    },
    {
        "canonical_uid": "rawi_ibn_abbas",
        "name": "Abdullah ibn Abbas",
        "arabic_name": "عبد الله بن عباس",
        "aliases": ["ابن عباس", "عبد الله بن عباس", "ibn abbas", "abdullah bin abbas"],
        "kunya": "Abu al-Abbas",
        "tabaqah": "Sahabi",
        "death_year_ah": 68,
        "reliability": "Thiqah",
        "reliability_reason": "Companion (Sahabi) and leading scholar of Quranic exegesis (Tafsir) and jurisprudence.",
    },
    {
        "canonical_uid": "rawi_jabir",
        "name": "Jabir ibn Abdullah",
        "arabic_name": "جابر بن عبد الله",
        "aliases": ["جابر", "جابر بن عبد الله", "jabir", "jabir bin abdullah"],
        "kunya": "Abu Abdillah",
        "tabaqah": "Sahabi",
        "death_year_ah": 78,
        "reliability": "Thiqah",
        "reliability_reason": "Madinan Companion (Sahabi) present at the pledge of Aqabah and numerous campaigns; major primary narrator.",
    },
    {
        "canonical_uid": "rawi_abu_said",
        "name": "Abu Sa'id al-Khudri",
        "arabic_name": "أبو سعيد الخدري",
        "aliases": ["ابو سعيد", "ابو سعيد الخدري", "abu said al-khudri", "abu sa'id"],
        "kunya": "Abu Sa'id",
        "tabaqah": "Sahabi",
        "death_year_ah": 74,
        "reliability": "Thiqah",
        "reliability_reason": "Medinan Ansari Companion (Sahabi) and jurist among the major Hadith transmitters.",
    },
    {
        "canonical_uid": "rawi_alqamah",
        "name": "Alqamah ibn Waqqas",
        "arabic_name": "علقمة بن وقاص الليثي",
        "aliases": ["علقمه", "علقمه بن وقاص", "علقمة بن وقاص", "alqamah", "alqamah ibn waqqas"],
        "kunya": "Abu Shibl",
        "tabaqah": "Tabi'i",
        "death_year_ah": 80,
        "reliability": "Thiqah",
        "reliability_reason": "Senior Madinan Tabi'i; unanimously graded Thiqah (trustworthy) by Ibn Ma'in, al-Nasa'i, and Ibn Hajar.",
    },
    {
        "canonical_uid": "rawi_muhammad_ibrahim",
        "name": "Muhammad ibn Ibrahim al-Taymi",
        "arabic_name": "محمد بن إبراهيم التيمي",
        "aliases": ["محمد بن ابراهيم", "محمد بن ابراهيم التيمي", "muhammad ibn ibrahim"],
        "kunya": "Abu Abdullah",
        "tabaqah": "Tabi'i",
        "death_year_ah": 120,
        "reliability": "Thiqah",
        "reliability_reason": "Graded Thiqah (trustworthy) by Ahmad ibn Hanbal, Yahya ibn Ma'in, and Abu Hatim al-Razi.",
    },
    {
        "canonical_uid": "rawi_yahya_said",
        "name": "Yahya ibn Sa'id al-Ansari",
        "arabic_name": "يحيى بن سعيد الأنصاري",
        "aliases": ["يحيي بن سعيد", "يحيى بن سعيد الانصاري", "yahya ibn sa'id"],
        "kunya": "Abu Sa'id",
        "tabaqah": "Atba' al-Tabi'in",
        "death_year_ah": 143,
        "reliability": "Thiqah",
        "reliability_reason": "Thiqah Thabt (firmly trustworthy judge and Hafiz of Madinah); cornerstone narrator of Sahihayn.",
    },
    {
        "canonical_uid": "rawi_sufyan",
        "name": "Sufyan ibn Uyaynah",
        "arabic_name": "سفيان بن عيينة",
        "aliases": ["سفيان", "سفيان بن عيينه", "sufyan ibn uyaynah"],
        "kunya": "Abu Muhammad",
        "tabaqah": "Muhaddith",
        "death_year_ah": 198,
        "reliability": "Thiqah",
        "reliability_reason": "Imam, Hafiz, and Hujjah in Makkan Hadith transmission; Ibn Hajar describes him as Thiqah Hafiz Faqih Imam.",
    },
    {
        "canonical_uid": "rawi_humaydi",
        "name": "Abdullah ibn al-Zubayr al-Humaydi",
        "arabic_name": "الحميدي عبد الله بن الزبير",
        "aliases": ["الحميدي", "عبد الله بن الزبير الحميدي", "al-humaydi"],
        "kunya": "Abu Bakr",
        "tabaqah": "Shaykh al-Bukhari",
        "death_year_ah": 219,
        "reliability": "Thiqah",
        "reliability_reason": "Primary teacher of Imam al-Bukhari and senior student of Sufyan ibn Uyaynah; graded Thiqah Hafiz Faqih.",
    },
    {
        "canonical_uid": "rawi_zuhri",
        "name": "Ibn Shihab al-Zuhri",
        "arabic_name": "ابن شهاب الزهري",
        "aliases": ["الزهري", "ابن شهاب", "محمد بن مسلم بن شهاب", "al-zuhri", "zuhri"],
        "kunya": "Abu Bakr",
        "tabaqah": "Tabi'i",
        "death_year_ah": 124,
        "reliability": "Thiqah",
        "reliability_reason": "Master Hafiz and pioneer compiler of Hadith; unanimously celebrated as Thiqah Faqih Mutqin.",
    },
    {
        "canonical_uid": "rawi_malik",
        "name": "Malik ibn Anas",
        "arabic_name": "مالك بن أنس",
        "aliases": ["مالك", "مالك بن انس", "الامام مالك", "malik", "imam malik"],
        "kunya": "Abu Abdullah",
        "tabaqah": "Atba' al-Tabi'in",
        "death_year_ah": 179,
        "reliability": "Thiqah",
        "reliability_reason": "Imam Dar al-Hijrah and author of al-Muwatta; regarded by al-Bukhari and all critics as the gold-standard Thiqah chain.",
    },
    {
        "canonical_uid": "rawi_nafi",
        "name": "Nafi' Mawla Ibn Umar",
        "arabic_name": "نافع مولى ابن عمر",
        "aliases": ["نافع", "نافع مولي ابن عمر", "nafi", "nafi'"],
        "kunya": "Abu Abdullah",
        "tabaqah": "Tabi'i",
        "death_year_ah": 117,
        "reliability": "Thiqah",
        "reliability_reason": "Freedman and closest student of Abdullah ibn Umar; Malik -> Nafi' -> Ibn Umar is famed as the Golden Chain.",
    },
    {
        "canonical_uid": "rawi_hisham_urwah",
        "name": "Hisham ibn Urwah",
        "arabic_name": "هشام بن عروة",
        "aliases": ["هشام بن عروه", "هشام بن عروة", "hisham ibn urwah"],
        "kunya": "Abu al-Mundhir",
        "tabaqah": "Tabi'i",
        "death_year_ah": 146,
        "reliability": "Thiqah",
        "reliability_reason": "Thiqah Faqih; major transmitter from his father Urwah ibn al-Zubayr and A'ishah (RA).",
    },
    {
        "canonical_uid": "rawi_urwah",
        "name": "Urwah ibn al-Zubayr",
        "arabic_name": "عروة بن الزبير",
        "aliases": ["عروه", "عروه بن الزبير", "عروة بن الزبير", "urwah"],
        "kunya": "Abu Abdullah",
        "tabaqah": "Tabi'i",
        "death_year_ah": 94,
        "reliability": "Thiqah",
        "reliability_reason": "One of the Seven Jurists of Madinah and leading nephew-student of A'ishah (RA); unanimously Thiqah.",
    },
    {
        "canonical_uid": "rawi_shubah",
        "name": "Shu'bah ibn al-Hajjaj",
        "arabic_name": "شعبة بن الحجاج",
        "aliases": ["شعبه", "شعبة", "شعبه بن الحجاج", "shu'bah"],
        "kunya": "Abu Bistam",
        "tabaqah": "Atba' al-Tabi'in",
        "death_year_ah": 160,
        "reliability": "Thiqah",
        "reliability_reason": "Amir al-Mu'minin fil-Hadith in Basrah and pioneer of Jarh wa Ta'dil criticism; strictly avoided weak chains.",
    },
    {
        "canonical_uid": "rawi_amash",
        "name": "Sulayman ibn Mihran al-A'mash",
        "arabic_name": "الأعمش سليمان بن مهران",
        "aliases": ["الاعمش", "الأعمش", "سليمان الاعمش", "al-a'mash"],
        "kunya": "Abu Muhammad",
        "tabaqah": "Tabi'i",
        "death_year_ah": 148,
        "reliability": "Thiqah",
        "reliability_reason": "Major Kufan Hafiz graded Thiqah (trustworthy), though critics verify direct audition (sama') when he uses 'an.",
    },
    {
        "canonical_uid": "rawi_qatadah",
        "name": "Qatadah ibn Di'amah",
        "arabic_name": "قتادة بن دعامة السدوسي",
        "aliases": ["قتاده", "قتادة", "قتاده بن دعامه", "qatadah"],
        "kunya": "Abu al-Khattab",
        "tabaqah": "Tabi'i",
        "death_year_ah": 117,
        "reliability": "Thiqah",
        "reliability_reason": "Renowned Basran Hafiz and exegete with extraordinary memory; graded Thiqah Thabt.",
    },
]


def _build_alias_index() -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    records = list(CURATED_RAWIS)
    if CUSTOM_BIO_FILE.exists():
        try:
            extra = json.loads(CUSTOM_BIO_FILE.read_text(encoding="utf-8"))
            if isinstance(extra, list):
                records.extend(extra)
        except Exception:
            pass

    for entry in records:
        candidates = [
            entry.get("name", ""),
            entry.get("arabic_name", ""),
            *entry.get("aliases", []),
        ]
        for alias in candidates:
            norm = normalize_arabic(str(alias)).lower()
            if norm:
                index[norm] = entry
    return index


_ALIAS_INDEX = _build_alias_index()


def lookup_rawi_profile(name: str) -> dict[str, Any] | None:
    """Match a narrator name (Arabic or English) against curated/custom Jarh wa Ta'dil data."""
    norm = normalize_arabic(name).lower()
    if not norm:
        return None
    if norm in _ALIAS_INDEX:
        return _ALIAS_INDEX[norm]

    # Partial match for honorific-prefixed or longer patronymic names (e.g. 'عمر بن الخطاب رضي الله عنه')
    for alias_key, profile in _ALIAS_INDEX.items():
        if len(alias_key) >= 5 and (norm.startswith(alias_key + " ") or alias_key in norm):
            return profile
    return None


def enrich_all_neo4j_rawis(
    uri: str = NEO4J_URI,
    user: str = NEO4J_USER,
    password: str = NEO4J_PASSWORD,
) -> dict[str, int]:
    """Scan existing :Rawi nodes in Neo4j and enrich matching ones with biographical grades."""
    updated = 0
    total = 0

    with GraphDatabase.driver(uri, auth=(user, password), connection_timeout=5.0) as driver:
        with driver.session() as session:
            rows = list(session.run("MATCH (r:Rawi) RETURN r.uid AS uid, r.name AS name"))
            total = len(rows)
            for row in rows:
                profile = lookup_rawi_profile(row["name"] or "")
                if not profile:
                    continue
                session.run(
                    """
                    MATCH (r:Rawi {uid: $uid})
                    SET r.arabic_name = coalesce(r.arabic_name, $arabic_name),
                        r.kunya = coalesce(r.kunya, $kunya),
                        r.tabaqah = coalesce(r.tabaqah, $tabaqah),
                        r.rank = coalesce(r.rank, $tabaqah),
                        r.death_year_ah = coalesce(r.death_year_ah, $death_year_ah),
                        r.reliability = coalesce(r.reliability, $reliability),
                        r.reliability_reason = coalesce(r.reliability_reason, $reliability_reason)
                    """,
                    uid=row["uid"],
                    arabic_name=profile.get("arabic_name", ""),
                    kunya=profile.get("kunya", ""),
                    tabaqah=profile.get("tabaqah", ""),
                    death_year_ah=profile.get("death_year_ah"),
                    reliability=profile.get("reliability", "Unknown"),
                    reliability_reason=profile.get("reliability_reason", ""),
                )
                updated += 1

    return {"total_rawis": total, "enriched": updated}


if __name__ == "__main__":
    summary = enrich_all_neo4j_rawis()
    print(f"Enriched {summary['enriched']} of {summary['total_rawis']} Rawi nodes in Neo4j.")
