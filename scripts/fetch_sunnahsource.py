import argparse
import json
import os
import time
from pathlib import Path

import requests

BASE_URL = "https://sunnahsource.org/islamicapis/api/v1"
API_KEY = os.environ.get("SUNNAHSOURCE_API_KEY", "").strip()
OUT_DIR = Path(r"D:\HadithGraph\datasets\sunnahsource")

if not API_KEY:
    raise SystemExit("Set SUNNAHSOURCE_API_KEY first.")

HEADERS = {
    "X-API-Key": API_KEY,
    "Accept": "application/json",
}

STATIC_ENDPOINTS = {
    "topics": ("topics.php", {"lang": "en"}),
    "duas": ("duas.php", {"lang": "en"}),
    "anbiya": ("anbiya.php", {"lang": "en"}),
    "sahaba": ("sahaba.php", {"lang": "en"}),
    "azwaj": ("azwaj.php", {"lang": "en"}),
    "allah_names": ("allah-names.php", {"lang": "en"}),
    "baby_names": ("baby-names.php", {"lang": "en"}),
    "kalimas": ("kalimas.php", {"lang": "en"}),
}

SAMPLE_ENDPOINTS = {
    "hadith_bukhari_1": ("hadith.php", {"lang": "en", "book": "bukhari", "number": 1}),
    "quran_surah_1": ("quran.php", {"lang": "en", "surah": 1}),
    "tafseer_ibn_kathir_1": (
        "tafseer.php",
        {"lang": "en", "source": "en-tafisr-ibn-kathir", "surah": 1},
    ),
    "wbw_surah_1": ("wbw.php", {"lang": "en", "surah": 1}),
    "seerat_chapter_1": ("seerat.php", {"lang": "en", "chapter": 1}),
    "prayer_times_makkah": (
        "prayer-times.php",
        {"lang": "en", "city": "Makkah", "country": "Saudi Arabia"},
    ),
}


def fetch_and_save(endpoint: str, params: dict, dest: Path, delay: float = 0.25):
    if dest.exists():
        print(f"[SKIP] {dest.name} already exists")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE_URL}/{endpoint}"
    try:
        res = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if res.status_code != 200:
            print(f"[{res.status_code}] {endpoint} {params} -> {res.text[:200]}")
            return False
        data = res.json()
        dest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] Saved {dest}")
        if delay:
            time.sleep(delay)
        return True
    except Exception as e:
        print(f"[ERR] {endpoint} {params}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Fetch SunnahSource datasets locally")
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Fetch sample responses for parameterized endpoints + all static lists",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Fetch all 8 static endpoints (topics, duas, anbiya, sahaba, azwaj, names, kalimas)",
    )
    parser.add_argument(
        "--quran",
        action="store_true",
        help="Fetch all 114 surahs for quran, wbw, and tafseer (en-tafisr-ibn-kathir)",
    )
    parser.add_argument(
        "--hadith-book",
        type=str,
        help="Fetch sequential hadiths for a book slug (e.g. bukhari)",
    )
    parser.add_argument("--start", type=int, default=1, help="Start hadith number")
    parser.add_argument("--end", type=int, default=50, help="End hadith number (inclusive)")
    parser.add_argument("--delay", type=float, default=0.25, help="Delay between requests in seconds")
    args = parser.parse_args()

    if not any([args.samples, args.static, args.quran, args.hadith_book]):
        args.samples = True

    if args.static or args.samples:
        for name, (ep, params) in STATIC_ENDPOINTS.items():
            fetch_and_save(ep, params, OUT_DIR / f"{name}.json", delay=args.delay)

    if args.samples:
        for name, (ep, params) in SAMPLE_ENDPOINTS.items():
            fetch_and_save(ep, params, OUT_DIR / "samples" / f"{name}.json", delay=args.delay)

    if args.quran:
        for surah in range(1, 115):
            fetch_and_save(
                "quran.php",
                {"lang": "en", "surah": surah},
                OUT_DIR / "quran_en" / f"surah_{surah:03d}.json",
                delay=args.delay,
            )
            fetch_and_save(
                "wbw.php",
                {"lang": "en", "surah": surah},
                OUT_DIR / "wbw_en" / f"surah_{surah:03d}.json",
                delay=args.delay,
            )
            fetch_and_save(
                "tafseer.php",
                {"lang": "en", "source": "en-tafisr-ibn-kathir", "surah": surah},
                OUT_DIR / "tafseer_ibn_kathir_en" / f"surah_{surah:03d}.json",
                delay=args.delay,
            )

    if args.hadith_book:
        book = args.hadith_book.strip()
        for num in range(args.start, args.end + 1):
            ok = fetch_and_save(
                "hadith.php",
                {"lang": "en", "book": book, "number": num},
                OUT_DIR / "hadith" / book / f"{num:05d}.json",
                delay=args.delay,
            )
            if not ok:
                print(f"Stopping {book} at #{num} (check if end of book or rate limit).")
                break


if __name__ == "__main__":
    main()