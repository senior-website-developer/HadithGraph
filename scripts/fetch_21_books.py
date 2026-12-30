import argparse
import json
import os
import time
from pathlib import Path

import requests

BASE_URL = "https://sunnahsource.org/islamicapis/api/v1/hadith.php"
OUT_DIR = Path(r"D:\HadithGraph\datasets\sunnahsource")
CATALOG_FILE = OUT_DIR / "live_catalog.json"

API_KEY = os.environ.get("SUNNAHSOURCE_API_KEY", "").strip()
if not API_KEY:
    raise SystemExit("Set $env:SUNNAHSOURCE_API_KEY first.")

HEADERS = {"X-API-Key": API_KEY, "Accept": "application/json"}


def load_catalog():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CATALOG_FILE.exists():
        r = requests.get(BASE_URL, params={"lang": "en"}, headers=HEADERS, timeout=30)
        r.raise_for_status()
        CATALOG_FILE.write_text(r.text, encoding="utf-8")
    data = json.loads(CATALOG_FILE.read_text(encoding="utf-8-sig"))
    return data["data"]["books"]


def count_for_lang(book_entry: dict, lang: str) -> int:
    if lang == "en":
        return int(book_entry.get("english_count") or 0)
    if lang == "ur":
        return int(book_entry.get("urdu_count") or 0)
    return int(book_entry.get("count") or 0)


def download(books, langs, only_book, start, limit, delay):
    for b in books:
        slug = b["book"]
        if only_book and slug != only_book:
            continue

        for lang in langs:
            total = count_for_lang(b, lang)
            end = min(total, start + limit - 1) if (total and limit) else (start + limit - 1 if limit else total)
            if not end:
                print(f"[SKIP] {slug}/{lang}: count is 0")
                continue

            book_dir = OUT_DIR / "hadith" / slug / lang
            book_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {slug} ({lang}) #{start}..#{end} ===")

            misses = 0
            for num in range(start, end + 1):
                dest = book_dir / f"{num:05d}.json"
                if dest.exists():
                    continue

                attempts = 0
                while attempts < 5:
                    try:
                        r = requests.get(
                            BASE_URL,
                            params={"lang": lang, "book": slug, "number": num},
                            headers=HEADERS,
                            timeout=30,
                        )
                        if r.status_code == 200:
                            dest.write_text(
                                json.dumps(r.json(), ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                            misses = 0
                            if num % 25 == 0 or num == start or num == end:
                                print(f"  [OK] {slug}/{lang}/{num:05d}.json")
                            break
                        elif r.status_code == 429:
                            attempts += 1
                            wait = int(r.headers.get("Retry-After") or 60)
                            print(f"  [429] {slug}/{lang} #{num} — waiting {wait}s (retry {attempts}/5)")
                            time.sleep(wait)
                        elif r.status_code in (401, 403):
                            print(f"  [{r.status_code}] Stopped {slug}/{lang}: access denied.")
                            return
                        else:
                            misses += 1
                            print(f"  [{r.status_code}] {slug}/{lang} #{num}")
                            if misses >= 10:
                                print(f"  Stopping {slug}/{lang} after 10 consecutive non-200 responses.")
                                return
                            break
                    except Exception as e:
                        attempts += 1
                        print(f"  [ERR] {slug}/{lang} #{num}: {e}")
                        time.sleep(5)
                if delay:
                    time.sleep(delay)
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", default="en,ur")
    p.add_argument("--book", default="", help="Single slug (empty = all live catalog books)")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="0 = full collection count")
    p.add_argument("--delay", type=float, default=0.15)
    args = p.parse_args()

    books = load_catalog()
    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    download(books, langs, args.book.strip(), args.start, args.limit, args.delay)


if __name__ == "__main__":
    main()