import json
from pathlib import Path

CLEAN_DIR = Path("hadith_clean")
EDITIONS_DIR = CLEAN_DIR / "editions"
EDITIONS_INDEX = CLEAN_DIR / "editions.json"
OUT_FILE = CLEAN_DIR / "hadith_unified.jsonl"


def main() -> None:
  meta_index = json.loads(EDITIONS_INDEX.read_text(encoding="utf-8"))

  # Map edition filename stem (e.g. "eng-bukhari") -> book_key & language
  edition_map = {}
  for book_key, book_info in meta_index.items():
    for item in book_info.get("collection", []):
      edition_map[item["name"]] = {
          "book_key": book_key,
          "book_name": book_info.get("name", book_key),
          "language": item.get("language", ""),
      }

  files = sorted(EDITIONS_DIR.glob("*.json"))
  written = 0
  skipped_empty = 0
  unmapped = []

  with OUT_FILE.open("w", encoding="utf-8") as out:
    for f in files:
      if f.name.startswith("ara-") and f.name.endswith("1.json"):
        continue
      stem = f.stem
      info = edition_map.get(stem)
      if not info:
        unmapped.append(stem)
        info = {"book_key": stem, "book_name": stem, "language": ""}

      data = json.loads(f.read_text(encoding="utf-8"))
      sections = data.get("metadata", {}).get("sections", {})

      for h in data.get("hadiths", []):
        text = (h.get("text") or "").strip()
        if not text:
          skipped_empty += 1
          continue

        ref = h.get("reference") or {}
        book_num = str(ref.get("book", ""))

        record = {
            "edition": stem,
            "book_key": info["book_key"],
            "book_name": info["book_name"],
            "language": info["language"],
            "hadithnumber": h.get("hadithnumber"),
            "arabicnumber": h.get("arabicnumber"),
            "ref_book": ref.get("book"),
            "ref_hadith": ref.get("hadith"),
            "section_name": sections.get(book_num, ""),
            "text": text,
            "grades": h.get("grades") or [],
        }
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1

  print(f"Files processed : {len(files)}")
  print(f"Hadiths written : {written}")
  print(f"Blank skipped   : {skipped_empty}")
  if unmapped:
    print(f"Unmapped files  : {unmapped}")
  print(f"Output saved to : {OUT_FILE.resolve()}")


if __name__ == "__main__":
  main()