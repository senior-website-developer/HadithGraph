import json
from collections import Counter
from pathlib import Path

CLEAN_DIR = Path(__file__).resolve().parent.parent / "hadith_clean"
IN_FILE = CLEAN_DIR / "hadith_unified.jsonl"
OUT_FILE = CLEAN_DIR / "hadith_parallel.jsonl"


def sort_key(record: dict) -> tuple:
  num = record.get("hadithnumber")
  try:
    return (record["book_key"], 0, float(num), str(num))
  except (TypeError, ValueError):
    return (record["book_key"], 1, 0.0, str(num))


def main() -> None:
  grouped: dict[str, dict] = {}
  lang_counts = Counter()

  with IN_FILE.open("r", encoding="utf-8") as f:
    for line in f:
      row = json.loads(line)
      book_key = row["book_key"]
      hadith_num = row["hadithnumber"]
      lang = row["language"] or row["edition"]
      hid = f"{book_key}:{hadith_num}"

      if hid not in grouped:
        grouped[hid] = {
            "id": hid,
            "book_key": book_key,
            "book_name": row.get("book_name") or book_key,
            "hadithnumber": hadith_num,
            "arabicnumber": row.get("arabicnumber"),
            "ref_book": row.get("ref_book"),
            "ref_hadith": row.get("ref_hadith"),
            "section_name": row.get("section_name") or "",
            "translations": {},
            "grades": [],
        }

      entry = grouped[hid]

      # Fill missing metadata; prefer English section_name when available
      if entry["arabicnumber"] is None and row.get("arabicnumber") is not None:
        entry["arabicnumber"] = row["arabicnumber"]
      if row.get("section_name") and (
          not entry["section_name"] or lang == "English"
      ):
        entry["section_name"] = row["section_name"]

      # Add translation text
      text = row.get("text", "").strip()
      if text:
        if lang not in entry["translations"]:
          lang_counts[lang] += 1
        entry["translations"][lang] = text

      # Deduplicate grades by (name, grade)
      existing_grades = {(g["name"], g["grade"]) for g in entry["grades"]}
      for g in row.get("grades") or []:
        name = (g.get("name") or "").strip()
        grade = (g.get("grade") or "").strip()
        if (name or grade) and (name, grade) not in existing_grades:
          entry["grades"].append({"name": name, "grade": grade})
          existing_grades.add((name, grade))

  records = sorted(grouped.values(), key=sort_key)

  with OUT_FILE.open("w", encoding="utf-8") as out:
    for rec in records:
      out.write(json.dumps(rec, ensure_ascii=False) + "\n")

  print(f"Unique hadiths written : {len(records)}")
  print(f"Output saved to        : {OUT_FILE.resolve()}")
  print("\nCoverage by language:")
  for lang, count in sorted(lang_counts.items()):
    print(f"  {lang:12} | {count}")


if __name__ == "__main__":
  main()