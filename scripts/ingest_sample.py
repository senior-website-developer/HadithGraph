from config import neo4j_driver

sample_data = {
    "book": "Sahih al-Bukhari",
    "hadith_uid": "bukhari_1",
    "hadith_number": 1,
    "arabic_text": "إِنَّمَا الأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى",
    "english_text": "Actions are judged by intentions, and every person will get the reward according to what they intended.",
    "urdu_text": "اعمال کا دارومدار نیتوں پر ہے اور ہر شخص کو وہی ملے گا جس کی اس نے نیت کی۔",
    "grade": "Sahih",
    "topics": ["Intention (Niyyah)", "Sincerity (Ikhlas)"],
    "related_ayah": {
        "uid": "quran_98_5",
        "surah": 98,
        "ayah": 5,
        "arabic": "وَمَا أُمِرُوا إِلَّا لِيَعْبُدُوا اللَّهَ مُخْلِصِينَ لَهُ الدِّينَ"
    },
    "isnad": [
        {"uid": "rawi_umar", "name": "Umar ibn al-Khattab", "kunya": "Abu Hafs", "tribe": "Quraysh", "father": "Al-Khattab", "rank": "Sahabi", "reliability": "Thiqah"},
        {"uid": "rawi_alqamah", "name": "Alqamah ibn Waqqas", "kunya": "Abu Shibl", "tribe": "Layth", "father": "Waqqas", "rank": "Tabi'i", "reliability": "Thiqah"},
        {"uid": "rawi_muhammad_ibrahim", "name": "Muhammad ibn Ibrahim", "kunya": "Abu Abdullah", "tribe": "Taym", "father": "Ibrahim", "rank": "Tabi'i", "reliability": "Thiqah"},
        {"uid": "rawi_yahya_said", "name": "Yahya ibn Sa'id al-Ansari", "kunya": "Abu Sa'id", "tribe": "Ansar", "father": "Sa'id", "rank": "Atba' al-Tabi'in", "reliability": "Thiqah"},
        {"uid": "rawi_sufyan", "name": "Sufyan ibn Uyaynah", "kunya": "Abu Muhammad", "tribe": "Hilal", "father": "Uyaynah", "rank": "Muhaddith", "reliability": "Thiqah"},
        {"uid": "rawi_humaydi", "name": "Abdullah ibn al-Zubayr al-Humaydi", "kunya": "Abu Bakr", "tribe": "Quraysh", "father": "Al-Zubayr", "rank": "Shaykh al-Bukhari", "reliability": "Thiqah"}
    ]
}

def ingest_hadith(tx, data):
    tx.run("""
        MERGE (b:Book {title: $book})
        MERGE (h:Hadith {uid: $hadith_uid})
        SET h.number = $hadith_number,
            h.arabic_text = $arabic_text,
            h.english_text = $english_text,
            h.urdu_text = $urdu_text,
            h.grade = $grade
        MERGE (h)-[:RECORDED_IN]->(b)
        
        MERGE (a:Ayah {uid: $ayah.uid})
        SET a.surah = $ayah.surah, a.ayah = $ayah.ayah, a.arabic_text = $ayah.arabic
        MERGE (h)-[:EXPLAINS]->(a)
    """, book=data["book"], hadith_uid=data["hadith_uid"], hadith_number=data["hadith_number"],
         arabic_text=data["arabic_text"], english_text=data["english_text"],
         urdu_text=data["urdu_text"], grade=data["grade"], ayah=data["related_ayah"])

    for topic in data["topics"]:
        tx.run("""
            MATCH (h:Hadith {uid: $hadith_uid})
            MERGE (t:Topic {name: $topic})
            MERGE (h)-[:HAS_TOPIC]->(t)
        """, hadith_uid=data["hadith_uid"], topic=topic)

    chain = data["isnad"]
    for i, rawi in enumerate(chain):
        tx.run("""
            MERGE (r:Rawi {uid: $uid})
            SET r.name = $name, r.kunya = $kunya, r.tribe = $tribe,
                r.father = $father, r.rank = $rank, r.reliability = $reliability
        """, **rawi)
        
        if i > 0:
            prev_uid = chain[i - 1]["uid"]
            tx.run("""
                MATCH (r1:Rawi {uid: $prev_uid}), (r2:Rawi {uid: $curr_uid})
                MERGE (r1)-[:NARRATED_TO]->(r2)
            """, prev_uid=prev_uid, curr_uid=rawi["uid"])

    tx.run("""
        MATCH (r:Rawi {uid: $last_uid}), (h:Hadith {uid: $hadith_uid})
        MERGE (r)-[:TRANSMITTED]->(h)
    """, last_uid=chain[-1]["uid"], hadith_uid=data["hadith_uid"])

with neo4j_driver() as driver:
    with driver.session() as session:
        session.execute_write(ingest_hadith, sample_data)
        print("Sample Hadith, Isnad, and Quranic link ingested successfully!")
