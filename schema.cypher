@"
// --- Core Uniqueness Constraints ---
CREATE CONSTRAINT book_id IF NOT EXISTS FOR (b:Book) REQUIRE b.id IS UNIQUE;
CREATE CONSTRAINT hadith_id IF NOT EXISTS FOR (h:Hadith) REQUIRE h.id IS UNIQUE;
CREATE CONSTRAINT rawi_id IF NOT EXISTS FOR (r:Rawi) REQUIRE r.id IS UNIQUE;
CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (t:Topic) REQUIRE t.name IS UNIQUE;
CREATE CONSTRAINT ayah_id IF NOT EXISTS FOR (a:Ayah) REQUIRE a.id IS UNIQUE;
CREATE CONSTRAINT biography_id IF NOT EXISTS FOR (bio:Biography) REQUIRE bio.id IS UNIQUE;

// --- Property Indexes ---
CREATE INDEX hadith_book_id IF NOT EXISTS FOR (h:Hadith) ON (h.book_id);
CREATE INDEX rawi_name_en IF NOT EXISTS FOR (r:Rawi) ON (r.name_en);
CREATE INDEX rawi_name_ar IF NOT EXISTS FOR (r:Rawi) ON (r.name_ar);
CREATE INDEX rawi_source_key_en IF NOT EXISTS FOR (r:Rawi) ON (r.source_key_en);
CREATE INDEX rawi_source_key_ar IF NOT EXISTS FOR (r:Rawi) ON (r.source_key_ar);
CREATE INDEX rawi_grade_en IF NOT EXISTS FOR (r:Rawi) ON (r.grade_en);

// --- Full-Text Search Index (Arabic, English, Urdu) ---
CREATE FULLTEXT INDEX hadith_text_ft IF NOT EXISTS
FOR (h:Hadith) ON EACH [h.text_ar, h.text_en, h.text_ur];
"@ | Out-File -FilePath D:\HadithGraph\schema.cypher -Encoding utf8
