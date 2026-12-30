// Unique identifiers. Null uid values do not collide; nodes should still be written with a uid.
CREATE CONSTRAINT hadith_uid IF NOT EXISTS FOR (n:Hadith) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT rawi_uid IF NOT EXISTS FOR (n:Rawi) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT book_uid IF NOT EXISTS FOR (n:Book) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT ayah_uid IF NOT EXISTS FOR (n:Ayah) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT bookpage_uid IF NOT EXISTS FOR (n:BookPage) REQUIRE n.uid IS UNIQUE;
CREATE CONSTRAINT topic_name IF NOT EXISTS FOR (n:Topic) REQUIRE n.name IS UNIQUE;

// Full-text search across Arabic, English, and Urdu text.
CREATE FULLTEXT INDEX hadith_fulltext IF NOT EXISTS
FOR (n:Hadith) ON EACH [n.arabic_text, n.english_text, n.urdu_text];

CREATE FULLTEXT INDEX bookpage_fulltext IF NOT EXISTS
FOR (n:BookPage) ON EACH [n.arabic_text, n.english_text, n.urdu_text, n.original_text];

CREATE FULLTEXT INDEX rawi_fulltext IF NOT EXISTS
FOR (n:Rawi) ON EACH [n.name, n.full_name, n.arabic_name, n.kunya, n.laqab, n.biography_summary, n.jarh_wa_tadil_notes];

// Dense vectors from BAAI/bge-m3 (1024). Requires Neo4j 5.11+.
CREATE VECTOR INDEX hadith_embedding IF NOT EXISTS
FOR (n:Hadith) ON (n.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1024,
  `vector.similarity_function`: 'cosine'
}};
