@"
# HadithGraph

An open-source Neo4j knowledge graph and multilingual semantic search pipeline for classical Islamic hadith literature, built on top of the public [Itqan](https://github.com/R3GENESI5/Itqan) dataset.

## Current Graph Scale
- **112,978** `:Hadith` nodes across **18** canonical and classical Sunni `:Book` collections
- **1,680** `:Rawi` narrator nodes (dual-keyed with `source_key_en` and `source_key_ar` to prevent English/Arabic collisions)
- **12** `:Topic` nodes linked via `:NARRATES_ON`
- **`:TRANSMITTED_TO`** *isnad* chains resolved from D3 index graphs in `isnad_graph.json`

## Graph Schema
### Nodes
- `:Book` (`id`, `name_en`, `name_ar`, `author`, `died`, `tradition`, `category`, `graded`, `source`)
- `:Hadith` (`id`, `book_id`, `chapter`, `number`, `global_id`, `lookup_key`, `text_ar`, `text_en`, `text_ur`, `narrator_en`, `source`)
- `:Rawi` (`id`, `source_key_en`, `source_key_ar`, `name_en`, `name_ar`, `grade_en`, `grade_ar`, `death`, `birth`, `places`, `total_hadiths`, `color`, `source`)
- `:Topic` (`name`)
- `:Ayah` (`id`, `surah`, `ayah`) *(planned via Quran–Hadith bridge)*
- `:Biography` (`id`) *(planned classical rijal enrichment)*

### Relationships
- `(:Hadith)-[:IN_BOOK]->(:Book)`
- `(:Rawi)-[:TRANSMITTED_TO {book_id, weight}]->(:Rawi)`
- `(:Rawi)-[:NARRATES_ON {count}]->(:Topic)`
- `(:Rawi)-[:NARRATED]->(:Hadith)` *(planned)*
- `(:Hadith)-[:REFERENCES_AYAH]->(:Ayah)` *(planned)*

## Quick Start
1. Start a local Neo4j 5 instance and apply `schema.cypher` in Neo4j Browser.
2. Install the Neo4j Python driver:
   \`\`\`bash
   pip install neo4j
   \`\`\`
3. Place the Itqan data folder under `hadith/app/data/`.
4. Update `NEO4J_URI` and `NEO4J_AUTH` in `ingest_itqan.py`, then run:
   \`\`\`bash
   python ingest_itqan.py
   \`\`\`

## Roadmap
- [x] Core Neo4j schema, constraints, indexes, and full-text search
- [x] Memory-safe batched ingestion of 112,978 hadiths and 18 books
- [x] D3 index resolution for Arabic `:TRANSMITTED_TO` *isnad* chains
- [ ] Quran–Hadith bridge (`quran_hadith_bridge.json`)
- [ ] Direct `:Rawi)-[:NARRATED]->(:Hadith)` links
- [ ] Multilingual vector embeddings (Arabic, English, Urdu)

## License & Attribution
Built on publicly available datasets from the open-source Itqan corpus. Code is provided for research and educational use.
"@ | Out-File -FilePath D:\HadithGraph\README.md -Encoding utf8
