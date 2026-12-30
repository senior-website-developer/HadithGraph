"""Build a grounded prompt from Hadith nodes, isnad, biographies, and variants.

The prompt asks the model to cite what is stored, keep textual variants distinct,
and report narrator evaluations and lifespan gaps as historical findings. It does
not ask the model to settle a theological dispute.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from config import neo4j_driver

INSTRUCTIONS = """You are reporting from a historical Hadith graph. Follow these rules:

1. Cite every report with its collection, number, and node uid. Quote or closely paraphrase the stored Arabic, English, or Urdu text and say which field you used.
2. A stored grade is the grade recorded for that node. Attribute it to the collection or critic named in the context. Do not present it as an absolute ruling.
3. Keep textual variants separate. Name each variant's source. Do not merge differing wordings into one reconstructed report.
4. For each narrator, surface the stored biographical summary and jarh wa ta'dil notes, including the critic or book when those notes name one. Disagreement among critics stays visible.
5. If a chain link has a lifespan finding, state that finding (overlap, gap, hearing-age shortfall, or insufficient dates). A missing date is unknown, not a defect you invent.
6. Treat chains from every collection with the same method. Do not prefer or dismiss a report because of sectarian affiliation.
7. When the question is disputed, lay out the cited reports, narrator context, and chronological scholarly notes that are present in the context. Do not take a side and do not add a ruling that the sources here do not state.
8. If the context lacks an isnad, say so and limit the answer to the text that is present.
9. Do not invent narrators, books, ayahs, dates, or evaluations that are absent from the context.
"""


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item)
    return str(value).strip()


def fetch_hadith_context(uids: list[str]) -> list[dict[str, Any]]:
    """Load Hadith text, recorded book, topics, ayahs, variants, and narrator chains."""
    if not uids:
        return []
    with neo4j_driver() as driver:
        with driver.session() as session:
            records = session.run(
                """
                MATCH (h:Hadith)
                WHERE h.uid IN $uids
                OPTIONAL MATCH (h)-[:RECORDED_IN]->(b:Book)
                OPTIONAL MATCH (h)-[:HAS_TOPIC]->(t:Topic)
                OPTIONAL MATCH (h)-[:EXPLAINS]->(a:Ayah)
                OPTIONAL MATCH (v:Hadith)-[:VARIANT_OF]->(h)
                WITH h, b,
                     collect(DISTINCT t.name) AS topics,
                     collect(DISTINCT {uid: a.uid, surah: a.surah, ayah: a.ayah, arabic_text: a.arabic_text}) AS ayahs,
                     collect(DISTINCT {uid: v.uid, number: v.number, arabic_text: v.arabic_text, english_text: v.english_text}) AS variants
                OPTIONAL MATCH path = (start:Rawi)-[rel:NARRATED_TO*0..]->(:Rawi)-[:TRANSMITTED]->(h)
                WHERE NOT ()-[:NARRATED_TO]->(start)
                WITH h, b, topics, ayahs, variants, collect(path) AS paths
                RETURN properties(h) AS hadith,
                       b.title AS book_title,
                       b.author AS book_author,
                       topics,
                       ayahs,
                       variants,
                       paths
                """,
                uids=uids,
            )
            contexts: list[dict[str, Any]] = []
            for record in records:
                hadith = dict(record["hadith"] or {})
                chains = []
                for path in record["paths"] or []:
                    if path is None:
                        continue
                    narrators = []
                    nodes = list(path.nodes)
                    relationships = list(path.relationships)
                    rawi_nodes = [node for node in nodes if "Rawi" in node.labels]
                    for index, node in enumerate(rawi_nodes):
                        props = dict(node)
                        link = {}
                        if index < len(rawi_nodes) - 1:
                            # The relationship that leaves this narrator toward the next rawi.
                            rel = relationships[index] if index < len(relationships) else None
                            if rel is not None and rel.type == "NARRATED_TO":
                                link = {
                                    "lifespan_finding": rel.get("lifespan_finding"),
                                    "sama_possible": rel.get("sama_possible"),
                                    "geography_finding": rel.get("geography_finding"),
                                    "verification_note": rel.get("verification_note"),
                                }
                        narrators.append(
                            {
                                "uid": props.get("uid"),
                                "name": props.get("full_name") or props.get("name"),
                                "kunya": props.get("kunya"),
                                "laqab": props.get("laqab"),
                                "rank": props.get("rank") or props.get("tabaqah"),
                                "birth_year": props.get("birth_year") or props.get("birth_year_ah"),
                                "death_year": props.get("death_year") or props.get("death_year_ah"),
                                "birth_place": props.get("birth_place"),
                                "places_lived": props.get("places_lived"),
                                "reliability": props.get("reliability"),
                                "jarh_wa_tadil_notes": props.get("jarh_wa_tadil_notes") or props.get("reliability_reason"),
                                "biography_summary": props.get("biography_summary"),
                                "link_to_next": link,
                            }
                        )
                    if narrators:
                        chains.append(narrators)
                contexts.append(
                    {
                        "uid": hadith.get("uid"),
                        "number": hadith.get("number"),
                        "book_title": record["book_title"],
                        "book_author": record["book_author"],
                        "grade": hadith.get("grade"),
                        "context_notes": hadith.get("context_notes"),
                        "arabic_text": hadith.get("arabic_text"),
                        "english_text": hadith.get("english_text"),
                        "urdu_text": hadith.get("urdu_text"),
                        "variants_property": hadith.get("variants"),
                        "topics": [name for name in (record["topics"] or []) if name],
                        "ayahs": [ayah for ayah in (record["ayahs"] or []) if ayah.get("uid")],
                        "variants": [item for item in (record["variants"] or []) if item.get("uid")],
                        "isnad_chains": chains,
                    }
                )
    order = {uid: index for index, uid in enumerate(uids)}
    contexts.sort(key=lambda item: order.get(item.get("uid"), 10**6))
    return contexts


def _format_context(item: dict[str, Any]) -> str:
    lines = [
        f"Hadith uid: {item.get('uid')}",
        f"Collection: {_clean(item.get('book_title'))} (author: {_clean(item.get('book_author')) or 'not stored'})",
        f"Number: {item.get('number')}",
        f"Recorded grade: {_clean(item.get('grade')) or 'not stored'}",
    ]
    if item.get("context_notes"):
        lines.append(f"Context notes: {_clean(item.get('context_notes'))}")
    if item.get("topics"):
        lines.append("Topics: " + ", ".join(item["topics"]))
    lines.append("Arabic: " + (_clean(item.get("arabic_text")) or "[not stored]"))
    lines.append("English: " + (_clean(item.get("english_text")) or "[not stored]"))
    lines.append("Urdu: " + (_clean(item.get("urdu_text")) or "[not stored]"))
    if item.get("variants_property"):
        lines.append("Stored variants field: " + _clean(item.get("variants_property")))
    for variant in item.get("variants") or []:
        lines.append(
            "Variant "
            + _clean(variant.get("uid"))
            + f" number {variant.get('number')}: "
            + (_clean(variant.get("arabic_text")) or _clean(variant.get("english_text")) or "[empty]")
        )
    for ayah in item.get("ayahs") or []:
        lines.append(
            f"Linked ayah {ayah.get('surah')}:{ayah.get('ayah')} ({ayah.get('uid')}): "
            + _clean(ayah.get("arabic_text"))
        )
    chains = item.get("isnad_chains") or []
    if not chains:
        lines.append("Isnad: none stored for this node.")
    for chain_index, chain in enumerate(chains, start=1):
        lines.append(f"Isnad chain {chain_index}:")
        for narrator in chain:
            lines.append(
                "- "
                + _clean(narrator.get("name"))
                + f" ({narrator.get('uid')})"
                + (f", kunya {_clean(narrator.get('kunya'))}" if narrator.get("kunya") else "")
                + (f", rank {_clean(narrator.get('rank'))}" if narrator.get("rank") else "")
                + f", birth {_clean(narrator.get('birth_year')) or '?'}"
                + f", death {_clean(narrator.get('death_year')) or '?'}"
                + (f", birth place {_clean(narrator.get('birth_place'))}" if narrator.get("birth_place") else "")
                + (f", places {_clean(narrator.get('places_lived'))}" if narrator.get("places_lived") else "")
            )
            if narrator.get("jarh_wa_tadil_notes"):
                lines.append("  Jarh wa ta'dil: " + _clean(narrator.get("jarh_wa_tadil_notes")))
            if narrator.get("biography_summary"):
                lines.append("  Biography: " + _clean(narrator.get("biography_summary")))
            link = narrator.get("link_to_next") or {}
            if link.get("lifespan_finding"):
                lines.append(
                    "  Link to next narrator: "
                    + _clean(link.get("lifespan_finding"))
                    + f", sama' possible={link.get('sama_possible')}, geography={_clean(link.get('geography_finding'))}. "
                    + _clean(link.get("verification_note"))
                )
    return "\n".join(lines)


def build_synthesis_prompt(
    query: str,
    contexts: list[dict[str, Any]] | None = None,
    uids: list[str] | None = None,
    matches: list[dict[str, Any]] | None = None,
) -> str:
    """Assemble the instruction block, the user query, and the retrieved graph context."""
    loaded = contexts
    if loaded is None and uids:
        loaded = fetch_hadith_context(uids)
    loaded = loaded or []

    score_by_uid = {item["uid"]: item.get("score") for item in (matches or []) if item.get("uid")}
    blocks = []
    for item in loaded:
        block = _format_context(item)
        score = score_by_uid.get(item.get("uid"))
        if score is not None:
            block = f"Mafhoom cosine similarity: {score}\n" + block
        blocks.append(block)

    context_text = "\n\n---\n\n".join(blocks) if blocks else "No Hadith context was retrieved."
    return (
        INSTRUCTIONS
        + "\nUser question:\n"
        + query.strip()
        + "\n\nGraph context:\n"
        + context_text
    )


def build_prompt_for_query(query: str, k: int = 5, uids: list[str] | None = None) -> str:
    """Retrieve by uid list, or by bge-m3 cosine similarity when no uids are given."""
    matches: list[dict[str, Any]] = []
    chosen = list(uids or [])
    if not chosen:
        from embeddings import search_similar

        matches = search_similar(query, k=k)
        chosen = [item["uid"] for item in matches if item.get("uid")]
    contexts = fetch_hadith_context(chosen) if chosen else []
    return build_synthesis_prompt(query, contexts=contexts, matches=matches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an impartial Hadith synthesis prompt from Neo4j context.")
    parser.add_argument("--query", required=True, help="Question to place in the prompt")
    parser.add_argument("--uids", help="Comma-separated Hadith uids. If omitted, mafhoom search is used.")
    parser.add_argument("-k", type=int, default=5, help="Neighbors to retrieve when searching")
    parser.add_argument("--json", action="store_true", help="Print retrieved context JSON instead of the prompt")
    args = parser.parse_args()

    uids = [part.strip() for part in (args.uids or "").split(",") if part.strip()]
    if args.json:
        if not uids:
            from embeddings import search_similar

            uids = [item["uid"] for item in search_similar(args.query, k=args.k)]
        print(json.dumps(fetch_hadith_context(uids), ensure_ascii=False, indent=2, default=str))
        return
    print(build_prompt_for_query(args.query, k=args.k, uids=uids or None))


if __name__ == "__main__":
    main()
