import os
import csv
import re
from typing import Dict, List, Set

import main
import search
from query_expansion import expand_query_wordnet

TRAINING_QUERIES = [
    "Pokémon Trozei",
    "Tony Hawk’s Downhill Jam",
    "Arcade type games",
    "London Taxi: Rush Hour",
    "Game published by Atari",
    "The Sims 2 Apartment Pets",
]

K = 10

CONFIGS = [
    ("baseline", {"engine": "tfidf", "stopwords": False, "stemming": False, "lemmatization": False, "boost": False, "qe": False, "ner": False}),
    ("boost_only", {"engine": "tfidf", "stopwords": False, "stemming": False, "lemmatization": False, "boost": True, "qe": False, "ner": False}),
    ("stopwords", {"engine": "tfidf", "stopwords": True, "stemming": False, "lemmatization": False, "boost": False, "qe": False, "ner": False}),
    ("stemming", {"engine": "tfidf", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": False, "ner": False}),
    ("lemmatization", {"engine": "tfidf", "stopwords": True, "stemming": False, "lemmatization": True, "boost": False, "qe": False, "ner": False}),
    ("stemming+boost", {"engine": "tfidf", "stopwords": True, "stemming": True, "lemmatization": False, "boost": True, "qe": False, "ner": False}),
    ("tfidf_stemming+qe", {"engine": "tfidf", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": True, "ner": False}),
    ("bm25_baseline", {"engine": "bm25", "stopwords": False, "stemming": False, "lemmatization": False, "boost": False, "qe": False, "ner": False}),
    ("bm25_stemming", {"engine": "bm25", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": False, "ner": False}),
    ("bm25_stemming+boost", {"engine": "bm25", "stopwords": True, "stemming": True, "lemmatization": False, "boost": True, "qe": False, "ner": False}),
    ("bm25_stemming+qe", {"engine": "bm25", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": True, "ner": False}),
    ("tfidf_stemming+ner", {"engine": "tfidf", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": False, "ner": True}),
    ("bm25_stemming+ner", {"engine": "bm25", "stopwords": True, "stemming": True, "lemmatization": False, "boost": False, "qe": False, "ner": True}),
]

 
def norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = s.replace("\\", "/")
    s = re.sub(r"\s+", " ", s)
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return s


def filename_only(path: str) -> str:
    path = (path or "").replace("\\", "/")
    return path.split("/")[-1].strip().lower()


def load_metadata(csv_path: str) -> Dict[str, Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("videogame.csv appears to have no header row.")

        headers = [h.strip() for h in reader.fieldnames]

        def find_col(contains: str) -> str:
            contains_l = contains.lower()
            for h in headers:
                if contains_l in h.lower():
                    return h
            return ""

        url_col = find_col("url")
        pub_col = find_col("publisher")
        gen_col = find_col("genre")
        esrb_col = find_col("esrb")

        if not url_col:
            raise ValueError(f"Could not find a URL column in headers: {headers}")

        meta: Dict[str, Dict[str, str]] = {}

        for row in reader:
            url_val = row.get(url_col, "")
            url_n = norm(url_val)
            file_n = filename_only(url_val)

            meta_row = {
                "publisher": norm(row.get(pub_col, "")) if pub_col else "",
                "genre": norm(row.get(gen_col, "")) if gen_col else "",
                "esrb": norm(row.get(esrb_col, "")) if esrb_col else "",
            }

            if url_n:
                meta[url_n] = meta_row
            if file_n:
                meta[file_n] = meta_row

        return meta


def build_relevance_sets(docs: List[dict], meta_by_url: Dict[str, Dict[str, str]]) -> Dict[str, Set[str]]:
    rel: Dict[str, Set[str]] = {norm(q): set() for q in TRAINING_QUERIES}

    def add_doc_to_query(q: str, doc: dict) -> None:
        qn = norm(q)
        url_n = norm(doc["url"])
        file_n = filename_only(doc["url"])
        rel[qn].add(url_n)
        rel[qn].add(file_n)

    for d in docs:
        title_n = norm(d.get("title", ""))
        url_n = norm(d["url"])
        file_n = filename_only(d["url"])

        meta = meta_by_url.get(url_n) or meta_by_url.get(file_n) or {}
        pub = meta.get("publisher", "")
        genre = meta.get("genre", "")

        if "pokemon trozei" in title_n or "pokémon trozei" in title_n:
            add_doc_to_query("Pokémon Trozei", d)

        if "tony hawk" in title_n and "downhill jam" in title_n:
            add_doc_to_query("Tony Hawk’s Downhill Jam", d)

        if "london taxi" in title_n and "rush hour" in title_n:
            add_doc_to_query("London Taxi: Rush Hour", d)

        if "the sims 2" in title_n and "apartment pets" in title_n:
            add_doc_to_query("The Sims 2 Apartment Pets", d)

        if "arcade" in genre:
            add_doc_to_query("Arcade type games", d)

        if "atari" in pub:
            add_doc_to_query("Game published by Atari", d)

    return rel


def precision_at_k(ranked_doc_ids: List[int], docs: List[dict], relevant_set: Set[str], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    top = ranked_doc_ids[:k]
    hits = 0
    for doc_id in top:
        url_n = norm(docs[doc_id]["url"])
        file_n = filename_only(docs[doc_id]["url"])
        if url_n in relevant_set or file_n in relevant_set:
            hits += 1
    return hits / k


def first_relevant_rank(ranked_doc_ids: List[int], docs: List[dict], relevant_set: Set[str], k: int = 10) -> int:
    top = ranked_doc_ids[:k]
    for i, doc_id in enumerate(top, start=1):
        url_n = norm(docs[doc_id]["url"])
        file_n = filename_only(docs[doc_id]["url"])
        if url_n in relevant_set or file_n in relevant_set:
            return i
    return 0


def mrr_at_k(ranked_doc_ids: List[int], docs: List[dict], relevant_set: Set[str], k: int = 10) -> float:
    r = first_relevant_rank(ranked_doc_ids, docs, relevant_set, k=k)
    return 1.0 / r if r > 0 else 0.0


def set_pipeline_flags(stopwords: bool, stemming: bool, lemmatization: bool, boost: bool, qe: bool, ner: bool) -> None:
    search.USE_STOPWORDS = bool(stopwords)
    search.USE_STEMMING = bool(stemming)
    search.USE_LEMMATIZATION = bool(lemmatization)
    search.USE_FIELD_BOOST = bool(boost)
    search.USE_QUERY_EXPANSION = bool(qe)
    search.USE_NER = bool(ner)


def main_run() -> None:
    labels_csv = os.path.join(main.DATASET_DIR, "labels", "videogame.csv")
    if not os.path.exists(labels_csv):
        raise FileNotFoundError(f"Could not find metadata file at: {labels_csv}")

    print("Loading documents (once)...")
    docs = search.build_documents(main.DATASET_DIR)

    print(f"Loading metadata from: {labels_csv}")
    meta_by_url = load_metadata(labels_csv)

    print("Building relevance sets for the 6 training queries...")
    rel_sets = build_relevance_sets(docs, meta_by_url)

    os.makedirs(main.OUTPUT_DIR, exist_ok=True)
    out_csv = os.path.join(main.OUTPUT_DIR, "evaluation_precision_at_10.csv")

    rows = []
    for config_name, cfg in CONFIGS:
        set_pipeline_flags(cfg["stopwords"], cfg["stemming"], cfg["lemmatization"], cfg["boost"], cfg.get("qe", False), cfg.get("ner", False))

        print(f"\n=== Running config: {config_name} ===")
        print(
            f"engine={cfg['engine']}, stopwords={cfg['stopwords']}, stemming={cfg['stemming']}, "
            f"lemmatization={cfg['lemmatization']}, boost={cfg['boost']}, qe={cfg.get('qe', False)}, ner={cfg.get('ner', False)}"
        )
        print("Building index...")

        if cfg["engine"] == "tfidf":
            engine = search.TfidfSearchEngine(docs)
        else:
            engine = search.Bm25SearchEngine(docs)

        engine.build()

        p10s = []
        mrrs = []

        for q in TRAINING_QUERIES:
            qn = norm(q)
            relevant = rel_sets.get(qn, set())

            q_eval = q
            if cfg.get("qe", False) and not cfg.get("ner", False):
                q_eval = expand_query_wordnet(q)

            ranked = engine.search(q_eval, top_k=K)
            ranked_ids = [doc_id for doc_id, _ in ranked]

            p10 = precision_at_k(ranked_ids, docs, relevant, k=K)
            mrr = mrr_at_k(ranked_ids, docs, relevant, k=K)
            first_rank = first_relevant_rank(ranked_ids, docs, relevant, k=K)

            p10s.append(p10)
            mrrs.append(mrr)

            print(
                f"  {q} | P@{K}={p10:.3f} | MRR@{K}={mrr:.3f} | first_rel_rank={first_rank} | judged_relevant={len(relevant)}"
            )

            rows.append(
                {
                    "config": config_name,
                    "engine": cfg["engine"],
                    "query": q,
                    "precision@10": f"{p10:.3f}",
                    "mrr@10": f"{mrr:.3f}",
                    "first_rel_rank": str(first_rank),
                    "relevant_identifiers_count": str(len(relevant)),
                }
            )

        mean_p10 = sum(p10s) / len(p10s) if p10s else 0.0
        mean_mrr = sum(mrrs) / len(mrrs) if mrrs else 0.0

        print(f"MEAN precision@10 ({config_name}) = {mean_p10:.3f}")
        print(f"MEAN MRR@10 ({config_name}) = {mean_mrr:.3f}")

        rows.append(
            {
                "config": config_name,
                "engine": cfg["engine"],
                "query": "MEAN",
                "precision@10": f"{mean_p10:.3f}",
                "mrr@10": f"{mean_mrr:.3f}",
                "first_rel_rank": "",
                "relevant_identifiers_count": "",
            }
        )

    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "config",
                "engine",
                "query",
                "precision@10",
                "mrr@10",
                "first_rel_rank",
                "relevant_identifiers_count",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved evaluation table to: {out_csv}")


if __name__ == "__main__":
    main_run()
