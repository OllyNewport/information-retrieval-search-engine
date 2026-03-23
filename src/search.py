import os
import re
import warnings
from typing import Dict, List, Tuple, Optional, Set

import numpy as np
from bs4 import XMLParsedAsHTMLWarning

from loader import load_html_paths
from parser import parse_html
from preprocess import apply_preprocessing
from query_expansion import expand_query_wordnet

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)  # Stop BeautifulSoup warning 

# Experiment toggles
USE_STOPWORDS = False
USE_STEMMING = False
USE_LEMMATIZATION = False

# Field weighting/boosting toggle and constants
USE_FIELD_BOOST = False
TITLE_BOOST = 3.0
HEADING_BOOST = 2.0
CONTENT_BOOST = 1.0

# Query expansion toggle
USE_QUERY_EXPANSION = False

# Named entity recognition experiment toggle + boost
USE_NER = False
NER_BOOST = 0.35

# spacy globals for NER
_NLP = None
_NER_OK = False
_NER_LABELS: Set[str] = {"PERSON", "ORG", "GPE", "LOC", "PRODUCT", "WORK_OF_ART", "EVENT"}


def _try_init_spacy() -> None:  # Tries to import spacy - if fails NER stays disabled
    global _NLP, _NER_OK
    try:
        import spacy
        try:
            _NLP = spacy.load("en_core_web_sm")
            _NER_OK = True
        except Exception:
            _NLP = None
            _NER_OK = False
    except Exception:
        _NLP = None
        _NER_OK = False


_try_init_spacy()


def normalise_ws(s: str) -> str:    # Collapses multiple whitespaces in to single spaces and trims ends
    return re.sub(r"\s+", " ", (s or "")).strip()


def extract_entities(text: str) -> Set[str]:    # Extracts named entities from text using spacy
    if not USE_NER or not _NER_OK or _NLP is None:
        return set()
    doc = _NLP(text or "")
    ents = set()
    for ent in doc.ents:
        if ent.label_ in _NER_LABELS:
            t = normalise_ws(ent.text).lower()
            if t:
                ents.add(t)
    return ents


def _query_weights(query: str) -> Dict[str, float]: # Turns a raw query string into a dict mapping term -> weight
    base_tokens = apply_preprocessing(
        query,
        use_stopwords=USE_STOPWORDS,
        use_stemming=USE_STEMMING,
        use_lemmatization=USE_LEMMATIZATION,
    )
    if not base_tokens:
        return {}

    if not USE_QUERY_EXPANSION:
        return {t: 1.0 for t in base_tokens}

    expanded_text = expand_query_wordnet(query)
    expanded_tokens = apply_preprocessing(
        expanded_text,
        use_stopwords=USE_STOPWORDS,
        use_stemming=USE_STEMMING,
        use_lemmatization=USE_LEMMATIZATION,
    )
    return {t: 1.0 for t in expanded_tokens} if expanded_tokens else {t: 1.0 for t in base_tokens}


def build_documents(dataset_dir: str) -> List[Dict]:    # Loads and parses all HTML documents into a clean list of dictionaries
    raw_docs = load_html_paths(dataset_dir)
    raw_docs.sort(key=lambda d: d.get("url", ""))

    parsed_docs: List[Dict] = []
    for new_id, d in enumerate(raw_docs):
        parsed = parse_html(d["path"])
        parsed_docs.append(
            {
                "doc_id": new_id,
                "url": d["url"],
                "path": d["path"],
                "title": parsed.get("title", ""),
                "headings": parsed.get("headings", ""),
                "metadata": parsed.get("metadata", {}),
                "content": parsed.get("content", ""),
            }
        )
    return parsed_docs  # Final parsed collection


class TfidfSearchEngine:    # Vector Space Model with TF-IDF weighting and cosine similarity
    def __init__(self, docs: List[Dict]):
        self.docs = docs
        self.N = len(docs)
        self.postings: Dict[str, Dict[int, float]] = {}
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_vecs: List[Dict[str, float]] = []
        self.doc_norms: np.ndarray = np.array([])
        self.doc_entities: List[Set[str]] = [set() for _ in range(self.N)]

    def build(self) -> None:        # Builds postings with raw tf, df/idf per term, findal tf-idf doc vectors + norms
        for d in self.docs:         # Iterate documents
            doc_id = d["doc_id"]    # Internal doc index

            # Pull fields
            title_text = d.get("title", "")
            heading_text = d.get("headings", "")
            content_text = d.get("content", "")

            # Tokenise each field seperately
            title_tokens = apply_preprocessing(
                title_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )
            heading_tokens = apply_preprocessing(
                heading_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )
            content_tokens = apply_preprocessing(
                content_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )

            freqs: Dict[str, float] = {}

            if USE_FIELD_BOOST:
                # Add boosted counts for tokens in each field
                for t in title_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(TITLE_BOOST)
                for t in heading_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(HEADING_BOOST)
                for t in content_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(CONTENT_BOOST)
            else:
                for t in (title_tokens + heading_tokens + content_tokens):
                    freqs[t] = freqs.get(t, 0.0) + 1.0

            # Add each term frequency into postings list
            for term, tf in freqs.items():
                self.postings.setdefault(term, {})[doc_id] = tf

            # Optional NER
            if USE_NER and _NER_OK and _NLP is not None:
                ner_text = " ".join([title_text, heading_text, (content_text or "")[:2000]])
                self.doc_entities[doc_id] = extract_entities(ner_text)

        # Compute df and idf for each term
        for term, plist in self.postings.items():
            df = len(plist)
            self.df[term] = df
            self.idf[term] = float(np.log((self.N + 1) / (df + 1)) + 1.0)

        # Prepare doc vectors container and norm accumulator
        self.doc_vecs = [dict() for _ in range(self.N)]
        norms = np.zeros(self.N, dtype=np.float64)

        # Build TF-IDF weights for every posting
        for term, plist in self.postings.items():
            idf = float(self.idf[term])
            for doc_id, tf in plist.items():
                w_tf = 1.0 + float(np.log(tf))
                w = float(w_tf * idf)
                self.doc_vecs[doc_id][term] = w
                norms[doc_id] += w * w

        self.doc_norms = np.sqrt(norms)

    def _build_query_vec(self, query: str) -> Dict[str, float]: # Builds a TF-IDF like query vector
        q_weights = _query_weights(query)
        q_vec: Dict[str, float] = {}
        for term, q_w in q_weights.items():
            if term not in self.idf:
                continue
            q_vec[term] = float(float(q_w) * float(self.idf[term]))
        return q_vec

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:   # Returns list of (doc_id, score) sorted descending order
        # build query vector
        q_vec = self._build_query_vec(query)    
        if not q_vec:
            return []

        # Compute query norm
        q_norm = float(np.sqrt(sum(w * w for w in q_vec.values())))
        if q_norm == 0:
            return []

        # Extract entities from query if NER enabled
        q_ents = extract_entities(query) if USE_NER else set()

        # Candidate set = union of docs that contain any query term
        candidates = set()
        for term in q_vec.keys():
            candidates.update(self.postings.get(term, {}).keys())

        scored: List[Tuple[int, float]] = []    # store scored docs
        for doc_id in candidates:
            dot = 0.0   # dot product accumulator
            d_vec = self.doc_vecs[doc_id]   # doc term weights dict

            # Compute dot product only over query terms
            for term, qw in q_vec.items():
                dw = d_vec.get(term)
                if dw is not None:
                    dot += qw * dw

            # Cosine similarity denom = ||d|| * ||q||
            denom = float(self.doc_norms[doc_id]) * q_norm
            if denom > 0:
                score = dot / denom # cosine similarity
                # Optional NER overlap boost
                if q_ents:
                    overlap = len(q_ents.intersection(self.doc_entities[doc_id]))
                    if overlap:
                        score = float(score + (NER_BOOST * overlap))
                scored.append((doc_id, float(score)))

        # Sort by score descending and trim to top_k
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class Bm25SearchEngine: # BM25 ranking model
    def __init__(self, docs: List[Dict], k1: float = 1.2, b: float = 0.75):
        self.docs = docs
        self.N = len(docs)

        self.k1 = float(k1)
        self.b = float(b)

        self.postings: Dict[str, Dict[int, float]] = {}
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

        self.doc_len: List[float] = [0.0] * self.N
        self.avgdl: float = 0.0
        self.doc_entities: List[Set[str]] = [set() for _ in range(self.N)]

    def build(self) -> None:
        for d in self.docs:
            doc_id = d["doc_id"]

            title_text = d.get("title", "")
            heading_text = d.get("headings", "")
            content_text = d.get("content", "")

            title_tokens = apply_preprocessing(
                title_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )
            heading_tokens = apply_preprocessing(
                heading_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )
            content_tokens = apply_preprocessing(
                content_text,
                use_stopwords=USE_STOPWORDS,
                use_stemming=USE_STEMMING,
                use_lemmatization=USE_LEMMATIZATION,
            )

            freqs: Dict[str, float] = {}

            if USE_FIELD_BOOST:
                for t in title_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(TITLE_BOOST)
                for t in heading_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(HEADING_BOOST)
                for t in content_tokens:
                    freqs[t] = freqs.get(t, 0.0) + float(CONTENT_BOOST)
            else:
                for t in (title_tokens + heading_tokens + content_tokens):
                    freqs[t] = freqs.get(t, 0.0) + 1.0

            for term, tf in freqs.items():
                self.postings.setdefault(term, {})[doc_id] = tf

            self.doc_len[doc_id] = float(sum(freqs.values()))

            if USE_NER and _NER_OK and _NLP is not None:
                ner_text = " ".join([title_text, heading_text, (content_text or "")[:2000]])
                self.doc_entities[doc_id] = extract_entities(ner_text)

        for term, plist in self.postings.items():
            df = len(plist)
            self.df[term] = df
            self.idf[term] = float(np.log(((self.N - df + 0.5) / (df + 0.5)) + 1.0))

        total_len = float(sum(self.doc_len))
        self.avgdl = (total_len / self.N) if self.N > 0 else 0.0

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        q_weights = _query_weights(query)
        if not q_weights:
            return []

        q_ents = extract_entities(query) if USE_NER else set()

        candidates = set()
        for t in q_weights.keys():
            candidates.update(self.postings.get(t, {}).keys())

        scored: List[Tuple[int, float]] = []

        for doc_id in candidates:
            dl = float(self.doc_len[doc_id]) if doc_id < len(self.doc_len) else 0.0
            score = 0.0

            for term, q_w in q_weights.items():
                plist = self.postings.get(term)
                if not plist:
                    continue
                tf = plist.get(doc_id)
                if tf is None:
                    continue

                idf = float(self.idf.get(term, 0.0))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 0.0))
                if denom > 0:
                    score += float(q_w) * (idf * (tf * (self.k1 + 1.0)) / denom)

            if q_ents:
                overlap = len(q_ents.intersection(self.doc_entities[doc_id]))
                if overlap:
                    score = float(score + (NER_BOOST * overlap))

            scored.append((doc_id, float(score)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def ensure_output_dir(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)


def make_snippet(text: str, max_len: int = 240) -> str:
    text = normalise_ws(text)
    return text if len(text) <= max_len else text[:max_len] + "..."


def save_results(query: str, ranked: List[Tuple[int, float]], docs: List[Dict], output_dir: str) -> str:
    ensure_output_dir(output_dir)
    safe = re.sub(r"[^a-zA-Z0-9]+", "_", query).strip("_")[:60] or "query"
    out_path = os.path.join(output_dir, f"results_{safe}.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"QUERY: {query}\n")
        f.write("=" * 90 + "\n\n")
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            d = docs[doc_id]
            f.write(f"{rank}. SCORE={score:.4f}\n")
            f.write(f"   URL: {d['url']}\n")
            f.write(f"   TITLE: {d.get('title','')}\n")
            f.write(f"   SNIPPET: {make_snippet(d.get('content',''))}\n\n")

    return out_path


def cli_loop(engine, docs: List[Dict], top_k: int, output_dir: str) -> None:
    name = engine.__class__.__name__
    print(f"\nSearch ready using {name}. Type queries (or 'exit').\n")

    while True:
        query = input("Enter query: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        ranked = engine.search(query, top_k=top_k)
        if not ranked:
            print("No results.\n")
            continue

        print("\nTop results:")
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            d = docs[doc_id]
            print(f"{rank:>2}. {score:.4f} | {d['url']} | {d.get('title','')[:80]}")

        out_path = save_results(query, ranked, docs, output_dir=output_dir)
        print(f"\nSaved full results to: {out_path}\n") 

        