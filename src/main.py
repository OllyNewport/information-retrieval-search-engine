import os
import search

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "raw_html", "Videogames")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
TOP_K = 10

USE_STOPWORDS = False
USE_STEMMING = False
USE_LEMMATIZATION = False

USE_FIELD_BOOST = False
TITLE_BOOST = 3.0
HEADING_BOOST = 2.0
CONTENT_BOOST = 1.0

USE_QUERY_EXPANSION = False

USE_NER = False
NER_BOOST = 0.35


def choose_model() -> str:
    print("\nChoose ranking model:")
    print("1) TF-IDF (cosine similarity)")
    print("2) BM25")
    while True:
        choice = input("Enter choice (1 or 2): ").strip()
        if choice in {"1", "2"}:
            return choice
        print("Invalid choice. Please enter 1 or 2.")


def main() -> None:
    print("Dataset directory:", DATASET_DIR)

    search.USE_STOPWORDS = USE_STOPWORDS
    search.USE_STEMMING = USE_STEMMING
    search.USE_LEMMATIZATION = USE_LEMMATIZATION

    search.USE_FIELD_BOOST = USE_FIELD_BOOST
    search.TITLE_BOOST = TITLE_BOOST
    search.HEADING_BOOST = HEADING_BOOST
    search.CONTENT_BOOST = CONTENT_BOOST

    search.USE_QUERY_EXPANSION = USE_QUERY_EXPANSION

    search.USE_NER = USE_NER
    search.NER_BOOST = NER_BOOST

    docs = search.build_documents(DATASET_DIR)
    if not docs:
        print("No HTML files found. Check your dataset path.")
        return

    print(f"Loaded and parsed {len(docs)} documents.")

    print("Building TF-IDF index...")
    tfidf_engine = search.TfidfSearchEngine(docs)
    tfidf_engine.build()

    print("Building BM25 index...")
    bm25_engine = search.Bm25SearchEngine(docs)
    bm25_engine.build()

    print("Indexes built.")

    choice = choose_model()
    if choice == "1":
        engine = tfidf_engine
        print("\nUsing TF-IDF ranking model.\n")
    else:
        engine = bm25_engine
        print("\nUsing BM25 ranking model.\n")

    search.cli_loop(engine, docs, top_k=TOP_K, output_dir=OUTPUT_DIR)


if __name__ == "__main__":
    main()
