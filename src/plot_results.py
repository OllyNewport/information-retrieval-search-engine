import os
import csv
import matplotlib.pyplot as plt
from main import PROJECT_ROOT, OUTPUT_DIR

CSV_PATH = os.path.join(OUTPUT_DIR, "evaluation_precision_at_10.csv")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")


def read_rows(csv_path: str):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def get_mean_map(rows):
    mean_p10 = {}
    mean_mrr = {}
    mean_engine = {}
    for r in rows:
        cfg = (r.get("config", "") or "").strip()
        q = (r.get("query", "") or "").strip()
        if not cfg or q != "MEAN":
            continue
        mean_p10[cfg] = safe_float(r.get("precision@10", "0"))
        mean_mrr[cfg] = safe_float(r.get("mrr@10", "0"))
        mean_engine[cfg] = (r.get("engine", "") or "").strip().lower()
    return mean_p10, mean_mrr, mean_engine


def bar_two_metrics(labels, p10_vals, mrr_vals, title, out_path):
    x = list(range(len(labels)))
    width = 0.4

    plt.figure(figsize=(14, 6))
    plt.bar([i - width / 2 for i in x], p10_vals, width=width, label="Mean Precision@10")
    plt.bar([i + width / 2 for i in x], mrr_vals, width=width, label="Mean MRR@10")
    plt.xlabel("Configuration")
    plt.ylabel("Score")
    plt.xticks(x, labels, rotation=20, ha="right", fontsize=8)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Could not find CSV: {CSV_PATH}. Run python src/evaluate.py first.")

    os.makedirs(FIG_DIR, exist_ok=True)

    rows = read_rows(CSV_PATH)
    mean_p10, mean_mrr, mean_engine = get_mean_map(rows)

    def has(cfg: str) -> bool:
        return cfg in mean_p10 and cfg in mean_mrr

    def pick(cfg: str):
        return mean_p10.get(cfg, 0.0), mean_mrr.get(cfg, 0.0)

    # TF-IDF vs BM25 
    tfidf_cfg = "stemming" if has("stemming") else ("baseline" if has("baseline") else None)
    bm25_cfg = "bm25_stemming" if has("bm25_stemming") else ("bm25_baseline" if has("bm25_baseline") else None)

    if tfidf_cfg and bm25_cfg:
        labels = ["TF-IDF", "BM25"]
        p10_vals = [mean_p10[tfidf_cfg], mean_p10[bm25_cfg]]
        mrr_vals = [mean_mrr[tfidf_cfg], mean_mrr[bm25_cfg]]
        out = os.path.join(FIG_DIR, "graph1_tfidf_vs_bm25.png")
        bar_two_metrics(labels, p10_vals, mrr_vals, "TF-IDF vs BM25 (Mean P@10 and MRR@10)", out)

    # TF-IDF configs
    tfidf_configs = [
        ("baseline", "Baseline"),
        ("stopwords", "Stopword removal"),
        ("stemming", "Stemming"),
        ("lemmatization", "Lemmatization"),
        ("boost_only", "Field boosting"),
        ("stemming+boost", "Stemming + boosting"),
        ("tfidf_stemming+qe", "Stemming + query expansion"),
    ]
    labels = []
    p10_vals = []
    mrr_vals = []
    for cfg, label in tfidf_configs:
        if has(cfg):
            labels.append(label)
            p, m = pick(cfg)
            p10_vals.append(p)
            mrr_vals.append(m)

    if labels:
        out = os.path.join(FIG_DIR, "graph2_tfidf_config_comparison.png")
        bar_two_metrics(labels, p10_vals, mrr_vals, "TF-IDF: Effect of Preprocessing, Boosting, and QE", out)

    # BM25 configs
    bm25_configs = [
        ("bm25_baseline", "BM25 baseline"),
        ("bm25_stemming", "BM25 + stemming"),
        ("bm25_stemming+boost", "BM25 + stemming + boosting"),
        ("bm25_stemming+qe", "BM25 + stemming + query expansion"),
    ]
    labels = []
    p10_vals = []
    mrr_vals = []
    for cfg, label in bm25_configs:
        if has(cfg):
            labels.append(label)
            p, m = pick(cfg)
            p10_vals.append(p)
            mrr_vals.append(m)

    if labels:
        out = os.path.join(FIG_DIR, "graph3_bm25_config_comparison.png")
        bar_two_metrics(labels, p10_vals, mrr_vals, "BM25: Effect of Stemming, Boosting, and QE", out)

    # NER
    ner_pairs = [
        ("stemming", "TF-IDF NER off"),
        ("tfidf_stemming+ner", "TF-IDF NER on"),
        ("bm25_stemming", "BM25 NER off"),
        ("bm25_stemming+ner", "BM25 NER on"),
    ]
    labels = []
    p10_vals = []
    mrr_vals = []
    for cfg, label in ner_pairs:
        if has(cfg):
            labels.append(label)
            p, m = pick(cfg)
            p10_vals.append(p)
            mrr_vals.append(m)

    if labels:
        out = os.path.join(FIG_DIR, "graph4_ner_comparison.png")
        bar_two_metrics(labels, p10_vals, mrr_vals, "Named Entity Recognition (NER): Mean P@10 and MRR@10", out)

    print("Saved figures in:", FIG_DIR)
    for fn in [
        "graph1_tfidf_vs_bm25.png",
        "graph2_tfidf_config_comparison.png",
        "graph3_bm25_config_comparison.png",
        "graph4_ner_comparison.png",
    ]:
        p = os.path.join(FIG_DIR, fn)
        if os.path.exists(p):
            print(p)


if __name__ == "__main__":
    main()