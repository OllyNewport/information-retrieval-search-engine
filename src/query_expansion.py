from typing import List, Set
import re
from nltk.corpus import wordnet as wn

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def expand_query_wordnet(query: str, max_synonyms: int = 2) -> str:
    tokens = _tokenize(query)
    expanded: Set[str] = set(tokens)

    for token in tokens:
        synsets = wn.synsets(token)
        for syn in synsets[:max_synonyms]:
            for lemma in syn.lemmas():
                expanded.add(lemma.name().replace("_", " "))

    return " ".join(expanded)
