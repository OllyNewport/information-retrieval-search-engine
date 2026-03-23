import re
from typing import List, Optional

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?", re.IGNORECASE)   # Builds a regex

STOPWORDS = {   # Set of common stopwords 
    "a","an","and","are","as","at","be","by","for","from","has","he","in","is","it","its",
    "of","on","that","the","to","was","were","will","with","this","these","those","or",
    "but","not","into","over","under","than","then","so","such","their","there","them",
    "you","your","we","our","they","i","me","my"
}

def tokenize(text: str) -> List[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text or "")]  # Returns a list of tokens 

_STEMMER = None
_LEMMATIZER = None
_WORDNET_OK = False

def _try_init_nltk():   # a function that tries to import and initialise NLTK tools
    global _STEMMER, _LEMMATIZER, _WORDNET_OK
    try:
        import nltk  
        from nltk.stem import PorterStemmer, WordNetLemmatizer  # gets PorterStemmer for stemming and WordNetLemmatizer() for lemmatization
        _STEMMER = PorterStemmer()          # If succeeds then stop being NONE
        _LEMMATIZER = WordNetLemmatizer()   # If succeeds then stop being NONE
        try:
            _ = _LEMMATIZER.lemmatize("games")
            _WORDNET_OK = True
        except Exception:
            _WORDNET_OK = False
    except Exception:
        _STEMMER = None
        _LEMMATIZER = None
        _WORDNET_OK = False

_try_init_nltk()    # Calls the function. This functions decides whether stemming/lemmatization are available

def stem_tokens(tokens: List[str]) -> List[str]:    # Applies Porter stemmming to every token
    if _STEMMER is None:
        return tokens
    return [_STEMMER.stem(t) for t in tokens]

def lemmatize_tokens(tokens: List[str]) -> List[str]:   # Applies lemmatization to every token
    if _LEMMATIZER is None or not _WORDNET_OK:
        return tokens
    return [_LEMMATIZER.lemmatize(t) for t in tokens]

def apply_preprocessing(
    text: str,
    use_stopwords: bool = False,            
    use_stemming: bool = False,
    use_lemmatization: bool = False,
) -> List[str]:
    tokens = tokenize(text) #tokenize

    if use_stopwords:   # Stopword removal
        tokens = [t for t in tokens if t not in STOPWORDS]

    if use_stemming and use_lemmatization:  # prevent stemming + lemmatisation
        raise ValueError("Choose either stemming or lemmatization, not both.")

    if use_stemming:    #Apply Stemming
        tokens = stem_tokens(tokens)

    if use_lemmatization:   # Apply lemmatisation
        tokens = lemmatize_tokens(tokens)

    return tokens   
