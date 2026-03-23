from bs4 import BeautifulSoup
import re

def clean_text(text: str) -> str:       
    text = re.sub(r"\s+", " ", text)    # Replace multiple whitespace characters witha single space
    return text.strip()                 # Remove leading and trailing whitespace

def parse_html(path: str) -> dict:
    with open(path, "rb") as f:     # Open HTML file in binary mode and decode to text
        html = f.read().decode("utf-8", errors="ignore")    # Ignore errors to avoid crashes

    soup = BeautifulSoup(html, "lxml")  # Parse the HTML using BeautifulSoup with the lxml parser

    for tag in soup(["script", "style", "noscript"]):   # Remove script, style and noscript tags
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else ""   # Extract page title

    headings = []   # Extract all main headings
    for h in soup.find_all(["h1", "h2", "h3"]):
        headings.append(h.get_text(strip=True)) 

    metadata = {}   # Extract metadata from meta tags
    for meta in soup.find_all("meta"):
        if meta.get("name") and meta.get("content"):
            metadata[meta["name"].lower()] = meta["content"]

    # Extract the main body text if available
    body = soup.body.get_text(separator=" ", strip=True) if soup.body else soup.get_text(separator=" ", strip=True)

    return {    # Return extracted and cleaned components of the document
        "title": clean_text(title),
        "headings": clean_text(" ".join(headings)),
        "metadata": metadata,
        "content": clean_text(body)
    }
