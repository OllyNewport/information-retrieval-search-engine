import os
from typing import List, Dict

def load_html_paths(root_dir: str) -> List[Dict]:
    documents = []  # Empty list to store metadata for each HTML document
    doc_id = 0      # Assign a document ID to each file

    for root, _, files in os.walk(root_dir):    # Loop through the dataset directory
        for file in files:  # Iterate over all files in current directory
            if file.lower().endswith((".html", ".htm")):
                path = os.path.join(root, file) # Construct absolute file path
                documents.append({      # Store document metadata
                    "doc_id": doc_id,
                    "path": path,
                    "url": os.path.relpath(path, root_dir)
                })
                doc_id += 1 #Increment doc ID

    return documents    # Return list of discovered documents