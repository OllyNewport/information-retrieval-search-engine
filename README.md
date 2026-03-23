# Information Retrieval Search Engine

In this project I have built a search engine for a HTML videogame dataset. It uses an inverted index and supports two ranking models: TF-IDF and BM25. There are also preprocessing tools that can be toggled on/off this includes:
- Stopword removal
- Lemmatisation
- Stemming
- NER (Named Entity Recognition)
- QE (Query Expansion)

The purpose of this system is to evaluate the effectiveness of different ranking engines and preprocessing techniques, to do this I've used metrics such as Precision@10 and MRR@10. The outcome of these results can be found in evaluation_precision_at_10.csv which is created by evaluate.py and they are visualised in the figures folder, which is made using matplotlib inside plot_results.py.

## Prerequisites:

Before running the search engine itself, there are a few prerequisites. You will need to install the packages using:
```
pip install -r requirements.txt
```
For NER to work, you will also have to run:
```
python -m spacy download en_core_web_sm
```
This is only required if NER is enabled.

## Why these packages are needed:

- beautifulSoup - HTML parsing
- lxml - Fast parser backend
- numpy - TF-IDF/BM25 maths
- pandas - CSV handling
- matplotlib - Result visualisation
- spacy - Named Entity Recognition

## Running the Search Engine:
Make sure you are in src directory for the following;
To run the search engine use:
```
python main.py
```
After loading, it will prompt you to chose between TF-IDF and BM25, choose your ranking model and now you are ready to start inputting queries.
To create the results use:
```
python evaluate.py
```
This will create the CSV with the results inside the outputs folder. 

To visualise these results use 
```
python plot_results.py
```
this will output four graphs in the figures folder.