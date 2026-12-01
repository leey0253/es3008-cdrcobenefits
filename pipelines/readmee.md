## Pipeline scripts

Each pipeline script has three stages, for the specific method's co-benefit papers
exported from Scopus ([method]_cobenefits.csv in `scopus_publications` folder):

#### STAGE 1 - SBERT retrieval  
Split every abstract into sentences, embed them, and keep the sentences that describe co-benefits.
                               
#### STAGE 2 - Extraction        
From the retrieved sentences, pull out:
(a) key phrases (KeyBERT-style, SBERT-ranked),
(b) results: outcome + direction + numbers,
(c) study context: rock type, crop, application rate, study type, risks/trade-offs,
(d) optional: LLM structured extraction.
                               
#### STAGE 3 - Categorisation
Multi-label assignment of each paper to co-benefit sub-categories (crop yield, air quality, water
quality, + others) and data-driven discovery of sub-categories not defined.

No training is required. SBERT is used as a frozen, pretrained encoder.

Instructions on how to run the script is written at the top of each script. 

## Cobenefit configurations script

Configuration blocks for the co-benefits pipelines, one per CDR method. This ensures pipelines for each CDR 
method remain standardised, while lexicon and risk categories are unique to each method.
