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

Keep this script open while running the pipelines.

## Notes

All scripts were ran in RStudio. To run Python scripts in RStudio, run the following in R console first:

          install.packages("reticulate")        # skip if already installed
          
          library(reticulate)
        
          conda_create("ew-pipeline", python_version = "3.11")
        
          conda_install("ew-pipeline",
                        c("pandas", "numpy", "scikit-learn", "openpyxl", "matplotlib"),
                        pip = TRUE)
        
          conda_install("ew-pipeline", "sentence-transformers", pip = TRUE)   # large download (pulls in torch), takes a few minutes
