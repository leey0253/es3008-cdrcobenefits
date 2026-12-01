# es3008-cdrcobenefits

## Repository Structure

- **Scopus CDR Publications**  
  The [scopus_publications](https://github.com/leey0253/es3008-cdrcobenefits/tree/c91d051cc5b4a4be399b7483ff0e602b5fd9573e/scopus_publications) folder contains the csv datasets of Scopus papers, extracted using method-specific advanced queries, along with my working Excel worksheet containing the manually-extracted 'gold' sentences and Scopus queries.
  
- **Co-benefit Pipelines**  
  The [pipelines](https://github.com/leey0253/es3008-cdrcobenefits/tree/ce2e5b040901f3deb595bafce40bcd5dd1131090/pipelines) folder contains the code for the SBERT model to retrieve co-benefit information from the Scopus pools of each CDR method.

- **Model Evaluation & SDG Mapping**  
  The [eval_and_sdg](https://github.com/leey0253/es3008-cdrcobenefits/tree/580a82f4dc8401c3837111d652974b1713f46826/eval_and_sdg) folder includes scripts to evaluate model performance via the calculation of F1 scores, and map extracted co-benefits to its associated Sustainable Development Goals (SDGs). 

- **Figure Generation**  
  The [plots](https://github.com/leey0253/es3008-cdrcobenefits/tree/741edf41a0de7694c48e312571b4c07d6f5a72f9/plots) folder provides the code used to create all figures in the report.

## Notes

All code is written in Python and organized for reproducibility. 
