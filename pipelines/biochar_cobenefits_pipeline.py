#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
biochar_cobenefits_pipeline.py
=========================
One file, three stages, for the biochar co-benefit papers
exported from Scopus (biochar_cobenefits.csv):

  STAGE 1  SBERT retrieval   - split every abstract into sentences, embed them,
                               and keep the sentences that describe co-benefits.
  STAGE 2  Extraction        - from the retrieved sentences, pull out
                               (a) key phrases (KeyBERT-style, SBERT-ranked),
                               (b) results: outcome + direction + numbers,
                               (c) study context: rock type, crop, application
                                   rate, study type, risks/trade-offs,
                               (d) optional: LLM structured extraction.
  STAGE 3  Categorisation    - multi-label assignment of each paper to co-benefit
                               sub-categories (crop yield, air quality, water
                               quality, + others) and data-driven discovery of
                               sub-categories you did not define.

No training is required. SBERT is used as a frozen, pretrained encoder.

INSTALL (once)
    pip install sentence-transformers pandas numpy scikit-learn openpyxl matplotlib
    # optional, only for --use_llm:  pip install anthropic

RUN
     A:/school/NTU/ES3008/miniconda/python.exe "A:/school/NTU/ES3008/sbert files/cobenefits/biochar_cobenefits_results/biochar_cobenefits_pipeline.py" --input "A:/school/NTU/ES3008/abstract csv/biochar_cobenefits.csv" --gold_xlsx "A:/school/NTU/ES3008/Meta-analysis_Keywords (2).xlsx"

    # optional: LLM structured extraction (needs ANTHROPIC_API_KEY)
    python ifm_cobenefits_pipeline.py --input ifm_cobenefits.csv --use_llm


## run in R console first
install.packages("reticulate")        # skip if already installed
library(reticulate)

conda_create("ew-pipeline", python_version = "3.11")

conda_install("ew-pipeline",
              c("pandas", "numpy", "scikit-learn", "openpyxl", "matplotlib"),
              pip = TRUE)

conda_install("ew-pipeline", "sentence-transformers", pip = TRUE)   # large download (pulls in torch), takes a few minutes
"""

import argparse
import json
import os
import re
import sys
import warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

warnings.filterwarnings("ignore")



# =============================================================================
# 0. CONFIGURATION: taxonomy, lexicons, queries
# =============================================================================

# Each sub-category has
#   desc : a natural-language description. SBERT compares sentences to this.
#   kw   : a regex. Keyword evidence is combined with the SBERT score.
#   good : the direction of change that would SUPPORT the co-benefit
#          ("up" = increase is beneficial, "down" = decrease is beneficial).
# Add / edit / delete entries freely; the rest of the pipeline adapts.
# -----------------------------------------------------------------------------
# Shared reference data
# -----------------------------------------------------------------------------
SDG_NAMES = {
    1: "No poverty", 2: "Zero hunger", 3: "Good health and well-being", 4: "Quality education",
    5: "Gender equality", 6: "Clean water and sanitation", 7: "Affordable and clean energy",
    8: "Decent work and economic growth", 9: "Industry, innovation and infrastructure",
    10: "Reduced inequalities", 11: "Sustainable cities and communities",
    12: "Responsible consumption and production", 13: "Climate action", 14: "Life below water",
    15: "Life on land", 16: "Peace, justice and strong institutions", 17: "Partnerships for the goals",
}
# Sheet1 cell A2: "green fill - social SDGs - 1-5, 7, 10, 11, 16".
# NOTE: SDG 6 is green-filled in the ERW and IFM rows but is not in that list and is not filled in
# the AR row.  I follow the written list; add 6 here if you count clean water & sanitation as social.
SOCIAL_SDGS = {1, 2, 3, 4, 5, 7, 10, 11, 16}
# SDG 13 is the objective of every CDR method, so it is reported but not treated as a co-benefit.
INTRINSIC_SDGS = {13}

_CROPS = (r"\b(maize|corn|wheat|rice|barley|oats?|rye|sorghum|millet|potato(?:es)?|soy(?:bean)?s?|"
          r"sugar ?cane|cassava|tomato(?:es)?|ryegrass|grassland|pasture|clover|alfalfa|oil palm|coffee|cocoa|"
          r"banana|cotton|canola|oilseed rape|sunflower|vegetables?|legumes?|forage|tea|peas?|beans?)\b")
_RATE_PER_HA = (r"\d+(?:\.\d+)?(?:\s?[-–]\s?\d+(?:\.\d+)?)?\s?(?:t|Mg|kg|g)(?:\s[A-Za-z]+)?\s?(?:/|per\s)?\s?"
                r"(?:ha|m2|m-2|m²)(?:[-−–‐⁻]\s?1|\^-1)?")
_FLUX_PER_HA_YR = (r"\d+(?:\.\d+)?(?:\s?[-–]\s?\d+(?:\.\d+)?)?\s?(?:Mg|t|Gt|Mt)\s?(?:C|CO2e?)\s?ha[-−–‐⁻]?\s?1"
                   r"(?:\s?(?:yr|y|year)[-−–⁻]?\s?1)?")


# =============================================================================
# BLOCK 1: BIOCHAR  (Sheet1 rows 9-15)
#   co-benefits: enhanced crop yield | soil fertility | employment & economic growth
#   risks      : emissions from production | biodiversity and carbon stock loss from unsustainable biomass harvest
#   SDGs       : 1 no poverty, 2 no hunger, 12 responsible production & consumption, 13 climate action, 15 life on land
# =============================================================================
CONFIG_BIOCHAR = {
    "method": "biochar",
    "label": "Biochar",
    "TAXONOMY": {
        "crop_yield": {
            "desc": "Biochar application increased crop yield, plant growth and agricultural productivity.",
            "kw": r"\b(crop yields?|yields?|grain|harvest\w*|biomass production|plant growth|productivity|"
                  r"agronom\w+|shoot|root growth|plant biomass|crop (?:growth|production|performance))\b",
            "good": "up",
            "sdgs": [2, 1],   # food production (2); farm income (1)
        },
        "soil_fertility": {
            "desc": "Biochar improved soil fertility and soil properties, such as higher pH, cation exchange "
                    "capacity, nutrient retention, water holding capacity and microbial activity.",
            "kw": r"\b(soil fertility|soil quality|soil health|cation exchange|CEC|nutrient (?:retention|availability)|"
                  r"water[- ]holding|water retention|soil pH|liming|microbial|soil structure|bulk density|"
                  r"soil amendment|soil organic (?:matter|carbon))\b",
            "good": "up",
            "sdgs": [2, 15],  # productive agriculture (2); soil / land quality (15)
        },
        "employment_economic_growth": {
            "desc": "Biochar production and use create employment, income, economic growth and rural livelihoods, "
                    "including value from waste biomass and co-products such as energy.",
            "kw": r"\b(employ\w+|jobs?|income|livelihood\w*|economic (?:growth|benefit\w*|opportunit\w+)|revenue|"
                  r"rural|smallholder|co-?products?|bio-?oil|syngas|bioenergy|waste (?:biomass|valori\w+)|"
                  r"cost[- ]effective\w*)\b",
            "good": "up",
            # Sheet1 lists the co-benefit 'employment & economic growth' but NOT SDG 8 for biochar.
            # Mapped to SDG 1 only; add 8 to SDG['listed'] and here if SDG 8 was meant to be included.
            "sdgs": [1],
        },
    },
    "RISK_ITEMS": {
        "production_emissions": {
            "desc": "Emissions from biochar production, such as methane, particulate matter and air pollutants "
                    "from pyrolysis, and greenhouse gas emissions along the supply chain.",
            "kw": r"\b(emission\w*|pyrolysis|PAHs?|polycyclic|particulate|black carbon|methane|air pollut\w*|"
                  r"life[- ]cycle|supply chain)\b",
            "sdgs": [12, 13],
        },
        "unsustainable_biomass_harvest": {
            "desc": "Unsustainable biomass harvest for biochar feedstock causes biodiversity loss and loss of "
                    "carbon stocks, land-use change and competition for land.",
            "kw": r"\b(biomass (?:harvest\w*|extraction|removal|demand|supply)|feedstock (?:availability|competition|sourcing)|"
                  r"deforest\w+|land[- ]use change|land competition|carbon stock loss|biodiversity loss|"
                  r"unsustainabl\w+|residue removal)\b",
            "sdgs": [15, 12],
        },
    },
    "GENERIC_QUERIES": [
        "Biochar application delivers co-benefits for agriculture, soils and livelihoods beyond carbon dioxide removal.",
        "Biochar production and use have additional agronomic, environmental and socio-economic benefits.",
        "Co-benefits and risks of biochar for crop production, soil health, employment and sustainable biomass supply.",
    ],
    "CONTEXT_LEXICONS": {
        "feedstock": (r"\b(wood(?:chips?|y)?|straw|rice (?:husk|straw)|husks?|manure|sewage sludge|biosolids|bagasse|"
                      r"corn stover|crop residues?|forest residues?|bamboo|coconut|nut shells?|poultry litter|digestate|"
                      r"green waste|woody biomass|hardwood|softwood|agricultural (?:waste|residues?)|food waste|algae)\b"),
        "pyrolysis_conditions": (r"\b(?:slow|fast|flash) pyrolysis\b|\bgasification\b|\bhydrothermal carbonization\b|"
                                 r"\btorrefaction\b|\d{3}(?:\s?[-–]\s?\d{3})?\s?°\s?C"),
        "application_rates": _RATE_PER_HA + r"|\d+(?:\.\d+)?\s?%\s?(?:w/w|wt|by weight)",
        "crops": _CROPS,
    },
    "SDG": {
        "listed": [1, 2, 12, 13, 15],          # Sheet1 row 14 'SDGs'
        "from_risks_row": [],
    },
}

STUDY_TYPES = {
    "field trial": r"field (?:trial|experiment|study|scale|conditions)|field-scale|in the field",
    "mesocosm/pot/greenhouse": r"mesocosm|pot (?:experiment|trial|study)|greenhouse|glasshouse",
    "laboratory/incubation": r"laborator\w+|incubation|column experiment|batch experiment|microcosm",
    "modelling": r"model(?:l)?ing|simulation|earth system model|process-based model|numerical model",
    "review/meta-analysis": r"\breview\b|meta-analys\w+|systematic|synthesis|perspective",
    "LCA/techno-economic": r"life[- ]cycle|\bLCA\b|techno-?economic|cost[- ]benefit|economic analysis",
}

# Result extraction: direction words and quantities.
UP_RE = re.compile(r"\b(increas\w*|enhanc\w*|improv\w*|rais\w*|boost\w*|higher|greater|elevat\w*|rose|"
                   r"gain\w*|stimulat\w*|promot\w*)\b", re.I)
DOWN_RE = re.compile(r"\b(decreas\w*|reduc\w*|lower\w*|declin\w*|mitigat\w*|suppress\w*|diminish\w*|"
                     r"dropp\w*|curb\w*|limit\w*|minimi[sz]\w*|less|fewer|offset\w*)\b", re.I)
NONE_RE = re.compile(r"\b(no (?:significant |statistically significant |measurable |clear )?"
                     r"(?:effects?|changes?|differences?|impacts?|increases?|decreases?)|"
                     r"not (?:significantly |statistically )?(?:affect\w*|chang\w*|differ\w*|increas\w*|alter\w*)|"
                     r"did not|unaffected|without (?:any )?(?:significant )?(?:effects?|impacts?))\b", re.I)

_NUM = r"\d+(?:[.,]\d+)?"
_MINUS = r"[-−–‐‑⁻]"
_PERHA = r"(?:\s?CO2e?)?\s?ha" + _MINUS + r"?\s?1(?:\s?(?:yr|y|year)" + _MINUS + r"?\s?1)?"
_UNITS = (r"(?:%|percent(?:age points?)?|(?:t|Mg|kg|g)" + _PERHA + r"|(?:t|Mg|kg)\s?/\s?ha|"
          r"g\s?kg" + _MINUS + r"?\s?1|mg\s?(?:kg|L)" + _MINUS + r"?\s?1|"
          r"t\s?CO2(?:e)?|Gt|Mt|kt|ppm|ppb|years?|yr|days?|months?|°C|pH units?|[µμ]mol|fold|times)")
QUANT_RE = re.compile(r"(?:~|≈|up to |about |approximately |around )?[+" + _MINUS[1:-1] + r"]?" + _NUM +
                      r"(?:\s?±\s?" + _NUM + r")?(?:\s?(?:–|-|to)\s?" + _NUM + r")?\s?" + _UNITS, re.I)
PH_RE = re.compile(r"\bpH\s*(?:of|from|to|by|=)?\s*" + _NUM + r"(?:\s?(?:–|-|to)\s?" + _NUM + r")?", re.I)

ABBREV = ["et al.", "e.g.", "i.e.", "vs.", "Fig.", "Figs.", "approx.", "ca.", "cf.", "Eq.", "No.",
          "Dr.", "spp.", "sp.", "var.", "St.", "Inc.", "Ltd."]
BOILERPLATE_RE = re.compile(r"(©|\(c\)\s*\d{4}|all rights reserved|published by|elsevier|"
                            r"springer nature|creative commons|licen[sc]e)", re.I)

PHRASE_STOP = set(ENGLISH_STOP_WORDS) | {
    "study", "studies", "results", "result", "paper", "article", "here", "show", "shows", "shown", "found",
    "using", "used", "use", "based", "also", "however", "may", "can", "could", "well", "due", "within",
    "across", "among", "thus", "therefore", "potential", "potentially", "approach", "approaches",
    "significantly", "significant", "new", "novel", "key", "various", "different", "several", "important",
    "et", "al", "highlight", "highlights", "provide", "provides", "suggest", "suggests", "demonstrate",
}
CLUSTER_STOP = list(PHRASE_STOP | {
    "biochar", "pyrolysis", "biomass", "benefits", "benefit", "carbon", "dioxide",
    "removal", "cdr", "co2", "cobenefits", "increase", "increased", "reduce", "reduced"})
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-\+/']*[A-Za-z0-9\+]|[A-Za-z]|\d+(?:\.\d+)?%?")


import sys

# Add the folder where 'cobenefit_configs.py' is stored
sys.path.append("A:/school/NTU/ES3008/sbert files/cobenefits")

from cobenefit_configs import load_config
METHOD = "biochar"    # "biochar" | "oae" | "ifm" | "ar"
_CFG = load_config(METHOD)
TAXONOMY, RISK = _CFG["TAXONOMY"], _CFG["RISK"]
GENERIC_QUERIES, CONTEXT_LEXICONS = _CFG["GENERIC_QUERIES"], _CFG["CONTEXT_LEXICONS"]
CAT_RE = {c: re.compile(v["kw"], re.I) for c, v in TAXONOMY.items()}
RISK_RE = re.compile(RISK["kw"], re.I)
LEXICON_RE = re.compile("|".join(["(?:" + v["kw"] + ")" for v in TAXONOMY.values()]
                                        + list(CONTEXT_LEXICONS.values())), re.I)

# =============================================================================
# 1. EMBEDDING BACKENDS
# =============================================================================
class SBERT:
    """Frozen pretrained Sentence-BERT encoder (the real thing; use this)."""

    def __init__(self, model_name):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("sentence-transformers is not installed.  Run:  pip install sentence-transformers")
        self.model = SentenceTransformer(model_name)

    def fit(self, corpus):  # no-op, kept so both backends share an interface
        return self

    def encode(self, texts, batch_size=64):
        texts = list(texts)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        return np.asarray(self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                            show_progress_bar=len(texts) > 200), dtype=np.float32)


class TfidfSVD:
    """Offline FALLBACK for debugging the pipeline without a model download.
    Lexical, not semantic - do NOT use for real results."""

    def __init__(self, dims=200):
        self.dims = dims

    def fit(self, corpus):
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(corpus)
        k = max(2, min(self.dims, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(k, random_state=0).fit(X)
        return self

    def encode(self, texts, batch_size=64):
        texts = list(texts)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        Z = self.svd.transform(self.vec.transform(texts))
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        return (Z / np.maximum(n, 1e-9)).astype(np.float32)


# =============================================================================
# 2. TEXT UTILITIES
# =============================================================================
def clean_abstract(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^\s*abstract[:.\s]+", "", text, flags=re.I)
    text = re.sub(r"\s*(©|\(c\)\s*\d{4}).*$", "", text, flags=re.S)  # trailing copyright block
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower().startswith("[no abstract"):
        return ""
    return text


def split_sentences(text):
    text = clean_abstract(text)
    if not text:
        return []
    t = text
    for a in ABBREV:
        t = t.replace(a, a.replace(".", "<DOT>"))
    t = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", t)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[“\"'])", t)
    sents = [p.replace("<DOT>", ".").strip() for p in parts]
    return [s for s in sents if len(s.split()) >= 5 and not BOILERPLATE_RE.search(s)]


def unique_join(items, sep=" | "):
    seen, out = set(), []
    for x in items:
        k = str(x).lower()
        if k not in seen:
            seen.add(k)
            out.append(str(x))
    return sep.join(out)


# =============================================================================
# 3. STAGE 1: LOAD, SPLIT, EMBED, RETRIEVE
# =============================================================================

# Geographic extraction from Scopus affiliation and paper title/abstract.
# ISO country names are embedded so the script does not need an extra package.
COUNTRY_NAMES = ['South Georgia and the South Sandwich Islands', 'Saint Helena, Ascension and Tristan da Cunha', "Korea, Democratic People's Republic of", 'Congo, The Democratic Republic of the', 'United States Minor Outlying Islands', 'Heard Island and McDonald Islands', 'Venezuela, Bolivarian Republic of', 'Bonaire, Sint Eustatius and Saba', "Lao People's Democratic Republic", 'Saint Vincent and the Grenadines', 'Bolivia, Plurinational State of', 'Micronesia, Federated States of', 'British Indian Ocean Territory', 'Holy See (Vatican City State)', 'Tanzania, United Republic of', 'French Southern Territories', 'Falkland Islands (Malvinas)', 'Saint Martin (French part)', 'Iran, Islamic Republic of', 'Saint Pierre and Miquelon', 'Sint Maarten (Dutch part)', 'Taiwan, Province of China', 'Central African Republic', 'Northern Mariana Islands', 'Turks and Caicos Islands', 'Cocos (Keeling) Islands', 'Virgin Islands, British', 'Bosnia and Herzegovina', 'Svalbard and Jan Mayen', 'Saint Kitts and Nevis', 'Sao Tome and Principe', 'United Arab Emirates', 'Moldova, Republic of', 'Syrian Arab Republic', 'Virgin Islands, U.S.', 'Antigua and Barbuda', 'Palestine, State of', 'Trinidad and Tobago', 'Dominican Republic', 'Korea, Republic of', 'Russian Federation', 'Brunei Darussalam', 'Equatorial Guinea', 'Wallis and Futuna', 'Saint Barthélemy', 'Christmas Island', 'Marshall Islands', 'Papua New Guinea', 'French Polynesia', 'North Macedonia', 'Solomon Islands', 'American Samoa', 'Cayman Islands', 'Western Sahara', 'United Kingdom', 'Norfolk Island', 'Åland Islands', 'Bouvet Island', "Côte d'Ivoire", 'Faroe Islands', 'Guinea-Bissau', 'French Guiana', 'Liechtenstein', 'New Caledonia', 'United States', 'Burkina Faso', 'Cook Islands', 'Saudi Arabia', 'Sierra Leone', 'Turkmenistan', 'South Africa', 'Afghanistan', 'Switzerland', 'Isle of Man', 'Saint Lucia', 'Netherlands', 'New Zealand', 'Philippines', 'Puerto Rico', 'El Salvador', 'South Sudan', 'Timor-Leste', 'Antarctica', 'Azerbaijan', 'Bangladesh', 'Cabo Verde', 'Costa Rica', 'Guadeloupe', 'Kazakhstan', 'Kyrgyzstan', 'Luxembourg', 'Madagascar', 'Montenegro', 'Mozambique', 'Mauritania', 'Montserrat', 'Martinique', 'San Marino', 'Seychelles', 'Tajikistan', 'Uzbekistan', 'Argentina', 'Australia', 'Gibraltar', 'Greenland', 'Guatemala', 'Hong Kong', 'Indonesia', 'Sri Lanka', 'Lithuania', 'Mauritius', 'Nicaragua', 'Singapore', 'Anguilla', 'Bulgaria', 'Barbados', 'Botswana', 'Cameroon', 'Colombia', 'Djibouti', 'Dominica', 'Ethiopia', 'Guernsey', 'Honduras', 'Cambodia', 'Kiribati', 'Maldives', 'Mongolia', 'Malaysia', 'Pakistan', 'Pitcairn', 'Portugal', 'Paraguay', 'Suriname', 'Slovakia', 'Slovenia', 'Eswatini', 'Thailand', 'Viet Nam', 'Zimbabwe', 'Albania', 'Andorra', 'Armenia', 'Austria', 'Burundi', 'Belgium', 'Bahrain', 'Bahamas', 'Belarus', 'Bermuda', 'Comoros', 'Curaçao', 'Czechia', 'Germany', 'Denmark', 'Algeria', 'Ecuador', 'Eritrea', 'Estonia', 'Finland', 'Georgia', 'Grenada', 'Croatia', 'Hungary', 'Ireland', 'Iceland', 'Jamaica', 'Lebanon', 'Liberia', 'Lesotho', 'Morocco', 'Myanmar', 'Mayotte', 'Namibia', 'Nigeria', 'Réunion', 'Romania', 'Senegal', 'Somalia', 'Tokelau', 'Tunisia', 'Türkiye', 'Ukraine', 'Uruguay', 'Vanuatu', 'Angola', 'Belize', 'Brazil', 'Bhutan', 'Canada', 'Cyprus', 'France', 'Guinea', 'Gambia', 'Greece', 'Guyana', 'Israel', 'Jersey', 'Jordan', 'Kuwait', 'Latvia', 'Monaco', 'Mexico', 'Malawi', 'Norway', 'Panama', 'Poland', 'Rwanda', 'Serbia', 'Sweden', 'Tuvalu', 'Uganda', 'Zambia', 'Aruba', 'Benin', 'Chile', 'China', 'Congo', 'Egypt', 'Spain', 'Gabon', 'Ghana', 'Haiti', 'India', 'Italy', 'Japan', 'Kenya', 'Libya', 'Macao', 'Malta', 'Niger', 'Nepal', 'Nauru', 'Palau', 'Qatar', 'Sudan', 'Tonga', 'Samoa', 'Yemen', 'Cuba', 'Fiji', 'Guam', 'Iraq', 'Mali', 'Niue', 'Oman', 'Peru', 'Chad', 'Togo']
COUNTRY_ALIASES = {
    "USA": "United States", "U.S.A.": "United States", "US": "United States",
    "United States of America": "United States", "UK": "United Kingdom",
    "U.K.": "United Kingdom", "Britain": "United Kingdom", "Great Britain": "United Kingdom",
    "Republic of Korea": "Korea, Republic of", "South Korea": "Korea, Republic of",
    "North Korea": "Korea, Democratic People's Republic of",
    "Russia": "Russian Federation", "Syria": "Syrian Arab Republic",
    "Iran": "Iran, Islamic Republic of", "Tanzania": "Tanzania, United Republic of",
    "Vietnam": "Viet Nam", "Bolivia": "Bolivia, Plurinational State of",
    "Venezuela": "Venezuela, Bolivarian Republic of", "Moldova": "Moldova, Republic of",
    "Laos": "Lao People's Democratic Republic", "Brunei": "Brunei Darussalam",
    "Taiwan": "Taiwan, Province of China", "Czech Republic": "Czechia",
    "Ivory Coast": "Côte d'Ivoire", "Cape Verde": "Cabo Verde",
    "The Netherlands": "Netherlands", "The Gambia": "Gambia",
}
# Match common/short aliases first, then official country names, longest first.
_COUNTRY_PATTERNS = [(name, re.compile(r"(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])", re.I))
                     for name in sorted(set(COUNTRY_NAMES + list(COUNTRY_ALIASES)), key=len, reverse=True)]
_REGION_PATTERNS = {
    "Africa": r"\bAfrica(n)?\b", "Asia": r"\bAsia(n)?\b",
    "Europe": r"\bEurope(an)?\b", "North America": r"\bNorth America(n)?\b",
    "South America": r"\bSouth America(n)?\b", "Central America": r"\bCentral America(n)?\b",
    "Latin America": r"\bLatin America(n)?\b", "Caribbean": r"\bCaribbean\b",
    "Oceania": r"\bOceania(n)?\b", "Australia": r"\bAustralia(n)?\b",
    "Middle East": r"\bMiddle East(ern)?\b", "Southeast Asia": r"\bSouth[- ]?east Asia(n)?\b",
    "East Asia": r"\bEast Asia(n)?\b", "South Asia": r"\bSouth Asia(n)?\b",
    "Sub-Saharan Africa": r"\bSub[- ]Saharan Africa(n)?\b",
    "Mediterranean": r"\bMediterranean\b", "Arctic": r"\bArctic\b",
    "Antarctica": r"\bAntarctica(n)?\b", "tropics": r"\btropics?\b|\btropical\b",
    "temperate regions": r"\btemperate (?:regions?|zones?|climates?|soils?)\b",
}

def canonical_country(name):
    """Map a matched country name/alias to one stable label."""
    return COUNTRY_ALIASES.get(name, name)

def extract_countries(text):
    """Return unique country names explicitly mentioned in text; not geographic inference."""
    if not isinstance(text, str) or not text.strip():
        return ""
    found = []
    for name, pattern in _COUNTRY_PATTERNS:
        if pattern.search(text):
            canonical = canonical_country(name)
            if canonical not in found:
                found.append(canonical)
    return "; ".join(found)

def first_affiliation_country(affiliations):
    """Country at the end of the first semicolon-separated Scopus affiliation."""
    if not isinstance(affiliations, str) or not affiliations.strip():
        return "Not specified"
    first = affiliations.split(";")[0].strip()
    # Most Scopus affiliations end with ', Country'; preserve multiword country names.
    candidates = []
    for name, pattern in _COUNTRY_PATTERNS:
        if pattern.search(first):
            candidates.append((pattern.search(first).end(), canonical_country(name)))
    if candidates:
        # Require the country match to be near the end, avoiding city/institution mentions.
        end, country = max(candidates, key=lambda item: item[0])
        tail = first[end:].strip(" .)")
        if not tail or re.fullmatch(r"(?:,?\s*(?:the|of))?", tail, re.I):
            return country
        # Country is conventionally the final comma-delimited item.
        last_piece = first.rsplit(",", 1)[-1].strip().rstrip(".")
        for name, pattern in _COUNTRY_PATTERNS:
            if pattern.fullmatch(last_piece):
                return canonical_country(name)
        return country
    return "Not specified"

def extract_study_regions(text):
    """Find broad region descriptors explicitly mentioned in title/abstract."""
    if not isinstance(text, str):
        return ""
    found = [region for region, pattern in _REGION_PATTERNS.items()
             if re.search(pattern, text, re.I)]
    return "; ".join(found)


def load_papers(path):
    df = pd.read_csv(path)
    need = {"EID", "Title", "Abstract"}
    if not need.issubset(df.columns):
        sys.exit(f"Input CSV must contain columns {sorted(need)}; found {list(df.columns)}")
    df = df.drop_duplicates(subset="EID").reset_index(drop=True)
    for col in ["DOI", "Year", "Authors", "Author Keywords", "Affiliations"]:
        if col not in df.columns:
            df[col] = np.nan
    return df


def build_sentence_table(papers):
    rows = []
    for _, p in papers.iterrows():
        sents = split_sentences(p["Abstract"])
        rows.append(dict(EID=p["EID"], sent_idx=-1, text=str(p["Title"]), is_title=True))
        for i, s in enumerate(sents):
            rows.append(dict(EID=p["EID"], sent_idx=i, text=s, is_title=False))
    return pd.DataFrame(rows)


def load_gold_sentences(xlsx_path, sheet="Sources (Training dataset)"):
    """Hand-labelled co-benefit sentences (column I where Topic contains 'Co-benefits')."""
    raw = pd.read_excel(xlsx_path, sheet_name=sheet, skiprows=2)
    raw = raw.iloc[:, :11]
    raw.columns = ["id", "authors", "title", "year", "doi", "mechanism", "topic", "keywords",
                   "sentences", "paper_kw", "notes"][:raw.shape[1]]
    raw = raw[raw["topic"].astype(str).str.contains("co-benefit", case=False, na=False)]
    out = []
    for cell in raw["sentences"].dropna():
        for piece in re.split(r"['\"]\s*['\"]|\n", str(cell)):
            piece = piece.strip(" '\"")
            if len(piece.split()) >= 5:
                out.append(piece)
    return list(dict.fromkeys(out))


def retrieve(sent_df, E, queries, min_sim, top_k):
    """queries: dict(name -> (kind, embedding_matrix_row))"""
    names = [q[0] for q in queries]
    Q = np.vstack([q[1] for q in queries])
    S = E @ Q.T
    sent_df = sent_df.copy()
    sent_df["retrieval_score"] = S.max(axis=1)
    sent_df["best_query"] = [names[j] for j in S.argmax(axis=1)]

    keep = []
    body = sent_df[~sent_df["is_title"]]
    for eid, g in body.groupby("EID", sort=False):
        g = g.sort_values("retrieval_score", ascending=False)
        hit = g[g["retrieval_score"] >= min_sim].head(top_k)
        if hit.empty:  # keep the single best sentence, flagged, so no paper is silently empty
            hit = g.head(1).assign(below_threshold=True)
        else:
            hit = hit.assign(below_threshold=False)
        keep.append(hit)
    ret = pd.concat(keep) if keep else pd.DataFrame()

    # context sentences
    lookup = {(r.EID, r.sent_idx): r.text for r in sent_df.itertuples()}
    ret["context_prev"] = [lookup.get((e, i - 1), "") if i > 0 else "" for e, i in zip(ret["EID"], ret["sent_idx"])]
    ret["context_next"] = [lookup.get((e, i + 1), "") for e, i in zip(ret["EID"], ret["sent_idx"])]
    return sent_df, ret.sort_values(["EID", "retrieval_score"], ascending=[True, False])


# =============================================================================
# 4. STAGE 2: PHRASES, RESULTS, CONTEXT
# =============================================================================
def candidate_phrases(sentence, max_n=3):
    cands = []
    for chunk in re.split(r"[,;:()\[\]“”\"]", sentence):
        toks = TOKEN_RE.findall(chunk)
        for i in range(len(toks)):
            for n in range(1, max_n + 1):
                g = toks[i:i + n]
                if len(g) < n:
                    continue
                first, last = g[0].lower(), g[-1].lower()
                if first in PHRASE_STOP or last in PHRASE_STOP:
                    continue
                if re.fullmatch(r"\d+(?:\.\d+)?%?", g[0]) or re.fullmatch(r"\d+(?:\.\d+)?%?", g[-1]):
                    continue
                if n == 1 and not (len(g[0]) >= 4 or any(c.isupper() for c in g[0][1:])):
                    continue
                cands.append(" ".join(g))
    return list(dict.fromkeys(cands))


def extract_key_phrases(texts, text_embs, embedder, top_n=5, lam=0.6, lexicon_boost=0.10):
    """KeyBERT-style: rank candidate n-grams by similarity to the sentence, with
    maximal-marginal-relevance diversification and a small boost for domain terms."""
    cands = [candidate_phrases(t) for t in texts]
    uniq = sorted({p.lower() for c in cands for p in c})
    if not uniq:
        return [[] for _ in texts]
    PE = embedder.encode(uniq)
    idx = {p: i for i, p in enumerate(uniq)}
    out = []
    for c, e in zip(cands, text_embs):
        if not c:
            out.append([])
            continue
        ids = [idx[p.lower()] for p in c]
        rel = PE[ids] @ e + np.array([lexicon_boost if LEXICON_RE.search(p) else 0.0 for p in c])
        chosen = []
        remaining = list(range(len(c)))
        while remaining and len(chosen) < top_n:
            if chosen:
                red = (PE[[ids[j] for j in remaining]] @ PE[[ids[j] for j in chosen]].T).max(axis=1)
            else:
                red = np.zeros(len(remaining))
            mmr = lam * rel[remaining] - (1 - lam) * red
            best = remaining[int(np.argmax(mmr))]
            chosen.append(best)
            remaining.remove(best)
        phrases = [c[j] for j in chosen]
        # drop phrases fully contained in a longer chosen phrase
        phrases = [p for p in phrases if not any(p != q and p.lower() in q.lower() for q in phrases)]
        out.append(phrases)
    return out


def split_clauses(sentence):
    parts = re.split(r";|:\s|\bwhile\b|\bwhereas\b|\bbut\b|\bhowever\b|,\s+and\s+|,\s+with\s+", sentence)
    return [p.strip() for p in parts if len(p.split()) >= 3]


TECH_NAME_RE = re.compile(r"\benhanced (?:rock |silicate |basalt |carbonate |mineral )?weathering\b|\bERW\b|"
                          r"\benhanced (?:rock|silicate|basalt) (?:dust|powder)\b", re.I)


def direction_of(clause):
    clause = TECH_NAME_RE.sub(" ", clause)  # 'enhanced weathering' is the method, not an increase
    if NONE_RE.search(clause):
        return "no_effect"
    up, down = bool(UP_RE.search(clause)), bool(DOWN_RE.search(clause))
    if up and not down:
        return "increase"
    if down and not up:
        return "decrease"
    if up and down:  # "reduced nitrate leaching and improved yield": take the first cue
        u, d = UP_RE.search(clause).start(), DOWN_RE.search(clause).start()
        return "increase" if u < d else "decrease"
    return "unspecified"


def direction_near(clause, pos):
    """Direction cue closest to the outcome term at character position `pos`
    (cues just before the term are preferred over cues after it)."""
    clause = TECH_NAME_RE.sub(lambda m: " " * len(m.group(0)), clause)
    if NONE_RE.search(clause):
        return "no_effect"
    cues = [(m.start(), "increase") for m in UP_RE.finditer(clause)] + \
           [(m.start(), "decrease") for m in DOWN_RE.finditer(clause)]
    if not cues:
        return "unspecified"
    return min(cues, key=lambda c: abs(c[0] - pos) + (10 if c[0] > pos else 0))[1]


def support_label(category, direction):
    good = TAXONOMY[category]["good"] if category in TAXONOMY else None
    if direction == "no_effect":
        return "no_effect"
    if good is None or direction == "unspecified":
        return "unclear"
    return "supports" if (direction == "increase") == (good == "up") else "contradicts"


def extract_results(eid, sent_idx, sentence):
    """One record per (clause, outcome category) that has an outcome term AND
    (a direction cue or a number)."""
    recs = []
    for clause in split_clauses(sentence):
        quants = [m.group(0).strip() for m in QUANT_RE.finditer(clause)] + \
                 [m.group(0).strip() for m in PH_RE.finditer(clause)]
        d_any = direction_of(clause)
        if d_any == "unspecified" and not quants:
            continue
        for cat, rx in list(CAT_RE.items()) + [("risk_tradeoff", RISK_RE)]:
            m = rx.search(clause)
            if m:
                d = direction_near(clause, m.start())
                recs.append(dict(EID=eid, sent_idx=sent_idx, category=cat, outcome_term=m.group(0),
                                 direction=d, quantities=unique_join(quants), clause=clause,
                                 vs_cobenefit=support_label(cat, d) if cat != "risk_tradeoff" else "risk"))
    return recs


def paper_context(title, abstract):
    text = f"{title}. {abstract}" if isinstance(abstract, str) else str(title)
    ctx = {name: unique_join([m.group(0).lower() for m in re.finditer(rx, text, re.I)])
           for name, rx in CONTEXT_LEXICONS.items()}
    ctx["study_types"] = unique_join([k for k, rx in STUDY_TYPES.items() if re.search(rx, text, re.I)])
    ctx["risk_terms"] = unique_join([m.group(0).lower() for m in RISK_RE.finditer(text)])
    return ctx


def llm_extract(title, sentences, model="claude-sonnet-5-5"):
    """OPTIONAL: LLM structured extraction on the retrieved sentences only."""
    try:
        import anthropic
    except ImportError:
        sys.exit("pip install anthropic   (needed for --use_llm)")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    cats = ", ".join(TAXONOMY) + ", other:<short_name>"
    prompt = (
        "You extract co-benefit evidence from enhanced rock weathering (ERW) papers.\n"
        f"Title: {title}\nSentences:\n" + "\n".join(f"- {s}" for s in sentences) + "\n\n"
        "Return ONLY JSON: {\"findings\":[{\"category\": one of [" + cats + "], "
        "\"phrase\": exact words copied from the sentences, \"direction\": \"increase|decrease|no_effect|unspecified\", "
        "\"quantity\": string or null, \"supporting_sentence\": string}]}. "
        "Copy phrases verbatim. If there is no co-benefit evidence return {\"findings\":[]}."
    )
    msg = client.messages.create(model=model, max_tokens=1200, messages=[{"role": "user", "content": prompt}])
    txt = msg.content[0].text
    try:
        data = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
    except Exception:
        return []
    blob = " ".join(sentences).lower()
    for f in data.get("findings", []):
        f["verbatim"] = str(f.get("phrase", "")).lower() in blob
    return data.get("findings", [])


# =============================================================================
# 5. STAGE 3: CATEGORISATION + DISCOVERY
# =============================================================================
def categorise_papers(papers, sent_df, S_cat, S_risk, cats, cat_hi, cat_lo):
    """Paper-level multi-label assignment from ALL sentences + title.
    assigned = (max SBERT similarity >= cat_hi) OR (>= cat_lo AND a keyword hit)."""
    long_rows = []
    for eid, g in sent_df.groupby("EID", sort=False):
        pos = np.where(sent_df["EID"].values == eid)[0]
        texts = sent_df["text"].values[pos]
        for j, c in enumerate(cats):
            sims = S_cat[pos, j]
            k = int(np.argmax(sims))
            kw_hits = int(sum(bool(CAT_RE[c].search(t)) for t in texts))
            smax = float(sims[k])
            assigned = (smax >= cat_hi) or (smax >= cat_lo and kw_hits > 0)
            long_rows.append(dict(EID=eid, category=c, sim_max=round(smax, 3), kw_hits=kw_hits,
                                  assigned=assigned, evidence_sentence=texts[k]))
        rsims = S_risk[pos]
        rk = int(np.argmax(rsims))
        rkw = int(sum(bool(RISK_RE.search(t)) for t in texts))
        rmax = float(rsims[rk])
        long_rows.append(dict(EID=eid, category="risk_tradeoff", sim_max=round(rmax, 3), kw_hits=rkw,
                              assigned=(rmax >= cat_hi) or (rmax >= cat_lo and rkw > 0),
                              evidence_sentence=texts[rk]))
    return pd.DataFrame(long_rows)


def discover_categories(ret, E_all, sent_df, S_cat, cats, other_thr, cluster_dist, min_size, max_keep=8):
    """Cluster retrieved co-benefit sentences that fit NONE of the predefined categories
    well, then name each cluster by its most characteristic terms."""
    from sklearn.cluster import AgglomerativeClustering
    pos_of = {(r.EID, r.sent_idx): i for i, r in enumerate(sent_df.itertuples())}
    idx = [pos_of[(e, i)] for e, i in zip(ret["EID"], ret["sent_idx"])]
    best_pre = S_cat[idx].max(axis=1)
    pool = ret.assign(_pos=idx, best_predefined=best_pre)
    pool = pool[(pool["best_predefined"] < other_thr) & (~pool["below_threshold"])]
    if len(pool) < max(2, min_size):
        return pd.DataFrame(), pd.DataFrame()
    X = E_all[pool["_pos"].values]
    labels = AgglomerativeClustering(n_clusters=None, distance_threshold=cluster_dist,
                                     metric="cosine", linkage="average").fit_predict(X)
    pool = pool.assign(cluster=labels)
    keep = []
    for cl, g in pool.groupby("cluster"):
        if len(g) >= min_size and g["EID"].nunique() >= 2:
            keep.append(cl)
    keep = sorted(keep, key=lambda c: -pool[pool["cluster"] == c]["EID"].nunique())[:max_keep]
    pool = pool[pool["cluster"].isin(keep)]
    if pool.empty:
        return pd.DataFrame(), pd.DataFrame()
    docs = pool.groupby("cluster")["text"].apply(lambda s: " ".join(s))
    vec = TfidfVectorizer(stop_words=CLUSTER_STOP, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    M = vec.fit_transform(docs.values)
    terms = np.array(vec.get_feature_names_out())
    names = {}
    for row, cl in enumerate(docs.index):
        top = terms[np.argsort(-M[row].toarray().ravel())[:3]]
        names[cl] = "discovered: " + " / ".join(top)
    pool["discovered_category"] = pool["cluster"].map(names)
    summary = (pool.groupby("discovered_category")
               .agg(n_sentences=("text", "size"), n_papers=("EID", "nunique"),
                    example_sentences=("text", lambda s: " || ".join(list(s)[:3])))
               .reset_index().sort_values("n_papers", ascending=False))
    return pool[["EID", "sent_idx", "text", "best_predefined", "discovered_category"]], summary


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="A:/school/NTU/ES3008/abstract csv/biochar_cobenefits.csv")
    ap.add_argument("--outdir", default="A:/school/NTU/ES3008/sbert files/cobenefits/biochar_cobenefits_results")
    ap.add_argument("--backend", choices=["sbert", "tfidf"], default="sbert",
                    help="'tfidf' is an offline lexical fallback for debugging only")
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--gold_xlsx", default=None, help="optional: your meta-analysis workbook (hand-labelled sentences)")
    ap.add_argument("--gold_sheet", default="Sources (Training dataset)")
    # stage 1
    ap.add_argument("--top_k", type=int, default=3, help="max retrieved sentences per paper")
    ap.add_argument("--min_sim", type=float, default=0.50, help="retrieval similarity threshold")
    # stage 2
    ap.add_argument("--extract_scope", choices=["retrieved", "all"], default="retrieved")
    ap.add_argument("--top_phrases", type=int, default=5)
    ap.add_argument("--use_llm", action="store_true")
    ap.add_argument("--llm_model", default="claude-sonnet-5-5")
    # stage 3
    ap.add_argument("--cat_hi", type=float, default=0.65, help="similarity that alone assigns a category")
    ap.add_argument("--cat_lo", type=float, default=0.55, help="similarity that assigns a category if a keyword also hits")
    ap.add_argument("--other_thr", type=float, default=0.45, help="sentences below this vs every predefined category enter discovery")
    ap.add_argument("--cluster_dist", type=float, default=0.65, help="cosine distance cut for discovery clustering")
    ap.add_argument("--min_cluster", type=int, default=3)
    ap.add_argument("--max_discovered", type=int, default=8, help="max number of discovered sub-categories kept")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cats = list(TAXONOMY)

    # ---------------- load + split ----------------
    papers = load_papers(args.input)
    sent_df = build_sentence_table(papers)
    n_body = int((~sent_df["is_title"]).sum())
    print(f"Loaded {len(papers)} papers -> {n_body} abstract sentences "
          f"({papers['Abstract'].map(lambda x: len(split_sentences(x)) == 0).sum()} papers without usable abstract)")

    # ---------------- embed ----------------
    gold = load_gold_sentences(args.gold_xlsx, args.gold_sheet) if args.gold_xlsx else []
    if gold:
        print(f"Using {len(gold)} hand-labelled co-benefit sentences from {args.gold_xlsx} as extra retrieval queries")

    query_texts = ([TAXONOMY[c]["desc"] for c in cats] + [RISK["desc"]] + GENERIC_QUERIES + gold)
    embedder = SBERT(args.model) if args.backend == "sbert" else TfidfSVD()
    embedder.fit(list(sent_df["text"]) + query_texts)
    print(f"Embedding with backend={args.backend}" + (f" ({args.model})" if args.backend == "sbert" else " [DEBUG ONLY]"))
    E = embedder.encode(sent_df["text"].tolist())
    Q_cat = embedder.encode([TAXONOMY[c]["desc"] for c in cats])
    Q_risk = embedder.encode([RISK["desc"]])[0]
    Q_gen = embedder.encode(GENERIC_QUERIES)
    Q_gold = embedder.encode(gold) if gold else np.zeros((0, Q_cat.shape[1]), dtype=np.float32)

    S_cat = E @ Q_cat.T
    S_risk = E @ Q_risk

    # ---------------- STAGE 1: retrieval ----------------
    queries = ([("taxonomy:" + c, Q_cat[i]) for i, c in enumerate(cats)]
               + [("generic:" + str(i), Q_gen[i]) for i in range(len(Q_gen))]
               + [("gold:" + str(i), Q_gold[i]) for i in range(len(Q_gold))])
    sent_df, ret = retrieve(sent_df, E, queries, args.min_sim, args.top_k)
    for j, c in enumerate(cats):
        sent_df["sim_" + c] = S_cat[:, j]
    meta = papers[["EID", "Title", "Year", "DOI"]]
    ret = ret.merge(meta, on="EID", how="left")
    _pos = {(r.EID, r.sent_idx): i for i, r in enumerate(sent_df.itertuples())}
    ret["top_category"] = [cats[j] for j in S_cat[[_pos[(e, i)] for e, i in zip(ret.EID, ret.sent_idx)]].argmax(axis=1)]
    print(f"STAGE 1: retrieved {len(ret)} sentences for {ret['EID'].nunique()} papers "
          f"({int(ret['below_threshold'].sum())} papers had no sentence above min_sim={args.min_sim}; best one kept & flagged)")

    # ---------------- STAGE 2: extraction ----------------
    scope = ret if args.extract_scope == "retrieved" else \
        sent_df[~sent_df["is_title"]].assign(below_threshold=False).merge(meta, on="EID", how="left")
    pos_of = {(r.EID, r.sent_idx): i for i, r in enumerate(sent_df.itertuples())}
    scope_pos = [pos_of[(e, i)] for e, i in zip(scope["EID"], scope["sent_idx"])]
    scope = scope.assign(key_phrases=[unique_join(p, "; ") for p in
                                      extract_key_phrases(scope["text"].tolist(), E[scope_pos], embedder, args.top_phrases)])
    result_rows = []
    for r in scope.itertuples():
        result_rows += extract_results(r.EID, r.sent_idx, r.text)
    results = pd.DataFrame(result_rows, columns=["EID", "sent_idx", "category", "outcome_term", "direction",
                                                 "quantities", "clause", "vs_cobenefit"])
    results = results.merge(meta, on="EID", how="left")
    scope["quantities"] = [unique_join([m.group(0) for m in QUANT_RE.finditer(t)] +
                                       [m.group(0) for m in PH_RE.finditer(t)]) for t in scope["text"]]
    print(f"STAGE 2: {len(scope)} sentences -> key phrases; {len(results)} result records "
          f"({int((results['quantities'] != '').sum())} with numbers)")

    if args.use_llm:
        llm_rows = []
        for eid, g in ret.groupby("EID"):
            for f in llm_extract(g["Title"].iloc[0], g["text"].tolist(), args.llm_model):
                llm_rows.append(dict(EID=eid, **f))
        llm_df = pd.DataFrame(llm_rows)
        llm_df.to_csv(os.path.join(args.outdir, "llm_findings.csv"), index=False)
        print(f"         LLM extraction: {len(llm_df)} findings "
              f"({int((~llm_df.get('verbatim', pd.Series(dtype=bool))).sum())} phrases not found verbatim -> check)")
    else:
        llm_df = pd.DataFrame()

    # ---------------- STAGE 3: categorisation ----------------
    cat_long = categorise_papers(papers, sent_df, S_cat, S_risk, cats, args.cat_hi, args.cat_lo)
    disc_sent, disc_summary = discover_categories(ret, E, sent_df, S_cat, cats, args.other_thr,
                                                  args.cluster_dist, args.min_cluster, args.max_discovered)

    wide = cat_long.pivot(index="EID", columns="category", values="assigned").reset_index()
    cat_cols = [c for c in cats]
    wide["categories"] = wide.apply(lambda r: "; ".join(c for c in cat_cols if r.get(c)), axis=1)
    wide["has_risk_flag"] = wide.get("risk_tradeoff", False)
    if not disc_sent.empty:
        d = disc_sent.groupby("EID")["discovered_category"].apply(lambda s: "; ".join(sorted(set(s)))).reset_index()
        wide = wide.merge(d, on="EID", how="left")
    else:
        wide["discovered_category"] = np.nan
    wide["n_categories"] = wide["categories"].map(lambda s: len([x for x in s.split("; ") if x]))
    wide.loc[(wide["n_categories"] == 0) & wide["discovered_category"].isna(), "categories"] = "unassigned"

    ctx = pd.DataFrame([dict(
        EID=p.EID,
        **paper_context(p.Title, p.Abstract),
        first_affiliation_country=first_affiliation_country(getattr(p, "Affiliations", "")),
        study_focus_countries=extract_countries(f"{p.Title}. {p.Abstract}"),
        study_focus_regions=extract_study_regions(f"{p.Title}. {p.Abstract}"),
    ) for p in papers.itertuples()])
    ev = (cat_long[cat_long["assigned"]].sort_values("sim_max", ascending=False)
          .groupby("EID").head(3).groupby("EID")
          .apply(lambda g: " || ".join(f"[{c}] {t}" for c, t in zip(g["category"], g["evidence_sentence"])))
          .rename("top_evidence").reset_index())
    papers_out = (papers[["EID", "Authors", "Title", "Year", "DOI", "Document Type"]
                         if "Document Type" in papers else ["EID", "Authors", "Title", "Year", "DOI"]]
                  .merge(wide, on="EID", how="left").merge(ctx, on="EID", how="left").merge(ev, on="EID", how="left"))
    cols = [c for c in ["EID", "Authors", "Title", "Year", "DOI", "Document Type", "categories", "n_categories",
                        "discovered_category", "has_risk_flag", *CONTEXT_LEXICONS,
                        "study_types", "risk_terms", "first_affiliation_country", "study_focus_countries",
                        "study_focus_regions", "top_evidence"] if c in papers_out.columns]
    papers_out = papers_out[cols + [c for c in cat_cols if c in papers_out.columns]]

    # category summary
    rows = []
    for c in cat_cols + ["risk_tradeoff"]:
        sub = cat_long[(cat_long["category"] == c) & cat_long["assigned"]]
        titles = papers.set_index("EID").loc[sub["EID"], "Title"].head(3).tolist()
        rows.append(dict(category=c, n_papers=len(sub), pct_of_papers=round(100 * len(sub) / len(papers), 1),
                         example_titles=" || ".join(titles)))
    cat_summary = pd.DataFrame(rows).sort_values("n_papers", ascending=False)
    if not disc_summary.empty:
        extra = disc_summary.rename(columns={"discovered_category": "category", "n_papers": "n_papers"})
        extra["pct_of_papers"] = (100 * extra["n_papers"] / len(papers)).round(1)
        extra["example_titles"] = extra["example_sentences"]
        cat_summary = pd.concat([cat_summary, extra[["category", "n_papers", "pct_of_papers", "example_titles"]]],
                                ignore_index=True)

    # Geographic summaries. Affiliation country is one value per paper; study-focus
    # countries are explicit country mentions in title/abstract and can be multiple.
    affiliation_summary = (papers_out.groupby("first_affiliation_country", dropna=False)
                           .agg(n_papers=("EID", "nunique")).reset_index()
                           .sort_values("n_papers", ascending=False))
    focus_rows = []
    for row in papers_out[["EID", "study_focus_countries"]].itertuples(index=False):
        for country in str(row.study_focus_countries or "").split("; "):
            if country and country.lower() not in {"nan", "none"}:
                focus_rows.append({"country": country, "EID": row.EID})
    study_country_summary = (pd.DataFrame(focus_rows).groupby("country")
                             .agg(n_papers=("EID", "nunique")).reset_index()
                             .sort_values("n_papers", ascending=False)) if focus_rows else pd.DataFrame(columns=["country", "n_papers"])
    region_rows = []
    for row in papers_out[["EID", "study_focus_regions"]].itertuples(index=False):
        for region in str(row.study_focus_regions or "").split("; "):
            if region and region.lower() not in {"nan", "none"}:
                region_rows.append({"region": region, "EID": row.EID})
    study_region_summary = (pd.DataFrame(region_rows).groupby("region")
                            .agg(n_papers=("EID", "nunique")).reset_index()
                            .sort_values("n_papers", ascending=False)) if region_rows else pd.DataFrame(columns=["region", "n_papers"])

    print(f"STAGE 3: category counts (papers):")
    print(cat_summary[["category", "n_papers", "pct_of_papers"]].to_string(index=False))

   # year, affiliation country, and study country summaries 
    N = len(papers_out)

    # a. Number and % of co-benefit papers published per year
    year_summary = (papers_out.groupby("Year", dropna=False)
                    .agg(n_papers=("EID", "nunique")).reset_index()
                    .sort_values("Year", ascending=False))
    year_summary["pct_of_papers"] = (100 * year_summary["n_papers"] / N).round(1)

    # b. Number and % of co-benefit papers published for each affiliation country
    affiliation_country_summary = (papers_out.groupby("first_affiliation_country", dropna=False)
                                   .agg(n_papers=("EID", "nunique")).reset_index()
                                   .sort_values("n_papers", ascending=False))
    affiliation_country_summary["pct_of_papers"] = (100 * affiliation_country_summary["n_papers"] / N).round(1)

    # c. Number and % of co-benefit papers published for each study country
    study_focus_rows = []
    for row in papers_out[["EID", "study_focus_countries"]].itertuples(index=False):
        for country in str(row.study_focus_countries or "").split("; "):
            if country and country.lower() not in {"nan", "none"}:
                study_focus_rows.append({"country": country, "EID": row.EID})
    
    study_country_summary = (pd.DataFrame(study_focus_rows).groupby("country")
                             .agg(n_papers=("EID", "nunique")).reset_index()
                             .sort_values("n_papers", ascending=False)) if study_focus_rows else pd.DataFrame(columns=["country", "n_papers"])
    study_country_summary["pct_of_papers"] = (100 * study_country_summary["n_papers"] / N).round(1)

    # ---------------- write outputs ----------------

    ret_cols = ["EID", "Title", "Year", "DOI", "sent_idx", "text", "retrieval_score", "best_query", "top_category",
                "below_threshold", "context_prev", "context_next"]
    ret_out = ret[ret_cols].rename(columns={"text": "sentence"})
    scope_out = scope[[c for c in ["EID", "Title", "Year", "DOI", "sent_idx", "text", "retrieval_score",
                                   "key_phrases", "quantities"] if c in scope.columns]].rename(columns={"text": "sentence"})

    outputs = {
        "papers": papers_out,
        "retrieved_sentences": ret_out,
        "phrases_per_sentence": scope_out,
        "results": results,
        "paper_category_long": cat_long.merge(meta, on="EID", how="left"),
        "category_summary": cat_summary,
        "year_summary": year_summary,
        "affiliation_country_summary": affiliation_summary,
        "study_country_summary": study_country_summary,
        "study_region_summary": study_region_summary,
        "discovered_clusters": disc_summary if not disc_summary.empty else pd.DataFrame(),
    }
    if not llm_df.empty:
        outputs["llm_findings"] = llm_df
    for name, df in outputs.items():
        df.to_csv(os.path.join(args.outdir, f"biochar_cobenefits_{name}.csv"), index=False)
    xlsx = os.path.join(args.outdir, "biochar_cobenefits_results.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for name, df in outputs.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = cat_summary.sort_values("n_papers")
        fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(s))))
        ax.barh(s["category"], s["n_papers"], color=["#b45f06" if c == "risk_tradeoff" else "#2e75b6" for c in s["category"]])
        ax.set_xlabel("number of papers"); ax.set_title("Biochar co-benefit sub-categories (papers can have several)")
        plt.tight_layout(); plt.savefig(os.path.join(args.outdir, "category_counts.png"), dpi=200)
    except Exception as e:
        print("(plot skipped:", e, ")")

    print(f"\nDone. Results in ./{args.outdir}/  (open biochar_cobenefits_results.xlsx)")
    print("Next: read ~30 rows of 'retrieved_sentences' and 'paper_category_long', then tune "
          "--min_sim / --cat_hi / --cat_lo (see notes).")


if __name__ == "__main__":
    main()
