# -*- coding: utf-8 -*-
"""
cobenefit_configs.py
====================
Config blocks for the CO-BENEFITS pipeline, one per CDR method, built from the
'Sheet1' tab of Meta-analysis_Keywords.xlsx:

    BLOCK 1  CONFIG_BIOCHAR      BLOCK 3  CONFIG_IFM  (improved forest management)
    BLOCK 2  CONFIG_OAE          BLOCK 4  CONFIG_AR   (afforestation / reforestation)
    (+ SDG_ONLY_CONFIGS for ERW and DACCS, used only by the SDG-mapping script)

Each block is self-contained.  A block has:
    TAXONOMY         co-benefit sub-categories from Sheet1  ->  desc / kw / good / sdgs
    RISK_ITEMS       the "risks" row of Sheet1              ->  desc / kw / sdgs
    GENERIC_QUERIES  "this sentence is about co-benefits" queries (retrieval only)
    CONTEXT_LEXICONS study-context regexes (these become extra columns in the 'papers' tab)
    SDG              the SDG numbers listed for the method in Sheet1

    desc : what SBERT compares sentences to          
    kw   : keyword regex (lowers the similarity needed)
    good : "up" / "down" / None = which direction of change SUPPORTS the co-benefit
           (None where direction is ambiguous, e.g. 'mitigating acidification' = a decrease)
    sdgs : SDGs this co-benefit/risk is linked to.  Every number MUST come from the method's
           own SDG list in Sheet1 (checked on import).  My choices - edit freely.

Anything marked  ADDED  is NOT in Sheet1 (Sheet1 has no risks row for AR and IFM).

There is no need to run this script. Just make sure it's open when running each co-benefit pipeline. 

The expanded taxonomy (list of 20 general co-benefits) were used to identify co-benefits from 
biochar, ERW, OAE, AR, and IFM publications. Only the pre-defined co-benefit taxonomy was used
for DACCS due for higher SBERT accuracy. Should pre-defined taxonomies be preferred, toggle on/off
lines 824-853.

"""
import re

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

# List of 20 general co-benefits across CDR methods 

EXPANDED_TAXONOMY = {
    "crop_yield_growth": {
        "desc": "Increases in crop yield, plant growth, biomass production, and agricultural productivity.",
        "kw": r"\b(crop yields?|yields?|grain|harvest\w*|biomass production|plant growth|(?:plant|agri\w*) productivity|agronom\w+|"
              r"shoot|root growth|plant biomass|crop (?:growth|production|performance)|productivity)\b",
        "good": "up",
        "sdgs": [1, 2],
    },
    "soil_health_fertility": {
        "desc": "Improved soil health, fertility, soil pH, acidity, liming effect, cation exchange capacity, soil structure and stability, and water retention.",
        "kw": r"\b(soil fertility|soil quality|soil health|cation exchange|\bCEC\b|nutrient (?:retention|availability)|soil (?:structure|nutrients?|biota)|"
              r"water[- ]holding|(?:runoff|\w*-water) retention|soil pH|liming|lime|microbial|soil structure|(?:low\w*|reduc\w*) bulk density|soil amendment|"
              r"base saturation|aggregat\w+|soil (?:stabili[sz]\w*|conservation))\b",
        "good": "up",
        "sdgs": [2, 15],
    },
    "employment_livelihoods": {
        "desc": "Job creation, income generation, work conditions, local livelihoods, rural development, timber revenue, and economic growth.",
        "kw": r"\b(employ\w+|jobs?|job creation|income|livelihood\w*|economic (?:growth|benefit\w*|opportunit\w+|development)|revenue|smallholder|co-?products?|bio-?oil|"
              r"syngas|bioenergy|waste (?:biomass|valori\w+)|cost[- ]effective\w*|community forest\w*|local communit\w+|wages?|timber (?:revenue|income)|"
              r"non-timber|carbon (?:credits?|revenue|finance|market)|payments? for ecosystem services|\bPES\b|agroforestry|(?:low|no) poverty|workforce|"
              r"labou?r market|local econom\w*|regional development|investment|business opportunit\w*|new markets?|industrial growth|value chain|skills development)\b",
        "good": "up",
        "sdgs": [1, 8],
    },
    "biodiversity_terrestrial_ecosystems": {
        "desc": "Enhanced biodiversity, species richness, habitat conservation, wildlife protection, and ecological restoration.",
        "kw": r"\b(biodiversity|species richness|habitats?|wildlife|conservation|old-growth|deadwood|structural complexity|"
              r"native species|restoration|ecological (?:value|restoration|connectivity)|corridors?|land restoration|"
              r"ecosystem co-?benefit\w*|habitat (?:restor\w*|preserv\w*)|ecosystem service\w*|co-?location with restoration|land[- ]use synergy)\b",
        "good": "up",
        "sdgs": [15],
    },
    "air_quality": {
        "desc": "Improved air quality through reduced emissions of ammonia, NOx, particulate matter, smog, ozone, dust, and air pollutants.",
        "kw": r"\b(air pollut\w*|ammonia|\bNH3\b|\bNOx\b|nitrogen oxides?|particulate matter|\bPM ?2\.5\b|\bPM ?10\b|smog|ozone|ammonia volatili[sz]ation|"
              r"dust|particulate|smoke|wildfire emissions|volatile organic|\bSO2\b|sulphur dioxide|sulfur dioxide|\bCO\b|carbon monoxide)\b",
        "good": "down",
        "sdgs": [3, 11],
    },
    "water_quality": {
        "desc": "Improved water quality, reduced nutrient leaching and eutrophication.",
        "kw": r"\b(leach\w*|nitrate|eutrophic\w*|nutrient loss\w*|phosph\w+ loss\w*|riparian|eutrophication|"
              r"phosphorus|nutrient leaching|(?:phosph\w*|nitr\w*) concentration)\b",
        "good": "down",
        "sdgs": [6, 14],
    },
    "erosion_reduction": {
        "desc": "Increase in vegetation reduces soil erosion, protect slopes and watersheds and reduce sediment loss.",
        "kw": r"\b(erosion|soil loss|sediment\w*|landslides?|land degradation|desertif\w*)\b",
        "good": "down",
        "sdgs": [15],        
    },
    "water_cycle_regulation": {
        "desc": "Improved water regulation, streamflow, infiltration, flood control, water management, and water supply to meet freshwater demands.",
        "kw": r"\b(run-?off retention|drainage|groundwater|riverine|stream water|surface water|water (?:regulation|regime|yield|supply|flows?|balance)|"
              r"streamflow|infiltration|flood\w*|catchments?|watersheds?|hydrolog\w+|groundwater recharge|water recover\w*|water management|"
              r"water conservation|water efficiency|brine management|water reuse|recycled \w*-water)\b",
        "good": "up",
        "sdgs": [6, 14],
    },
    "nutrient_supply": {
        "desc": "Supply of macro and micronutrients such as silicon, potassium, phosphorus, calcium, and magnesium from rock or amendment dissolution.",
        "kw": r"\b(nutrient\w*|nutrient cycl\w*|silicon|\bSi\b|plant-available (?:Si|silicon)|potassium|\bK\b|magnesium|\bMg\b|nitrate\w*|"
              r"calcium|\bCa\b|micronutrient\w*|fertili[sz]\w+|phosph\w+|\bP\b|trace elements?|rock (?:fertili[sz]er|dust)|nitrogen|\bN\b|"
              r"calcium concentration|potassium concentration|phosphorus concentration|magnesium concentration)\b",
        "good": "up",
        "sdgs": [2, 12],
    },
    "ghg_emission_reduction": {
        "desc": "Reduced soil and operational emissions, such as emissions from mining of materials for alkalinity addition and emissions from biochar production of nitrous oxide, methane, and other greenhouse gases.",
        "kw": r"\b(\bN2O\b|nitrous oxide|\bNOx\b|\bCH4\b|methane|greenhouse gas(?:es)? emissions?|\bGHG\b|soil emissions?|"
              r"pyrolysis|PAHs?|polycyclic|particulate|black carbon|mining|quarr\w+|grinding|comminution|transport\w*|energy (?:use|intensity)|"
              r"carbon footprint)\b",
        "good": "down",
        "sdgs": [13],
    },
    "plant_health_resilience": {
        "desc": "Improved plant health, disease suppression, pest resilience, stress tolerance, and drought resistance.",
        "kw": r"\b((?:stress|drought|disease\w*|pathogen\w*|pests?)\s+(?:resilien\w+|toleran\w*|resist\w*|suppress\w*)|silicon uptake|herbivor\w+|lodging|plant health)\b",
        "good": "up",
        "sdgs": [2],
    },
    "soil_organic_carbon": {
        "desc": "Increased soil organic carbon stocks and stabilization of organic carbon in soil.",
        "kw": r"\b(soil organic (?:matter|carbon)|\bSOC\b|organic (?:carbon|matter)|carbon stabili[sz]ation|humus|mineral-associated|priming)\b",
        "good": "up",
        "sdgs": [13, 15],
    },
    "marine_ecosystems_ocean_acidification": {
        "desc": "Mitigation of ocean acidification, carbonate buffering, and support for marine ecosystems and calcifying organisms.",
        "kw": r"\b(ocean acidification|marine|seawater|coastal|calcif\w+|carbonate saturation|aragonite|(?:ocean|marine)\s+(?:pH|alkalinity)|"
              r"alkalinity enhancement|calcite saturation|carbonate chemistry|marine ecosystem\w*|corals?|shellfish|oysters?|mussels?|"
              r"coccolithophor\w*|\w*-plankton|diatoms?|primary produc\w*|productivity|fisher(?:y|ies)|biodiversity|reefs?|(?:aquatic|marine) habitats?)\b",
        "good": "up",
        "sdgs": [14],
    },
    "waste_valorisation": {
        "desc": "Chemical, energy, organic, and material valorisation of waste, by-products, slag, tailings, and quarry fines supporting a circular economy.",
        "kw": r"\b(waste|by-?products?|co-?products?|valori[sz]\w+|circular|waste conver\w*"
              r"waste valori[sz]\w*|(?:material|chemical|energy|organic|biological) valori[sz]\w*|bio-?oil|syngas|bioenergy|"
              r"waste (?:heat|energ\w*|electricity)||low[- ]grade heat|excess heat|surplus heat|industrial heat|heat integration|thermal integration|energy efficiency|"
              r"cogeneration|combined heat and power|heat recovery|unused heat)\b",
        "good": "up",
        "sdgs": [8, 9, 12],
    },
    "industrialisation_infrastructure": {
        "desc": "Industrial development, infrastructure investment, transport/storage networks, and carbon management hubs.",
        "kw": r"\b(infrastructure|industrial cluster\w*|industrial hub\w*|carbon hub\w*|CO2 (?:transport|pipeline|network|storage network)|"
              r"pipeline\w*|transport network\w*|shared infrastructure|industrial development|carbon management|storage hub\w*|industriali[sz]\w*|"
              r"research|infrastructural development|technological advancement|\bGDP\b|innovation)\b",
        "good": "up",
        "sdgs": [9, 11],
    },
    "renewable_energy_integration": {
        "desc": "Integration with renewable electricity, surplus power utilization, and grid balancing.",
        "kw": r"\b(renewable energ\w*|renewable electricity|curtail\w*|surplus electricity|grid balancing|grid flexibil\w*|"
              r"energy flexibil\w*|demand response|intermittent renewables|wind power|solar power|variable renewable\w*)\b",
        "good": "up",
        "sdgs": [7, 13],
    },
    "co2_utilisation_circular_economy": {
        "desc": "Utilisation of captured CO2 as chemical feedstock, synthetic fuels, and building materials in a circular economy.",
        "kw": r"\b(CO2 utilis\w*|carbon dioxide utilis\w*|CO2 valor\w*|synthetic fuels?|e-?fuels?|chemical feedstock|"
              r"building materials?|concrete|mineralisation|mineralization|circular econom\w*|carbon utilisation|carbon utilization|CO2-derived products?)\b",
        "good": "up",
        "sdgs": [12],
    },
    "technology_innovation_knowledge": {
        "desc": "Stimulating technological innovation, R&D, research collaboration, and capacity building.",
        "kw": r"\b(innovation|technolog\w* (?:develop\w*|advance\w*)|knowledge spillover\w*|research collaboration|\bR&D\b|"
              r"research and development|patent\w*|sorbent development|process development|technological learning|capacity building|skills development)\b",
        "good": "up",
        "sdgs": [9],
    },
    "energy_security_resilience": {
        "desc": "Contributing to energy security, system resilience, and diversified energy supplies.",
        "kw": r"\b(energy securit\w*|energy resilien\w*|energy independen\w*|fuel independen\w*|"
              r"diversif\w* energy|reduce fuel dependence|reliable energy|system resilien\w*)\b",
        "good": "up",
        "sdgs": [7, 9],
    },
    "land_use": {
        "desc": "Managing land-use change, land competition, conflicts, and indigenous rights.",
        "kw": r"\b(land[- ]use change|land[- ]use|land (?:compet\w*|demand)|land[- ]use conflicts?|indigenous rights|encroachment|land allocation)\b",
        "good": None,
        "sdgs": [1, 15],
    },
}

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
            "kw": r"\b(crop\s+yields?|yields?|grain|harvest\w*|biomass\s+production|plant\s+growth|productivity|"
                  r"agronom\w+|shoot|root\s+growth|plant\s+biomass|crop\s+(?:growth|production|performance))\b",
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


# =============================================================================
# BLOCK 2: OCEAN ALKALINITY ENHANCEMENT  (Sheet1 rows 35-41)
#   co-benefits: mitigate ocean acidification | marine ecosystem support
#   risks      : seawater pH may impact marine biota | release of nutritive or toxic elements |
#                emissions and pollution from mining
#   SDGs       : 13 climate action, 14 life below water   (row 40)
#                + 12, 15, 14 typed in the RISKS row (cells G39:I39) -> kept as 'from_risks_row'
# =============================================================================
CONFIG_OAE = {
    "method": "oae",
    "label": "Ocean alkalinity enhancement",
    "TAXONOMY": {
        "mitigate_ocean_acidification": {
            "desc": "Ocean alkalinity enhancement counteracts ocean acidification by raising seawater pH and "
                    "the carbonate saturation state.",
            "kw": r"\b(ocean acidification|acidification|alkalinity enhancement|aragonite|calcite saturation|carbonate saturation|"
                  r"saturation state|pH|buffer\w*|carbonate chemistry)\b",
            "good": None,   # 'mitigating acidification' is a decrease of a bad thing, 'raising pH' an increase
            "sdgs": [14, 13],
        },
        "marine_ecosystem_support": {
            "desc": "Increased alkalinity supports marine ecosystems, calcifying organisms such as corals, "
                    "shellfish and phytoplankton, and primary productivity.",
            "kw": r"\b(marine ecosystem\w*|calcif\w+|corals?|shellfish|oysters?|mussels?|coccolithophor\w*|"
                  r"phytoplankton|diatoms?|primary production|productivity|fisher(?:y|ies)|biodiversity|reefs?)\b",
            "good": "up",
            "sdgs": [14],
        },
    },
    "RISK_ITEMS": {
        "ph_impact_marine_biota": {
            "desc": "Increased seawater pH or alkalinity may harm marine biota, plankton communities and sensitive species.",
            "kw": r"\b(pH (?:increase|rise|perturbation|change)|elevated pH|biota|plankton|ecotox\w*|"
                  r"adverse (?:effects?|impacts?)|ecosystem (?:impacts?|effects?|risks?))\b",
            "sdgs": [14],
        },
        "nutrient_toxic_element_release": {
            "desc": "Dissolution of minerals releases nutritive or toxic elements and compounds, such as nickel, "
                    "chromium, iron, silicon and phosphorus.",
            "kw": r"\b(nickel|chromium|trace (?:metals?|elements?)|heavy metals?|toxic\w*|metal release|"
                  r"released? (?:of )?(?:nutrients?|metals?|elements?|iron|silic\w+)|bioavailable|micronutrient\w*)\b",
            "sdgs": [14],
        },
        "mining_emissions_pollution": {
            "desc": "Mining, grinding and transporting minerals for alkalinity addition cause greenhouse gas "
                    "emissions, pollution and land disturbance.",
            "kw": r"\b(mining|quarr\w+|grinding|comminution|transport\w*|pollution|energy (?:use|intensity)|dust|"
                  r"land disturbance|life[- ]cycle|carbon footprint|emissions? (?:from|associated))\b",
            "sdgs": [12, 15],
        },
    },
    "GENERIC_QUERIES": [
        "Ocean alkalinity enhancement delivers co-benefits for marine ecosystems and ocean chemistry beyond carbon dioxide removal.",
        "Adding alkalinity to seawater has additional environmental benefits and potential ecological risks.",
        "Co-benefits and risks of ocean alkalinity enhancement for ocean acidification, marine organisms and mining impacts.",
    ],
    "CONTEXT_LEXICONS": {
        "alkalinity_source": (r"\b(olivine|basalt|brucite|portlandite|calcium hydroxide|slaked lime|quicklime|limestone|"
                              r"calcium oxide|magnesium hydroxide|sodium hydroxide|electrochemical|electrodialysis|"
                              r"bipolar membrane|steel slag|wollastonite|dunite|silicate minerals?|carbonate minerals?)\b"),
        "deployment_setting": (r"\b(coastal|open ocean|estuar\w+|ports?|ships?|wastewater outfall|desalination|"
                               r"shelf seas?|mesocosms?|upwelling|rivers?|beach\w*)\b"),
        "alkalinity_dose": r"\d+(?:\.\d+)?\s?[µμm]?mol(?:\s?(?:kg|L)[-−–⁻]?\s?1)?(?:\s?(?:TA|alkalinity))?",
    },
    "SDG": {
        "listed": [13, 14],                    # Sheet1 row 40 'SDGs'
        "from_risks_row": [12, 14, 15],        # typed in the 'risks' row (G39:I39) - see note in the SDG mapper
    },
}


# =============================================================================
# BLOCK 3: IMPROVED FOREST MANAGEMENT  (Sheet1 rows 29-34)
#   co-benefits: enhanced employment and local livelihoods | enhanced biodiversity | air quality | water regulation
#   SDGs       : 6 clean water, 8 decent work & economic growth, 13 climate action, 15 life on land
#   NOTE       : no SDG in the list matches 'air quality' (it would be SDG 3 or 11) -> mapped to nothing and
#                reported as 'unmapped' rather than forced onto a wrong goal.
# =============================================================================
CONFIG_IFM = {
    "method": "ifm",
    "label": "Improved forest management",
    "TAXONOMY": {
        "employment_livelihoods": {
            "desc": "Improved forest management enhanced employment, income and local livelihoods, including "
                    "community forestry and forest-based jobs.",
            "kw": r"\b(employ\w+|jobs?|livelihood\w*|income|community forest\w*|local communit\w+|rural|smallholder|"
                  r"wages?|economic (?:benefit\w*|opportunit\w+)|timber (?:revenue|income)|non-timber)\b",
            "good": "up",
            "sdgs": [8],
        },
        "biodiversity": {
            "desc": "Improved forest management enhanced biodiversity, habitat quality and species richness.",
            "kw": r"\b(biodiversity|species richness|habitats?|wildlife|conservation|old-growth|deadwood|"
                  r"structural complexity|native species|ecosystem services)\b",
            "good": "up",
            "sdgs": [15],
        },
        "air_quality": {
            "desc": "Improved forest management improved air quality through filtering of pollutants and reduced "
                    "emissions from fire and harvest.",
            "kw": r"\b(air quality|air pollut\w*|particulate|PM ?2\.5|smoke|wildfire emissions|ozone|volatile organic)\b",
            "good": None,
            "sdgs": [],       # no matching SDG in the IFM list (see header note)
        },
        "water_regulation": {
            "desc": "Improved forest management regulates water flows and improves water quality, including "
                    "infiltration, flood and drought buffering, streamflow and catchment protection.",
            "kw": r"\b(water (?:regulation|regime|yield|supply|quality|flows?|balance)|streamflow|infiltration|"
                  r"run-?off|flood\w*|catchments?|watersheds?|hydrolog\w+|groundwater recharge|riparian)\b",
            "good": None,     # less runoff and more infiltration are both 'regulation'
            "sdgs": [6],
        },
    },
    # ADDED - Sheet1 has no risks row for IFM.  Delete RISK_ITEMS' entries if you do not want a risk flag.
    "RISK_ITEMS": {
        "harvest_displacement_leakage": {
            "desc": "Reduced harvest in managed forests displaces timber production and deforestation elsewhere "
                    "(leakage) and can reduce income of forestry workers.",
            "kw": r"\b(leakage|displace\w*|harvest (?:reduction|deferral)|timber supply|activity shifting|"
                  r"lost (?:income|revenue)|opportunity costs?)\b",
            "sdgs": [8, 15],
        },
        "disturbance_reversal": {
            "desc": "Wildfire, pests, drought and storms can release the carbon stored in managed forests.",
            "kw": r"\b(wildfires?|fire risk|pests?|bark beetles?|drought|storms?|disturbance\w*|mortality|reversal)\b",
            "sdgs": [15],
        },
    },
    "GENERIC_QUERIES": [
        "Improved forest management delivers co-benefits for biodiversity, water, air quality and local livelihoods beyond carbon removal.",
        "Changing forest management practices has additional environmental and socio-economic benefits.",
        "Co-benefits and trade-offs of improved forest management for forest ecosystems and communities.",
    ],
    "CONTEXT_LEXICONS": {
        "forest_practice": (r"\b(reduced[- ]impact logging|RIL|extended rotations?|selective (?:logging|harvest\w*)|"
                            r"thinning|retention forestry|continuous cover|conservation forestry|rotation (?:length|age)|"
                            r"harvest\w* (?:intensity|reduction|deferral)|fire management|prescribed burn\w*|"
                            r"enrichment planting|silvicultur\w+|FSC|certified)\b"),
        "forest_type": (r"\b(tropical|boreal|temperate|natural forests?|plantations?|primary forests?|secondary forests?|"
                        r"mangroves?|dipterocarp\w*|eucalypt\w*|pine|spruce|beech|oak|Douglas[- ]fir)\b"),
        "carbon_rate_or_area": _FLUX_PER_HA_YR + r"|\d+(?:\.\d+)?\s?(?:Mha|million hectares|km2|ha)\b",
    },
    "SDG": {
        "listed": [6, 8, 13, 15],              # Sheet1 row 33 'SDGs' (typo 'grwoth' in the sheet)
        "from_risks_row": [],
    },
}


# =============================================================================
# BLOCK 4: AFFORESTATION / REFORESTATION  (Sheet1 rows 4-8)
#   co-benefits: enhance biodiversity | erosion reduction | soil health | water regulation | economic opportunities
#   SDGs       : 1, 2, 6, 8, 13, 15  -> in Sheet1 these sit in the row labelled 'Valuation' (row 8),
#                there is no row labelled 'SDGs' for AR; I treat them as AR's SDG list.
# =============================================================================
CONFIG_AR = {
    "method": "ar",
    "label": "Afforestation / reforestation",
    "TAXONOMY": {
        "biodiversity": {
            "desc": "Afforestation and reforestation enhanced biodiversity, habitat provision and species richness.",
            "kw": r"\b(biodiversity|species richness|habitats?|wildlife|native species|conservation|restoration|"
                  r"ecological (?:value|restoration|connectivity)|corridors?)\b",
            "good": "up",
            "sdgs": [15],
        },
        "erosion_reduction": {
            "desc": "Afforestation and reforestation reduce soil erosion, protect slopes and watersheds and reduce "
                    "sediment loss.",
            "kw": r"\b(erosion|soil loss|sediment\w*|slope stabili\w+|landslides?|land degradation|desertif\w+|"
                  r"soil conservation|run-?off)\b",
            "good": "down",
            "sdgs": [15],
        },
        "soil_health": {
            "desc": "Afforestation and reforestation improve soil health, including soil organic matter, nutrient "
                    "cycling, soil structure and soil biota.",
            "kw": r"\b(soil (?:health|quality|fertility|organic (?:matter|carbon)|structure|nutrients?|biota|microbial)|"
                  r"SOC|litter|nutrient cycling|humus)\b",
            "good": "up",
            "sdgs": [15, 2],
        },
        "water_regulation": {
            "desc": "Afforestation and reforestation regulate water flows and improve water quality, including "
                    "infiltration, flood buffering, streamflow and catchment protection.",
            "kw": r"\b(water (?:regulation|regime|yield|supply|quality|flows?|balance)|streamflow|infiltration|"
                  r"run-?off|flood\w*|catchments?|watersheds?|hydrolog\w+|groundwater recharge|riparian)\b",
            "good": None,     # afforestation can raise infiltration but also reduce streamflow
            "sdgs": [6],
        },
        "economic_opportunities": {
            "desc": "Afforestation and reforestation create economic opportunities such as jobs, income, timber and "
                    "non-timber forest products, carbon revenue and rural livelihoods.",
            "kw": r"\b(employ\w+|jobs?|income|livelihood\w*|timber|non-timber|carbon (?:credits?|revenue|finance|market)|"
                  r"revenue|payments? for ecosystem services|PES|economic (?:benefit\w*|opportunit\w+|development|growth)|"
                  r"agroforestry|poverty)\b",
            "good": "up",
            "sdgs": [8, 1],
        },
    },
    # ADDED - Sheet1 has no risks row for AR.
    "RISK_ITEMS": {
        "water_use_streamflow_reduction": {
            "desc": "Tree planting increases evapotranspiration and can reduce streamflow and water availability.",
            "kw": r"\b(water (?:use|consumption|stress|scarcity)|reduced? (?:streamflow|water yield|runoff)|"
                  r"evapotranspiration|water competition)\b",
            "sdgs": [6],
        },
        "land_competition_food_security": {
            "desc": "Afforestation competes with agriculture for land and can threaten food production, food "
                    "prices and livelihoods.",
            "kw": r"\b(land (?:competition|use competition|grab\w*|tenure)|food (?:security|prices?|production)|"
                  r"displace\w*|cropland (?:loss|conversion)|opportunity costs?)\b",
            "sdgs": [2, 1],
        },
        "monoculture_biodiversity_loss": {
            "desc": "Monoculture or non-native plantations and tree planting in natural grasslands and savannas can "
                    "reduce biodiversity.",
            "kw": r"\b(monocultures?|non-native|exotic species|invasive|plantation (?:forestry|expansion)|"
                  r"native grasslands?|savann?ah?s?|biodiversity (?:loss|decline))\b",
            "sdgs": [15],
        },
    },
    "GENERIC_QUERIES": [
        "Afforestation and reforestation deliver co-benefits for biodiversity, soils, water and livelihoods beyond carbon dioxide removal.",
        "Planting and restoring forests has additional environmental and socio-economic benefits.",
        "Co-benefits and trade-offs of afforestation and reforestation for ecosystems, water, food production and communities.",
    ],
    "CONTEXT_LEXICONS": {
        "planting_type": (r"\b(afforestation|reforestation|natural regeneration|assisted natural regeneration|agroforestry|"
                          r"silvopastur\w+|plantations?|monocultures?|mixed[- ]species|native species|restoration|"
                          r"rewilding|tree planting|enrichment planting)\b"),
        "tree_species": (r"\b(eucalypt\w*|pine|Pinus|poplar|Populus|spruce|oak|Quercus|teak|acacia|mangroves?|bamboo|"
                         r"native (?:trees?|species))\b"),
        "land_before_planting": (r"\b(degraded land|abandoned (?:farmland|cropland)|marginal land|grasslands?|"
                                 r"savann?ah?s?|cropland|pasture|former (?:agricultural|mine) land|peatlands?|"
                                 r"drylands?)\b"),
        "carbon_rate_or_area": _FLUX_PER_HA_YR + r"|\d+(?:\.\d+)?\s?(?:Mha|million hectares|km2|ha)\b",
    },
    "SDG": {
        "listed": [1, 2, 6, 8, 13, 15],        # Sheet1 row 8, labelled 'Valuation' (see header note)
        "from_risks_row": [],
    },
}

# =============================================================================
# BLOCK 5: ENHANCED ROCK WEATHERING (ERW)  (derived from ew_cobenefits_pipeline.py)
#   co-benefits: crop yield | air quality | water quality | soil health & fertility |
#                nutrient supply | ghg emission reduction | plant health & resilience |
#                soil organic carbon | ocean acidification | waste valorisation & economic
#   risks      : heavy metal contamination, dust, toxicity, and adverse environmental effects
#   SDGs       : 1, 2, 6, 8, 12, 13, 14, 15 (Sheet1 row 27)
# =============================================================================
CONFIG_ERW = {
    "method": "erw",
    "label": "Enhanced rock weathering",
    "TAXONOMY": {
        "crop_yield": {
            "desc": "Enhanced weathering increased crop yield, biomass production, plant growth and agricultural productivity.",
            "kw": r"\b(crop yields?|yields?|grain|harvest\w*|biomass production|plant growth|productivity|"
                  r"agronom\w+|shoot|root growth|plant biomass|crop (?:growth|production|performance))\b",
            "good": "up",
            "sdgs": [2, 1],
        },
        "air_quality": {
            "desc": "Improved air quality through reduced emissions of ammonia, nitrogen oxides, particulate matter or other air pollutants.",
            "kw": r"\b(air quality|air pollut\w*|ammonia|NH3|NOx|nitrogen oxides?|particulate matter|PM ?2\.5|PM ?10|"
                  r"smog|ozone|ammonia volatili[sz]ation|dust)\b",
            "good": "down",
            "sdgs": [],
        },
        "water_quality": {
            "desc": "Improved water quality through reduced nutrient leaching, nitrate and phosphorus losses, less eutrophication, and lower acidity of runoff and drainage water.",
            "kw": r"\b(water quality|leach\w*|nitrate|eutrophic\w*|run-?off|drainage|groundwater|"
                  r"nutrient loss\w*|phosph\w+ loss\w*|riverine|stream water|surface water)\b",
            "good": "down",
            "sdgs": [6, 14],
        },
        "soil_health_fertility": {
            "desc": "Improved soil health and fertility, including higher soil pH, reduced soil acidity, a liming effect, higher cation exchange capacity and better soil structure.",
            "kw": r"\b(soil pH|pH|acidity|acidification|acidic soils?|liming|lime|cation exchange|CEC|base saturation|"
                  r"soil fertility|soil health|soil quality|soil structure|aggregat\w+|water retention|water holding)\b",
            "good": "up",
            "sdgs": [2, 15],
        },
        "nutrient_supply": {
            "desc": "Supply of plant nutrients such as silicon, potassium, phosphorus, calcium, magnesium and micronutrients from rock dissolution, reducing the need for mineral fertilizer.",
            "kw": r"\b(nutrient\w*|silicon|plant-available (?:Si|silicon)|potassium|magnesium|calcium|micronutrient\w*|"
                  r"fertili[sz]\w+|phosph\w+|trace elements?|rock (?:fertili[sz]er|dust))\b",
            "good": "up",
            "sdgs": [2, 12],
        },
        "ghg_emission_reduction": {
            "desc": "Reduced soil emissions of nitrous oxide, methane and other greenhouse gases.",
            "kw": r"\b(N2O|nitrous oxide|CH4|methane|greenhouse gas(?:es)? emissions?|GHG|soil emissions?)\b",
            "good": "down",
            "sdgs": [13],
        },
        "plant_health_resilience": {
            "desc": "Improved plant health, stress tolerance, disease and pest suppression and resilience to drought.",
            "kw": r"\b(disease\w*|pests?|pathogen\w*|stress|drought|resilien\w+|tolerance|silicon uptake|"
                  r"herbivor\w+|lodging|plant health)\b",
            "good": "up",
            "sdgs": [2],
        },
        "soil_organic_carbon": {
            "desc": "Increased soil organic carbon stocks and stabilisation of organic carbon in soil.",
            "kw": r"\b(soil organic carbon|SOC|organic carbon|carbon stabili[sz]ation|humus|mineral-associated|priming)\b",
            "good": "up",
            "sdgs": [15, 13],
        },
        "ocean_acidification": {
            "desc": "Mitigation of ocean acidification and increased marine carbonate buffering, benefiting marine ecosystems.",
            "kw": r"\b(ocean acidification|marine|seawater|coastal|calcif\w+|carbonate saturation|aragonite|"
                  r"ocean (?:pH|alkalinity))\b",
            "good": "up",
            "sdgs": [14],
        },
        "waste_valorisation_economic": {
            "desc": "Economic benefits and valorisation of industrial by-products, mine tailings or waste such as steel slag and quarry fines, reducing disposal costs and supporting a circular economy.",
            "kw": r"\b(waste|by-?products?|slag|tailings|quarry|fines|costs?|economic\w*|revenue|income|"
                  r"co-?products?|valori[sz]\w+|circular)\b",
            "good": None,
            "sdgs": [12, 8],
        },
    },
    "RISK_ITEMS": {
        "heavy_metal_toxicity": {
            "desc": "Potential risks and trade-offs such as heavy metal contamination, dust, toxicity and adverse environmental effects.",
            "kw": r"\b(heavy metals?|contaminat\w+|toxic\w*|nickel|chromium|cadmium|arsenic|trade-?offs?|"
                  r"risks?|hazard\w*|adverse|negative (?:effects?|impacts?)|health risks?|silicosis|respirable)\b",
            "sdgs": [12, 14, 15],
        },
    },
    "GENERIC_QUERIES": [
        "Enhanced weathering delivers co-benefits for agriculture and the environment beyond carbon dioxide removal.",
        "The application of crushed silicate rock has additional agronomic, environmental and socio-economic benefits.",
        "Co-benefits and trade-offs of enhanced rock weathering for soils, crops and water.",
    ],
    "CONTEXT_LEXICONS": {
        "rock_types": (r"\b(basalt\w*|wollastonite|olivine|dunite|diabase|dolerite|andesite|granite|gabbro|peridotite|"
         r"serpentin\w+|steel slag|slags?|fly ash|cement kiln dust|kimberlite|carbonatite|nepheline syenite|"
         r"mine tailings|tailings|silicate rocks?(?: powders?)?|rock (?:dust|powder)|rock flour|greensand|"
         r"phonolite|basanite|ultramafic|mafic|limestone)\b"),
        "crops": (r"\b(maize|corn|wheat|rice|barley|oats?|rye|sorghum|millet|potato(?:es)?|Solanum tuberosum|soy(?:bean)?s?|"
         r"sugar ?cane|cassava|tomato(?:es)?|ryegrass|grassland|pasture|clover|alfalfa|oil palm|coffee|cocoa|"
         r"banana|cotton|canola|oilseed rape|sunflower|vegetables?|legumes?|forage|tea|peas?|beans?)\b"),
        "application_rates": (r"\d+(?:\.\d+)?(?:\s?[-–]\s?\d+(?:\.\d+)?)?\s?(?:t|Mg|kg|g)(?:\s[A-Za-z]+)?\s?(?:/|per\s)?\s?"
        r"(?:ha|m2|m-2|m²)(?:[-−–‐⁻]\s?1|\^-1)?"),
    },
    "SDG": {
        "listed": [1, 2, 6, 8, 12, 13, 14, 15],
        "from_risks_row": [],
    },
}


# =============================================================================
# BLOCK 6: DIRECT AIR CARBON CAPTURE AND STORAGE (DACCS)  (derived from daccs_cobenefits_pipeline.py)
#   co-benefits: economic opportunities & jobs | industrial development & infrastructure |
#                renewable energy integration | waste heat & energy integration |
#                co2 utilisation & circular economy | technology innovation & knowledge |
#                energy security & resilience | environmental health benefits |
#                water management benefits | land ecosystem synergies
#   risks      : high energy demand, costs, water use, land use, supply-chain impacts, and storage leakage
#   SDGs       : 8, 9, 11, 13 (listed) + 6, 12 (from risks row) (Sheet1 rows 20-21)
# =============================================================================
CONFIG_DACCS = {
    "method": "daccs",
    "label": "Direct air carbon capture and storage",
    "TAXONOMY": {
        "economic_opportunities_jobs": {
            "desc": "Direct air carbon capture and storage creates economic opportunities, jobs, local employment, new markets, investment, income, regional development, and workforce skills.",
            "kw": r"\b(economic opportunit\w*|job creation|jobs?|employment|workforce|labou?r market|"
                  r"local econom\w*|regional development|income|revenue|investment|business opportunit\w*|"
                  r"new markets?|industrial growth|value chain|skills development|economic benefit\w*)\b",
            "good": "up",
            "sdgs": [8, 9],
        },
        "industrial_development_infrastructure": {
            "desc": "DACCS supports industrial development, infrastructure investment, shared CO2 transport and storage networks, industrial clusters, and development of carbon management hubs.",
            "kw": r"\b(infrastructure|industrial cluster\w*|industrial hub\w*|carbon hub\w*|"
                  r"CO2 (?:transport|pipeline|network|storage network)|pipeline\w*|transport network\w*|"
                  r"shared infrastructure|industrial development|carbon management|storage hub\w*)\b",
            "good": "up",
            "sdgs": [9, 11],
        },
        "renewable_energy_integration": {
            "desc": "DACCS deployment can support renewable energy integration, use surplus or curtailed renewable electricity, increase demand flexibility, or support grid balancing.",
            "kw": r"\b(renewable energ\w*|renewable electricity|curtail\w*|surplus electricity|"
                  r"grid balancing|grid flexibil\w*|energy flexibil\w*|demand response|intermittent renewables|"
                  r"wind power|solar power|variable renewable\w*)\b",
            "good": "up",
            "sdgs": [7, 13],
        },
        "waste_heat_energy_integration": {
            "desc": "DACCS uses waste heat, low-grade heat, or otherwise unused energy, improves energy efficiency, or creates synergies with industrial heat and energy systems.",
            "kw": r"\b(waste heat|low[- ]grade heat|excess heat|surplus heat|industrial heat|heat integration|"
                  r"thermal integration|energy efficiency|waste energ\w*|cogeneration|combined heat and power|"
                  r"heat recovery|unused heat)\b",
            "good": "up",
            "sdgs": [9, 12],
        },
        "co2_utilisation_circular_economy": {
            "desc": "Captured CO2 can be used as a feedstock for products, synthetic fuels, chemicals, building materials, or other circular-economy applications instead of being vented.",
            "kw": r"\b(CO2 utilis\w*|carbon dioxide utilis\w*|CO2 valor\w*|synthetic fuels?|e-?fuels?|"
                  r"chemical feedstock|building materials?|concrete|mineralisation|mineralization|"
                  r"circular econom\w*|carbon utilisation|carbon utilization|CO2-derived products?)\b",
            "good": None,
            "sdgs": [12],
        },
        "technology_innovation_knowledge": {
            "desc": "DACCS research and deployment stimulates technological innovation, learning, research collaboration, knowledge spillovers, new skills, and advances in sorbents, processes, or carbon management.",
            "kw": r"\b(innovation|technolog\w* development|learning[- ]by[- ]doing|knowledge spillover\w*|"
                  r"research collaboration|R&D|research and development|patent\w*|sorbent development|"
                  r"process development|technological learning|capacity building|skills development)\b",
            "good": "up",
            "sdgs": [9],
        },
        "energy_security_resilience": {
            "desc": "DACCS contributes to energy security or resilience by diversifying energy demand and supply options, supporting reliable low-carbon energy systems, or reducing dependence on fossil fuels.",
            "kw": r"\b(energy securit\w*|energy resilien\w*|energy independen\w*|fuel independen\w*|"
                  r"diversif\w* energy|reduce dependence on fossil|fossil fuel dependence|reliable energy|"
                  r"system resilien\w*)\b",
            "good": "up",
            "sdgs": [7, 9],
        },
        "environmental_health_benefits": {
            "desc": "Co-located DACCS facilities or associated energy changes improve local air quality, reduce air pollutants, or provide human health benefits beyond the core CO2 removal objective.",
            "kw": r"\b(air quality|air pollut\w*|particulate matter|PM ?2\.5|PM ?10|NOx|nitrogen oxides?|"
                  r"SO2|sulphur dioxide|sulfur dioxide|health co-?benefit\w*|public health|health benefit\w*)\b",
            "good": "down",
            "sdgs": [3, 11],
        },
        "water_management_benefits": {
            "desc": "DACCS creates water-related benefits through water reuse, wastewater use, improved water management, or reduced freshwater demand compared with alternative processes.",
            "kw": r"\b(water reuse|wastewater|recycled water|water recover\w*|water management|"
                  r"freshwater demand|fresh water demand|water conservation|water efficiency|brine management)\b",
            "good": None,
            "sdgs": [6],
        },
        "land_ecosystem_synergies": {
            "desc": "DACCS siting or integrated projects offer land restoration, ecosystem, biodiversity, or land-use synergies beyond carbon removal itself.",
            "kw": r"\b(land restoration|ecosystem co-?benefit\w*|biodivers\w*|habitat restoration|"
                  r"land reclamation|ecosystem service\w*|co-?location with restoration|land[- ]use synergy)\b",
            "good": "up",
            "sdgs": [15],
        },
    },
    "RISK_ITEMS": {
        "energy_resource_constraints": {
            "desc": "Potential risks and trade-offs of direct air carbon capture and storage, including high energy demand, costs, water use, land use, supply-chain impacts, environmental impacts, and storage leakage concerns.",
            "kw": r"\b(risks?|trade-?offs?|energy intensive|energy demand|energy consumpt\w*|"
                  r"water consumpt\w*|water demand|land use|cost\w*|expensive|capital intensive|"
                  r"storage leakage|leakage risk|environmental impact\w*|supply chain|critical minerals?|"
                  r"resource constraint\w*|unintended consequence\w*|adverse|negative impact\w*)\b",
            "sdgs": [6, 12, 13],
        },
    },
    "GENERIC_QUERIES": [
        "Direct air carbon capture and storage can provide co-benefits beyond removing and storing carbon dioxide.",
        "DACCS deployment can create jobs, economic opportunities, investment, and regional development.",
        "DACCS can integrate with renewable electricity, waste heat, industrial facilities, and carbon transport and storage infrastructure.",
    ],
    "CONTEXT_LEXICONS": {
        "capture_methods": r"\b(solid sorbent|solid-sorbent|adsorbent|adsorption|liquid solvent|aqueous solvent|absorption|potassium hydroxide|KOH|sodium hydroxide|NaOH|electrochemical|electro-swing|electroswing|membrane separation|membrane-based|moisture swing|humidity swing)\b",
        "storage_pathways": r"\b(geological storage|geologic storage|saline aquifer|deep saline|depleted oil|depleted gas|geological sequestration|mineralisation|mineralization|carbon mineralisation|carbon mineralization|basalt formation|CO2 utilisation|CO2 utilization|carbon utilisation|carbon utilization|CO2-derived)\b",
        "energy_sources": r"\b(renewable energ\w*|wind power|solar power|photovoltaic|geothermal|natural gas|fossil energ\w*|coal-fired|gas-fired|waste heat|low-grade heat|excess heat|industrial heat|electricity|power grid|grid mix|electric grid)\b",
        "study_types": r"\b(pilot plant|pilot-scale|demonstration|field[- ]scale|operational plant|commercial plant|laborator\w+|experimental study|bench[- ]scale|sorbent testing|adsorption experiment|model(?:l)?ing|simulation|optimisation|optimization|process model|system model|life[- ]cycle assessment|\bLCA\b|environmental assessment|techno[- ]economic|economic assessment|cost[- ]benefit|leveli[sz]ed cost|cost analysis|\breview\b|meta-analys\w+|systematic review|literature review|perspective)\b",
    },
    "SDG": {
        "listed": [8, 9, 11, 13],
        "from_risks_row": [6, 12],
    },
}

# =============================================================================
# ERW and DACCS: SDG data only (no co-benefit config block was requested for these).
# ERW category names match the TAXONOMY of ew_cobenefits_pipeline.py.
# DACCS category names are placeholders consistent with Sheet1 ('economic opportunities', 'water produced').
# =============================================================================
SDG_ONLY_CONFIGS = {
    "erw": {
        "method": "erw", "label": "Enhanced rock weathering",
        "SDG": {"listed": [1, 2, 6, 8, 12, 13, 14, 15], "from_risks_row": []},   # Sheet1 row 27
        "COBENEFIT_TO_SDG": {
            "crop_yield": [2, 1], "air_quality": [], "water_quality": [6, 14], "soil_health_fertility": [2, 15],
            "nutrient_supply": [2, 12], "ghg_emission_reduction": [13], "plant_health_resilience": [2],
            "soil_organic_carbon": [15, 13], "ocean_acidification": [14], "waste_valorisation_economic": [12, 8],
        },
        "RISK_ITEMS": {},
    },
    "daccs": {
        "method": "daccs", "label": "Direct air carbon capture and storage",
        "SDG": {"listed": [8, 9, 11, 13], "from_risks_row": [6, 12]},            # Sheet1 rows 20-21
        "COBENEFIT_TO_SDG": {"economic_opportunities": [8, 9], "water_produced": [6]},
        "RISK_ITEMS": {},
    },
}


# -----------------------------------------------------------------------------
# Registry + validation
# -----------------------------------------------------------------------------

CONFIGS = {c["method"]: c for c in (CONFIG_BIOCHAR, CONFIG_OAE, CONFIG_IFM, CONFIG_AR, CONFIG_ERW, CONFIG_DACCS)}

def allowed_sdgs(cfg):
    return set(cfg["SDG"]["listed"]) | set(cfg["SDG"].get("from_risks_row", []))


def _finalise(cfg):
    """Derive the extra keys the pipeline and the SDG mapper use, and validate the config."""
    cfg = dict(cfg)
    if "TAXONOMY" in cfg:
        cfg["COBENEFIT_TO_SDG"] = {k: list(v["sdgs"]) for k, v in cfg["TAXONOMY"].items()}
    cfg["RISK_TO_SDG"] = {k: list(v["sdgs"]) for k, v in cfg.get("RISK_ITEMS", {}).items()}
    items = cfg.get("RISK_ITEMS", {})
    if items:   # the aggregate RISK the pipeline expects (one 'risk_tradeoff' category)
        cfg["RISK"] = {"desc": " ".join(v["desc"] for v in items.values()),
                       "kw": "|".join(v["kw"] for v in items.values())}
    """
    ok = allowed_sdgs(cfg)
    for table in ("COBENEFIT_TO_SDG", "RISK_TO_SDG"):
        for name, sdgs in cfg[table].items():
            bad = [s for s in sdgs if s not in ok]
            if bad:
                raise ValueError(f"{cfg['method']}: '{name}' links to SDG {bad}, which is not in this method's "
                                 f"Sheet1 SDG list {sorted(ok)}")
    """
    for name, v in list(cfg.get("TAXONOMY", {}).items()) + list(items.items()):
        re.compile(v["kw"])
    for rx in cfg.get("CONTEXT_LEXICONS", {}).values():
        re.compile(rx)
    return cfg
  
# -----------------------------------------------------------------------------
# Change accordingly for pre-defined or expanded taxonomy to be used 
# Turn off by adding 3 quotation marks (""") before and after the unwanted lines
# -----------------------------------------------------------------------------

# Expanded taxonomy
def load_config(method):
    """load_config('biochar' | 'oae' | 'ifm' | 'ar' | 'erw' | 'daccs')"""
    method = method.lower()
    if method in CONFIGS:
        cfg = CONFIGS[method].copy()
        # Override the method's taxonomy with the unified expanded taxonomy
        cfg["TAXONOMY"] = EXPANDED_TAXONOMY
        return _finalise(cfg)
    if method in SDG_ONLY_CONFIGS:
        return _finalise(SDG_ONLY_CONFIGS[method])
    raise KeyError(f"unknown method '{method}'. Choose from {sorted(list(CONFIGS) + list(SDG_ONLY_CONFIGS))}")

# Pre-defined 
"""
def load_config(method):
    ""load_config('biochar' | 'oae' | 'ifm' | 'ar' | 'erw' | 'daccs')""
    method = method.lower()
    if method in CONFIGS:
        return _finalise(CONFIGS[method])
    if method in SDG_ONLY_CONFIGS:
        return _finalise(SDG_ONLY_CONFIGS[method])
    raise KeyError(f"unknown method '{method}'. Choose from {sorted(list(CONFIGS) + list(SDG_ONLY_CONFIGS))}")
"""
#------------------------------------------------------------------------------

if __name__ == "__main__":      # python cobenefit_configs.py  ->  validates every block
    for m in list(CONFIGS) + list(SDG_ONLY_CONFIGS):
        c = load_config(m)
        print(f"{m:7s} OK | co-benefit categories: {len(c.get('TAXONOMY', c['COBENEFIT_TO_SDG']))} | "
              f"risk items: {len(c['RISK_ITEMS'])} | SDGs listed {c['SDG']['listed']} + risks-row {c['SDG']['from_risks_row']}")

