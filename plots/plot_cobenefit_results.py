# Each section plots one graph (saved as png)
# Run each section in Python console 
# DACCS plots are separated from the plots for the other 5 methods due to differences in category labels

# =============================================================================
# Plot 1a: Pie chart of co-benefit categories per CDR method (biochar, ERW, OAE, AR, IFM)
# =============================================================================
import os
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

# 1. Renamed & wrapped labels (from lines 30-47 of plot_cobenefit_results.py + remaining categories)
label_map = {
    "crop_yield_growth": "Crop Yield\n& Growth",
    "soil_organic_carbon": "Soil Organic\nCarbon",
    "renewable_energy_integration": "Renewable Energy\nIntegration",
    "technology_innovation_knowledge": "Tech Innovation\n& Knowledge",
    "air_quality": "Air Quality",
    "biodiversity_terrestrial_ecosystems": "Terrestrial Biodiversity\n& Ecosystems",
    "employment_livelihoods": "Employment\n& Livelihoods",
    "soil_health_fertility": "Soil Health\n& Fertility",
    "co2_utilisation_circular_economy": "CO2 Utilisation &\nCircular Econ.",
    "nutrient_supply": "Nutrient Supply",
    "industrialisation_infrastructure": "Industrialisation &\nInfrastructure",
    "risk_tradeoff": "Risk / Trade-off\n(Explicit)",
    "marine_ecosystems_ocean_acidification": "Marine Ecosystems &\nOcean Acidification Mitigation",
    "waste_valorisation": "Waste Valorisation",
    "water_cycle_regulation": "Water Cycle\nRegulation",
    "ghg_emission_reduction": "GHG Emission\nReduction",
    "plant_health_resilience": "Plant Health &\nResilience",
    "erosion_reduction": "Erosion\nReduction",
    "land_use": "Land Use",
    "energy_security_resilience": "Energy Security &\nResilience",
}

ALL_20_CATEGORIES = list(label_map.keys())
LEGEND_LABELS = {cat: label_map[cat].replace("\n", " ") for cat in ALL_20_CATEGORIES}

# 2. Fixed 20-color map (interleaved tab20 for contrast)
base20 = [mcolors.to_hex(c) for c in plt.get_cmap("tab20").colors]
colors_20 = [base20[i] for i in range(0, 20, 2)] + [base20[i] for i in range(1, 20, 2)]
FIXED_COLOR_MAP = {cat: colors_20[i] for i, cat in enumerate(ALL_20_CATEGORIES)}


def load_summary_counts(summary_csv):
    """Read only from *_category_summary.csv for present taxonomy categories (n_papers > 0)."""
    if not os.path.exists(summary_csv):
        return {}
    sdf = pd.read_csv(summary_csv)
    sdf = sdf[
        ~sdf["category"].astype(str).str.startswith("discovered:")
        & sdf["category"].isin(ALL_20_CATEGORIES)
        & (sdf["n_papers"] > 0)
    ]
    return dict(zip(sdf["category"], sdf["n_papers"].astype(int)))


base_dir = "A:/school/NTU/ES3008/sbert files/cobenefits"
methods = [
    ("Biochar", f"{base_dir}/biochar_cobenefits_results/biochar_cobenefits_category_summary.csv"),
    ("AR (Afforestation / Reforestation)", f"{base_dir}/ar_cobenefits_results/ar_cobenefits_category_summary.csv"),
    ("IFM (Improved Forest Management)", f"{base_dir}/ifm_cobenefits_results/ifm_cobenefits_category_summary.csv"),
    ("OAE (Ocean Alkalinity Enhancement)", f"{base_dir}/oae_cobenefits_results/oae_cobenefits_category_summary.csv"),
    ("ERW (Enhanced Rock Weathering)", f"{base_dir}/ew_cobenefits_results/ew_cobenefits_category_summary.csv"),
]

# 3. 2x3 grid: 5 method pies (axes[0:5]) + 6th empty slot for legend (axes[5])
fig, axes = plt.subplots(2, 3, figsize=(21, 11.5))
fig.patch.set_facecolor("white")
axes_flat = axes.flatten()

categories_seen = set()

for ax, (title, s_csv) in zip(axes_flat[:5], methods):
    cat_counts = load_summary_counts(s_csv)
    present_cats = [c for c in ALL_20_CATEGORIES if cat_counts.get(c, 0) > 0]
    categories_seen.update(present_cats)

    if not present_cats:
        ax.set_title(title, fontweight="bold", fontsize=11, loc="left")
        ax.text(0.5, 0.5, "Summary CSV not found\nor no categories > 0", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        continue

    sizes = [cat_counts[c] for c in present_cats]
    total = sum(sizes)
    pie_colors = [FIXED_COLOR_MAP[c] for c in present_cats]
    pie_labels = [
        f"{LEGEND_LABELS[c]}\n{v} ({v / total * 100:.1f}%)" if (v / total) >= 0.02 else ""
        for c, v in zip(present_cats, sizes)
    ]

    ax.pie(
        sizes,
        labels=pie_labels,
        colors=pie_colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(edgecolor="white", linewidth=1.0),
        textprops=dict(fontsize=7.5),
        labeldistance=1.08,
    )
    ax.set_title(f"{title} (n={total})", fontweight="bold", fontsize=11, loc="left", pad=10)

# 4. Remove 6th empty subplot frame and place the shared legend in its space
empty_ax = axes_flat[5]
empty_ax.axis("off")
bbox = empty_ax.get_position()

legend_cats = [c for c in ALL_20_CATEGORIES if c in categories_seen]
legend_handles = [
    mpatches.Patch(color=FIXED_COLOR_MAP[c], label=LEGEND_LABELS[c])
    for c in legend_cats
]

fig.legend(
    handles=legend_handles,
    title="Co-Benefit Category",
    loc="center left",
    bbox_to_anchor=(bbox.x0 + 0.01, bbox.y0 + bbox.height / 2),
    ncol=2 if len(legend_handles) > 10 else 1,
    fontsize=8.5,
    title_fontsize=9.5,
    frameon=True,
    facecolor="#FAFAFA",
    edgecolor="#DDDDDD",
)

fig.suptitle(
    "Co-Benefit Category Distribution Across CDR Methods",
    fontsize=14,
    fontweight="bold",
    y=0.98,
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f"{base_dir}/5_cobenefit_pies_summaryonly.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# =============================================================================
# Plot 1b: Pie chart of co-benefit categories for DACCS
# =============================================================================
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load DACCS summary CSV
csv_path = "A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results/daccs_cobenefits_category_summary.csv"
df = pd.read_csv(csv_path)

plt.rcParams['font.family'] = 'sans-serif'  # Options: 'serif', 'sans-serif', 'monospace'
plt.rcParams['font.sans-serif'] = ['Calibri']

# 2. Renamed & wrapped labels (lines 30-47 of plot_cobenefit_results.py + DACCS & extended categories)
label_map = {
    "crop_yield_growth": "Crop Yield\n& Growth",
    "soil_organic_carbon": "Soil Organic\nCarbon",
    "renewable_energy_integration": "Renewable Energy\nIntegration",
    "technology_innovation_knowledge": "Tech Innovation\n& Knowledge",
    "air_quality": "Air Quality",
    "biodiversity_terrestrial_ecosystems": "Terrestrial Biodiversity\n& Ecosystems",
    "employment_livelihoods": "Employment\n& Livelihoods",
    "soil_health_fertility": "Soil Health\n& Fertility",
    "co2_utilisation_circular_economy": "CO2 Utilisation &\nCircular Econ.",
    "nutrient_supply": "Nutrient Supply",
    "industrialisation_infrastructure": "Industrialisation &\nInfrastructure",
    "risk_tradeoff": "Risk / Trade-off\n(Explicit)",
    "marine_ecosystems_ocean_acidification": "Marine Ecosystems &\nOcean Acidification Mitigation",
    "waste_valorisation": "Waste Valorisation",
    "water_cycle_regulation": "Water Cycle\nRegulation",
    "ghg_emission_reduction": "GHG Emission\nReduction",
    "economic_opportunities_jobs": "Economic Opportunities\n& Jobs",
    "industrial_development_infrastructure": "Industrial Development\n& Infrastructure",
    "waste_heat_energy_integration": "Waste Heat &\nEnergy Integration",
    "energy_security_resilience": "Energy Security\n& Resilience",
    "environmental_health_benefits": "Environmental Health\nBenefits",
    "water_management_benefits": "Water Management\nBenefits",
    "land_ecosystem_synergies": "Land & Ecosystem\nSynergies",
}

# 3. Fixed 20-color map (interleaved tab20)
base20 = [mcolors.to_hex(c) for c in plt.get_cmap("tab20").colors]
colors_20 = [base20[i] for i in range(0, 20, 2)] + [base20[i] for i in range(1, 20, 2)]

# Filter DACCS summary to non-'discovered:' categories with n_papers > 0
sub = df[
    ~df["category"].astype(str).str.startswith("discovered:") & (df["n_papers"] > 0)
].copy()
sub = sub.sort_values("n_papers", ascending=False).reset_index(drop=True)

daccs_cats = sub["category"].tolist()
FIXED_COLOR_MAP = {
    cat: colors_20[i % len(colors_20)] for i, cat in enumerate(daccs_cats)
}
LEGEND_LABELS = {
    cat: label_map.get(cat, cat.replace("_", " ").title()).replace("\n", " ")
    for cat in daccs_cats
}

sizes = sub["n_papers"].astype(int).tolist()
pcts = sub["pct_of_papers"].astype(float).tolist()
total = sum(sizes)
pie_colors = [FIXED_COLOR_MAP[c] for c in daccs_cats]

pie_labels = [
    f"{LEGEND_LABELS[c]}\n{v} ({p:.1f}%)" if (v / total) >= 0.035 else ""
    for c, v, p in zip(daccs_cats, sizes, pcts)
]

# 4. Plot standalone DACCS pie chart with DACCS-specific legend
fig, ax = plt.subplots(figsize=(12, 7.5))
fig.patch.set_facecolor("white")

ax.pie(
    sizes,
    labels=pie_labels,
    colors=pie_colors,
    startangle=90,
    counterclock=False,
    wedgeprops=dict(edgecolor="white", linewidth=1.1),
    textprops=dict(fontsize=8.5),
    labeldistance=1.08,
)

legend_handles = [
    mpatches.Patch(
        color=FIXED_COLOR_MAP[c],
        label=f"{LEGEND_LABELS[c]} ({v}, {p:.1f}%)",
    )
    for c, v, p in zip(daccs_cats, sizes, pcts)
]

ax.legend(
    handles=legend_handles,
    title="Co-Benefit Categories",
    bbox_to_anchor=(1.03, 0.5),
    loc="center left",
    fontsize=8.5,
    title_fontsize=9.5,
    frameon=True,
    facecolor="#FAFAFA",
    edgecolor="#DDDDDD",
)

ax.set_title(
    "DACCS Co-Benefit Categories",
    fontsize=13,
    fontweight="bold",
    loc="left",
    pad=14,
)

# =============================================================================
# Plot 2a: Co-benefit categories by year across CDR methods (biochar, OAE, ERW, AR, IFM)
# =============================================================================
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Renamed & wrapped labels
label_map = {
    "crop_yield_growth": "Crop Yield\n& Growth",
    "soil_organic_carbon": "Soil Organic\nCarbon",
    "renewable_energy_integration": "Renewable Energy\nIntegration",
    "technology_innovation_knowledge": "Tech Innovation\n& Knowledge",
    "air_quality": "Air Quality",
    "biodiversity_terrestrial_ecosystems": "Terrestrial Biodiversity\n& Ecosystems",
    "employment_livelihoods": "Employment\n& Livelihoods",
    "soil_health_fertility": "Soil Health\n& Fertility",
    "co2_utilisation_circular_economy": "CO2 Utilisation &\nCircular Econ.",
    "nutrient_supply": "Nutrient Supply",
    "industrialisation_infrastructure": "Industrialisation &\nInfrastructure",
    "risk_tradeoff": "Risk / Trade-off\n(Explicit)",
    "marine_ecosystems_ocean_acidification": "Marine Ecosystems &\nOcean Acidification Mitigation",
    "waste_valorisation": "Waste Valorisation",
    "water_cycle_regulation": "Water Cycle\nRegulation",
    "ghg_emission_reduction": "GHG Emission\nReduction",
    "land_use": "Land Use", 
    "water_quality": "Water Quality", 
    "erosion_reduction": "Erosion Reduction", 
    "plant_health_resilience": "Improved Plant Health\n& Resilience", 
    "energy_security_resilience": "Energy Security",
}

ALL_CATEGORIES = list(label_map.keys())

# 1) Fixed color map across 5 CDR methods
base20 = [mcolors.to_hex(c) for c in plt.get_cmap("tab20").colors]
colors_20 = [base20[i] for i in range(0, 20, 2)] + [base20[i] for i in range(1, 20, 2)]
FIXED_COLOR_MAP = {cat: colors_20[i % len(colors_20)] for i, cat in enumerate(ALL_CATEGORIES)}

# Single-line versions of your renamed labels for the legend
LEGEND_LABELS = {
    cat: label_map[cat].replace("\n", " ") for cat in ALL_CATEGORIES
}

# 2) Paths to 5 CDR method long CSVs
base_dir = "A:/school/NTU/ES3008/sbert files/cobenefits"
methods = [
    ("AR (Afforestation / Reforestation)", f"A:/school/NTU/ES3008/sbert files/cobenefits/ar_cobenefits_results/ar_cobenefits_paper_category_long.csv"),
    ("IFM (Improved Forest Management)",   f"A:/school/NTU/ES3008/sbert files/cobenefits/ifm_cobenefits_results/ifm_cobenefits_paper_category_long.csv"),
    ("Biochar",                            f"A:/school/NTU/ES3008/sbert files/cobenefits/biochar_cobenefits_results/biochar_cobenefits_paper_category_long.csv"),
    ("EW (Enhanced Rock Weathering)",      f"A:/school/NTU/ES3008/sbert files/cobenefits/ew_cobenefits_results/ew_cobenefits_paper_category_long.csv"),
    ("OAE (Ocean Alkalinity Enhancement)", f"A:/school/NTU/ES3008/sbert files/cobenefits/oae_cobenefits_results/oae_cobenefits_paper_category_long.csv")
]

# 3) 2x3 subplot grid for all 6 CDR methods
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.patch.set_facecolor("white")
axes = axes.flatten()
# Remove / hide the empty 6th subplot (bottom-right)
empty_ax = axes[-1]
empty_ax.axis("off")
bbox = empty_ax.get_position()

categories_seen = set()

for ax, (title, csv_path) in zip(axes, methods):
    df = pd.read_csv(csv_path)

    assigned_mask = df["assigned"].astype(str).str.strip().str.lower().isin(["true", "1"])
    sub = df[assigned_mask].copy()

    if sub.empty:
        ax.set_title(title, fontweight="bold", loc="left")
        ax.text(0.5, 0.5, "No assigned rows", ha="center", va="center", transform=ax.transAxes)
        continue

    cat_year = (
        sub.groupby(["Year", "category"])["EID"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )

    ordered_cols = [c for c in ALL_CATEGORIES if c in cat_year.columns] + [
        c for c in cat_year.columns if c not in ALL_CATEGORIES
    ]
    cat_year = cat_year[ordered_cols]
    categories_seen.update(ordered_cols)

    bar_colors = [FIXED_COLOR_MAP.get(c, "#7f7f7f") for c in ordered_cols]

    cat_year.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=0.68,
        color=bar_colors,
        legend=False,
    )

    ax.set_title(title, fontweight="bold", fontsize=11, loc="left")
    ax.set_xlabel("Year", fontweight="bold", fontsize=9)
    ax.set_ylabel("Number of Unique Papers", fontweight="bold", fontsize=9)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    ax.set_axisbelow(True)

# 4) Unified legend using your renamed labels
legend_cats = [c for c in ALL_CATEGORIES if c in categories_seen] + [
    c for c in sorted(categories_seen) if c not in ALL_CATEGORIES
]
legend_handles = [
    mpatches.Patch(
        color=FIXED_COLOR_MAP.get(c, "#7f7f7f"),
        label=LEGEND_LABELS.get(c, c.replace("_", " ").title()),
    )
    for c in legend_cats
]

# Place the shared legend inside the empty bottom-right slot
fig.legend(
    handles=legend_handles,
    title="Co-Benefit Category",
    loc="center left",
    bbox_to_anchor=(bbox.x0 + 0.01, bbox.y0 + bbox.height / 2),
    fontsize=8.5,
    title_fontsize=9.5,
    frameon=True,
    facecolor="#FAFAFA",
    edgecolor="#DDDDDD",
)

fig.suptitle(
    "Co-Benefit Categories by Publication Year Across CDR Methods",
    fontsize=14,
    fontweight="bold",
    y=0.98,
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(f"A:/school/NTU/ES3008/sbert files/cobenefits/5_cobenefits_year.png", dpi=220)
plt.close(fig)
print("Saved combined 6-panel plot with renamed labels!")


# =============================================================================
# Plot 2b: Co-benefit categories by year for DACCS
# =============================================================================
import os
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd


def make_unique_colors(n):
    pool = []
    for cmap_name in ["tab20", "tab20b", "tab20c"]:
        cmap = plt.get_cmap(cmap_name)
        cols = [mcolors.to_hex(c) for c in cmap.colors]
        interleaved = cols[0::2] + cols[1::2]
        for c in interleaved:
            if c not in pool:
                pool.append(c)
    if n > len(pool):
        extra_needed = n - len(pool)
        for i in range(extra_needed):
            hue = (i / extra_needed) % 1.0
            hex_c = mcolors.to_hex(mcolors.hsv_to_rgb((hue, 0.72, 0.85)))
            if hex_c not in pool:
                pool.append(hex_c)
    return pool[:n]


# DACCS-specific categories & wrapped labels
label_map = {
    "crop_yield_growth": "Crop Yield\n& Growth",
    "soil_organic_carbon": "Soil Organic\nCarbon",
    "renewable_energy_integration": "Renewable Energy\nIntegration",
    "technology_innovation_knowledge": "Tech Innovation\n& Knowledge",
    "air_quality": "Air Quality",
    "biodiversity_terrestrial_ecosystems": "Terrestrial Biodiversity\n& Ecosystems",
    "employment_livelihoods": "Employment\n& Livelihoods",
    "soil_health_fertility": "Soil Health\n& Fertility",
    "co2_utilisation_circular_economy": "CO2 Utilisation &\nCircular Econ.",
    "nutrient_supply": "Nutrient Supply",
    "industrialisation_infrastructure": "Industrialisation &\nInfrastructure",
    "risk_tradeoff": "Risk / Trade-off\n(Explicit)",
    "marine_ecosystems_ocean_acidification": "Marine Ecosystems &\nOcean Acidification Mitigation",
    "waste_valorisation": "Waste Valorisation",
    "water_cycle_regulation": "Water Cycle\nRegulation",
    "ghg_emission_reduction": "GHG Emission\nReduction",
    "economic_opportunities_jobs": "Economic Opportunities\n& Jobs",
    "industrial_development_infrastructure": "Industrial Development\n& Infrastructure",
    "waste_heat_energy_integration": "Waste Heat &\nEnergy Integration",
    "energy_security_resilience": "Energy Security\n& Resilience",
    "environmental_health_benefits": "Environmental Health\nBenefits",
    "water_management_benefits": "Water Management\nBenefits",
    "land_ecosystem_synergies": "Land & Ecosystem\nSynergies",
}

ALL_CATEGORIES = list(label_map.keys())
LEGEND_LABELS = {cat: label_map[cat].replace("\n", " ") for cat in ALL_CATEGORIES}

# 1) Load DACCS data (CSV if available, otherwise Excel sheet 'paper_category_long')
base_dir = "A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results"
csv_path = f"{base_dir}/daccs_cobenefits_paper_category_long.csv"
xlsx_path = f"{base_dir}/daccs_cobenefits_results.xlsx"

if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
else:
    df = pd.read_excel(xlsx_path, sheet_name="paper_category_long")

# 2) Filter to assigned == TRUE
assigned_mask = (
    df["assigned"].astype(str).str.strip().str.lower().isin(["true", "1"])
)
sub = df[assigned_mask].copy()

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor("white")

if sub.empty:
    ax.set_title("DACCS Co-Benefit Categories by Publication Year", fontweight="bold", loc="left")
    ax.text(0.5, 0.5, "No assigned rows", ha="center", va="center", transform=ax.transAxes)
else:
    cat_year = (
        sub.groupby(["Year", "category"])["EID"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )

    ordered_cols = [c for c in ALL_CATEGORIES if c in cat_year.columns] + [
        c for c in cat_year.columns if c not in ALL_CATEGORIES
    ]
    cat_year = cat_year[ordered_cols]

    # 3) Assign a unique color to every category in ordered_cols
    unique_palette = make_unique_colors(len(ordered_cols))
    cat_color_map = {cat: col for cat, col in zip(ordered_cols, unique_palette)}
    bar_colors = [cat_color_map[c] for c in ordered_cols]

    cat_year.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        width=0.68,
        color=bar_colors,
        legend=False,
    )

    ax.set_title(
        "DACCS Co-Benefit Categories by Publication Year",
        fontweight="bold",
        fontsize=12,
        loc="left",
    )
    ax.set_xlabel("Year", fontweight="bold", fontsize=10)
    ax.set_ylabel("Number of Unique Papers", fontweight="bold", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#AAAAAA")
    ax.set_axisbelow(True)

    legend_handles = [
        mpatches.Patch(
            color=cat_color_map[c],
            label=LEGEND_LABELS.get(c, c.replace("_", " ").title()),
        )
        for c in ordered_cols
    ]
    ax.legend(
        handles=legend_handles,
        title="DACCS Co-Benefit Category",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8.5,
        title_fontsize=9.5,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#DDDDDD",
    )

plt.tight_layout()
plt.savefig(f"{base_dir}/daccs_cobenefits_by_year.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Saved DACCS plot with unique colors per category!")


# =============================================================================
# Plot 3: Publications by first-author-affiliation and study country
# =============================================================================
# Change paths and method label accordingly!
XLSX_PATH = "A:/school/NTU/ES3008/sbert files/cobenefits/ew_cobenefits_results/ew_cobenefits_results.xlsx"
OUT_PNG = "A:/school/NTU/ES3008/sbert files/cobenefits/ew_cobenefits_results/ew_country.png"
METHOD_LABEL = "EW"
TOP_N = 12  # number of countries to display on the x-axis

# 1. Load total papers N for % fallback if needed
papers = pd.read_excel(XLSX_PATH, sheet_name="papers")
N = papers["EID"].nunique() if "EID" in papers.columns else len(papers)

aff = pd.read_excel(XLSX_PATH, sheet_name="affiliation_country_summary")
sc = pd.read_excel(XLSX_PATH, sheet_name="study_country_summary")

# 2. Standardise columns and compute % if missing
aff_col = "first_affiliation_country" if "first_affiliation_country" in aff.columns else "country"
aff = aff.rename(columns={aff_col: "country"})
if "pct_of_papers" not in aff.columns:
    aff["pct_of_papers"] = (100 * aff["n_papers"] / N).round(1)
if "pct_of_papers" not in sc.columns:
    sc["pct_of_papers"] = (100 * sc["n_papers"] / N).round(1)

aff_df = (
    aff[aff["country"].notna() & (aff["country"] != "Not specified")][["country", "n_papers", "pct_of_papers"]]
    .rename(columns={"n_papers": "aff_n", "pct_of_papers": "aff_pct"})
)
sc_df = (
    sc[sc["country"].notna() & (sc["country"] != "Not specified")][["country", "n_papers", "pct_of_papers"]]
    .rename(columns={"n_papers": "sc_n", "pct_of_papers": "sc_pct"})
)

# 3. Merge both summaries by country and pick top N
df = pd.merge(aff_df, sc_df, on="country", how="outer").fillna(0)
df["aff_n"] = df["aff_n"].astype(int)
df["sc_n"] = df["sc_n"].astype(int)
df = df.sort_values(["aff_n", "sc_n"], ascending=False).head(TOP_N)

# 4. Plot grouped bars (1 affiliation bar + 1 study bar per country)
x = np.arange(len(df))
width = 0.38
max_n = max(df["aff_n"].max(), df["sc_n"].max(), 1)
max_pct = max(df["aff_pct"].max(), df["sc_pct"].max(), 1.0)

fig, ax1 = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor("white")

bars_aff = ax1.bar(x - width / 2, df["aff_n"], width, label="Affiliation Country", color="#2e75b6")
bars_sc = ax1.bar(x + width / 2, df["sc_n"], width, label="Study Country", color="#548235")

ax1.set_xlabel("Country", fontweight="bold")
ax1.set_ylabel("Number of Papers (n)", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(df["country"], rotation=30, ha="right")
ax1.set_ylim(0, max_n * 1.22)

# Secondary y-axis aligned to % of papers
ax2 = ax1.twinx()
ax2.set_ylabel("% of Papers", fontweight="bold")
ax2.set_ylim(0, max_pct * 1.22)

# Label each bar with count and %
for bar, pct in zip(bars_aff, df["aff_pct"]):
    h = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        h + max_n * 0.015,
        f"{int(h)}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#1f4e78",
    )

for bar, pct in zip(bars_sc, df["sc_pct"]):
    h = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width() / 2,
        h + max_n * 0.015,
        f"{int(h)}\n({pct:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#385723",
    )

ax1.legend(loc="upper right", frameon=True)
ax1.set_title(
    f"{METHOD_LABEL} Affiliation vs. Study Country (Top {len(df)} Countries, N={N} papers)",
    fontweight="bold",
    loc="left",
)
ax1.spines["top"].set_visible(False)
ax2.spines["top"].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200)
plt.close()
print(f"Saved {OUT_PNG}")



plt.tight_layout()
plt.savefig("A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_pie.png", dpi=220, bbox_inches="tight")
plt.close(fig)
print("Saved daccs_cobenefits_pie.png")
