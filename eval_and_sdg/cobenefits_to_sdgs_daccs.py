#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
map_cobenefits_to_sdgs.py
=========================
Maps the co-benefits found in papers to the UN SDGs for DACCS only.

INPUT   the results workbook written by the co-benefits pipeline (sheets: papers,
        paper_category_long, retrieved_sentences) + cobenefit_configs.py (same folder).

THREE ROUTES (all restricted to the SDGs listed for the method in Sheet1)
  A  category route   each assigned co-benefit category -> the SDGs linked to it in the config
                      (TAXONOMY[category]['sdgs'])                       link_type = synergy
  B  text route       SBERT similarity of the paper's sentences to a description of each SDG
                      (+ keyword evidence)  - catches SDG-relevant statements that did not fall in
                      a co-benefit category                               link_type = synergy
  C  risk route       sentences vs the method's RISK_ITEMS -> the SDGs that risk is linked to
                      (e.g. OAE mining pollution -> SDG 12, 15)           link_type = trade-off

Strong text hits on unlisted SDGs are written to a separate sheet ('sdg_unlisted_hits').
SDG 13 (climate action) is the objective of every CDR method and is reported but flagged 'intrinsic'.
'social' SDGs are listed as SDGs 1-5, 7, 10, 11, 16.

RUN in terminal, and change the paths accordingly:
  
    A:/school/NTU/ES3008/miniconda/python.exe "A:/school/NTU/ES3008/sbert files/cobenefits/map_cobenefits_to_sdgs.py" --method daccs --results_xlsx "A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results/daccs_cobenefits_results.xlsx"

From RStudio's Python console flags are not passed: edit the default= values in main().
"""
import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

from cobenefit_configs import INTRINSIC_SDGS, SDG_NAMES, SOCIAL_SDGS, allowed_sdgs, load_config

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# SDG descriptions (my paraphrases, used as SBERT queries) and keyword evidence
# -----------------------------------------------------------------------------
SDG_DESCRIPTIONS = {
    1: "End poverty in all its forms everywhere.",
    2: "End hunger, achieve food security and improved nutrition and promote sustainable agriculture.",
    3: "Ensure healthy lives and promote well-being for all at all ages.",
    4: "Ensure inclusive and equitable quality education and promote lifelong learning opportunities for all.",
    5: "Achieve gender equality and empower all women and girls.",
    6: "Ensure availability and sustainable management of water and sanitation for all.",
    7: "Ensure access to affordable, reliable, sustainable and modern energy for all.",
    8: "Promote sustained, inclusive and sustainable economic growth, full and productive employment and decent work for all.",
    9: "Build resilient infrastructure, promote inclusive and sustainable industrialization and foster innovation.",
    10: "Reduce inequality within and among countries.",
    11: "Make cities and human settlements inclusive, safe, resilient and sustainable.",
    12: "Ensure sustainable consumption and production patterns.",
    13: "Take urgent action to combat climate change and its impacts.",
    14: "Conserve and sustainably use the oceans, seas and marine resources for sustainable development.",
    15: "Protect, restore and promote sustainable use of terrestrial ecosystems, sustainably manage forests, combat desertification, and halt and reverse land degradation and halt biodiversity loss.",
    16: "Promote peaceful and inclusive societies for sustainable development, provide access to justice for all and build effective, accountable and inclusive institutions at all levels.",
    17: "Strengthen the means of implementation and revitalize the Global Partnership for Sustainable Development.",
}
SDG_KW = {
    1: r"poverty|\bpoor\b|income|livelihood\w*|smallholder|vulnerable|household",
    2: r"hunger|food (?:security|production|supply|prices?)|crop yields?|\byields?\b|agricultur\w+|nutrition",
    3: r"\bhealth\b|well-being|mortality|disease|air pollut\w+|illness",
    4: r"education|training|skills|capacity building",
    5: r"gender|women (?:empower\w+)|female (?:empower\w+)|gender equality|",
    6: r"water (?:quality|supply|availab\w+|regulation|resources?|use)|drinking water|sanitation|eutrophic\w+|streamflow|groundwater",
    7: r"renewable|bioenergy|energy (?:access|supply|security)|clean energy",
    8: r"employ\w+|\bjobs?\b|decent work|economic (?:growth|development|opportunit\w+)|labou?r|wages?|revenue",
    9: r"infrastructure|innovation|industr\w+|technolog\w+",
    10: r"inequalit\w+|equity|marginali[sz]ed|just transition",
    11: r"urban|cities|\bcity\b|waste management|air quality|housing|liveab\w+|safety|urban resilience",
    12: r"sustainable (?:production|consumption|resource)|recycl\w+|\bwaste\b|circular|resource efficiency|pollution|supply chain",
    13: r"climate (?:change|mitigation|adaptation|resilience)|greenhouse|negative emissions|carbon (?:removal|sequestration|storage)",
    14: r"marine|\bocean\w*|coastal|fisher\w+|acidification|reefs?|aquatic|\bsea\b|(?:marine|aquatic)\s+(?:ecosystems?|organisms?|animals?|communit\w+)",
    15: r"biodiversity|forest\w*|\bsoils?\b|land degradation|erosion|desertif\w+|habitat\w*|terrestrial|ecosystem\w*",
    16: r"governance|institution\w*|accountab\w+|transparen\w+|regulat\w+|justice|polic(?:y|ies)",
    17: r"partnership\w*|cooperation|finance|technology transfer|collaborat\w+",
}
SDG_RX = {k: re.compile(v, re.I) for k, v in SDG_KW.items()}

# Maps DACCS-specific category names -> (canonical_taxonomy_key, fallback_sdgs)
DACCS_CATEGORY_ALIASES = {
    "economic_opportunities_jobs": ("employment_livelihoods", [8, 9]),
    "environmental_health_benefits": ("air_quality", [3, 11, 12]),
    "industrial_development_infrastructure": (
        "industrialisation_infrastructure",
        [9, 12],
    ),
    "land_ecosystem_synergies": ("biodiversity_terrestrial_ecosystems", [15]),
    "waste_heat_energy_integration": ("renewable_energy_integration", [7, 9, 12]),
    "water_management_benefits": ("water_quality", [6, 12]),
}
# -----------------------------------------------------------------------------
# Embedding backends (same as the pipeline)
# -----------------------------------------------------------------------------
class SBERT:
    def __init__(self, model_name):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("pip install sentence-transformers")
        self.model = SentenceTransformer(model_name)

    def fit(self, corpus):
        return self

    def encode(self, texts, batch_size=64):
        texts = list(texts)
        return np.asarray(self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                            show_progress_bar=len(texts) > 200), dtype=np.float32)


class TfidfSVD:
    """Offline lexical FALLBACK for debugging only (not semantic)."""

    def __init__(self, dims=200):
        self.dims = dims

    def fit(self, corpus):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        X = self.vec.fit_transform(corpus)
        self.svd = TruncatedSVD(max(2, min(self.dims, X.shape[1] - 1, X.shape[0] - 1)), random_state=0).fit(X)
        return self

    def encode(self, texts, batch_size=64):
        Z = self.svd.transform(self.vec.transform(list(texts)))
        return (Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)).astype(np.float32)


def split_sentences(text):
    if not isinstance(text, str):
        return []
    text = re.sub(r"\s*(©|\(c\)\s*\d{4}).*$", "", text, flags=re.S)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[“\"'])", re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text))
    return [p.replace("<DOT>", ".").strip() for p in parts if len(p.split()) >= 5]


# -----------------------------------------------------------------------------
# Scoring helper: per paper and per query, best similarity + sentence + keyword hits
# -----------------------------------------------------------------------------
def score_queries(sents, E, Q, rx_list, hi, lo):
    """Returns a DataFrame EID x query with sim, evidence sentence, kw_hits, assigned."""
    S = E @ Q.T
    texts = sents["sentence"].values
    rows = []
    for eid, idx in sents.groupby("EID").indices.items():
        sub = S[idx]
        for j in range(Q.shape[0]):
            k = int(sub[:, j].argmax())
            smax = float(sub[k, j])
            kw = int(sum(bool(rx_list[j].search(t)) for t in texts[idx]))
            rows.append(dict(EID=eid, q=j, score=round(smax, 3), kw_hits=kw, evidence_sentence=texts[idx][k],
                             assigned=(smax >= hi) or (smax >= lo and kw > 0)))
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="daccs", help="biochar | oae | ifm | ar | ew | daccs")
    ap.add_argument("--results_xlsx", default="A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results/daccs_cobenefits_results.xlsx")
    ap.add_argument("--outdir", default="A:/school/NTU/ES3008/sbert files/cobenefits/daccs_cobenefits_results/daccs_sdg_mapping")
    ap.add_argument("--scope", choices=["retrieved", "all"], default="retrieved",
                    help="sentences used by the text and risk routes (all needs --scopus_csv)")
    ap.add_argument("--scopus_csv", default=None)
    ap.add_argument("--backend", choices=["sbert", "tfidf"], default="sbert", help="'tfidf' = offline debug only")
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2")
    ap.add_argument("--sdg_hi", type=float, default=0.65, help="text route: similarity that alone assigns an SDG")
    ap.add_argument("--sdg_lo", type=float, default=0.55, help="text route: similarity that assigns an SDG if a keyword also hits")
    ap.add_argument("--risk_hi", type=float, default=0.65)
    ap.add_argument("--risk_lo", type=float, default=0.55)
    ap.add_argument("--include_intrinsic", action="store_true", help="also assign SDG 13 from the text route")
    ap.add_argument("--no_text_route", action="store_true", help="category route only (no embeddings needed)")
    ap.add_argument("--no_risks_row_sdgs", action="store_true",
                    help="do not allow SDGs that Sheet1 only typed in the 'risks' row")
    args = ap.parse_args()

    cfg = load_config(args.method)
    listed = set(cfg["SDG"]["listed"])
    risks_row = set(cfg["SDG"].get("from_risks_row", []))
    allowed = listed if args.no_risks_row_sdgs else (listed | risks_row)
    outdir = args.outdir or f"{args.method}_sdg_mapping"
    os.makedirs(outdir, exist_ok=True)
    print(f"Method: {cfg['label']} | SDGs listed in Sheet1: {sorted(listed)}"
          + (f" | typed in risks row: {sorted(risks_row)}" if risks_row else ""))

    # ---------------- load pipeline results ----------------
    x = pd.ExcelFile(args.results_xlsx)
    papers = x.parse("papers")
    cat_long = x.parse("paper_category_long")
    ret = x.parse("retrieved_sentences")
    cat_long["assigned"] = cat_long["assigned"].astype(bool)
    meta = papers[[c for c in ["EID", "Title", "Year", "DOI"] if c in papers.columns]].drop_duplicates("EID")
    N = len(meta)

    # ---------------- ROUTE A: category -> SDG ----------------
    c2s = dict(cfg["COBENEFIT_TO_SDG"])
    for raw_cat, (canon_cat, fallback_sdgs) in DACCS_CATEGORY_ALIASES.items():
        if raw_cat not in c2s:
            if canon_cat in c2s and c2s[canon_cat]:
                c2s[raw_cat] = c2s[canon_cat]
            else:
                c2s[raw_cat] = [s for s in fallback_sdgs if s in allowed]

    unknown = sorted(set(cat_long["category"]) - set(c2s) - {"risk_tradeoff"})
    if unknown:
        print(f"WARNING: categories in the results that are not in the '{args.method}' config: {unknown}\n"
              f"         (was the pipeline run with a different method config?)  They are reported as unmapped.")
    links = []
    for r in cat_long[cat_long["assigned"] & cat_long["category"].isin(c2s)].itertuples():
        for sdg in c2s[r.category]:
            links.append(dict(EID=r.EID, sdg=sdg, link_type="synergy", route="category", via=r.category,
                              score=r.sim_max, evidence_sentence=r.evidence_sentence))
    unmapped = []
    for cat, g in cat_long[cat_long["assigned"] & (cat_long["category"] != "risk_tradeoff")].groupby("category"):
        if not c2s.get(cat):
            unmapped.append(dict(category=cat, n_papers=g["EID"].nunique(),
                                 reason="not in config" if cat not in c2s else "no SDG in this method's Sheet1 list fits"))

    if "discovered_category" in papers.columns and not args.no_text_route:
        disc_df = (papers[["EID", "discovered_category"]].dropna()
                   .assign(discovered_category=lambda d: d["discovered_category"].str.split("; "))
                   .explode("discovered_category"))
        disc_df = disc_df[disc_df["discovered_category"].str.strip() != ""].drop_duplicates()
        if not disc_df.empty:
            embedder_disc = SBERT(args.model) if args.backend == "sbert" else TfidfSVD()
            cand_sdgs = sorted(s for s in allowed if (args.include_intrinsic or s not in INTRINSIC_SDGS))
            unique_topics = sorted(disc_df["discovered_category"].unique())
            clean_topics = [re.sub(r"^discovered:\s*", "", t).replace(" / ", ", ") for t in unique_topics]
            sdg_texts = [SDG_DESCRIPTIONS[s] for s in cand_sdgs]
            embedder_disc.fit(clean_topics + sdg_texts)
            sim_mat = embedder_disc.encode(clean_topics) @ embedder_disc.encode(sdg_texts).T
            topic_to_sdgs = {}
            for idx_t, raw_topic in enumerate(unique_topics):
                matched = []
                for idx_s, sdg_id in enumerate(cand_sdgs):
                    sc_val = float(sim_mat[idx_t, idx_s])
                    kw_hit = bool(SDG_RX[sdg_id].search(clean_topics[idx_t]))
                    if sc_val >= 0.45 or (sc_val >= 0.35 and kw_hit):
                        matched.append((sdg_id, round(sc_val, 3)))
                topic_to_sdgs[raw_topic] = matched
            for row in disc_df.itertuples():
                for sdg_id, sc_val in topic_to_sdgs.get(row.discovered_category, []):
                    links.append(dict(EID=row.EID, sdg=sdg_id, link_type="synergy", route="discovered_topic",
                                      via=row.discovered_category, score=sc_val,
                                      evidence_sentence=row.discovered_category))
            for raw_topic, grp in disc_df.groupby("discovered_category"):
                if not topic_to_sdgs.get(raw_topic):
                    unmapped.append(dict(category=raw_topic, n_papers=int(grp["EID"].nunique()),
                                         reason="data-driven category: below SDG similarity threshold for listed SDGs"))
    elif "discovered_category" in papers.columns:
        disc = papers["discovered_category"].dropna().str.split("; ").explode()
        for cat, n in disc.value_counts().items():
            unmapped.append(dict(category=cat, n_papers=int(n), reason="data-driven category: no SDG link defined"))
    print(f"ROUTE A: {len(links)} category->SDG links")


    # ---------------- ROUTES B and C: text -> SDG, risk -> SDG ----------------
    unlisted = pd.DataFrame()
    if not args.no_text_route:
        if args.scope == "all":
            if not args.scopus_csv:
                sys.exit("--scope all needs --scopus_csv")
            raw = pd.read_csv(args.scopus_csv).drop_duplicates("EID")
            raw = raw[raw["EID"].isin(meta["EID"])]
            sents = pd.DataFrame([dict(EID=e, sentence=s) for e, a in zip(raw["EID"], raw["Abstract"])
                                  for s in split_sentences(a)])
        else:
            sents = ret[["EID", "sentence"]].dropna().copy()
        sents = sents.reset_index(drop=True)

        sdg_ids = [s for s in range(1, 18)]
        risk_items = cfg.get("RISK_ITEMS", {})
        q_texts = [SDG_DESCRIPTIONS[s] for s in sdg_ids] + [v["desc"] for v in risk_items.values()]
        embedder = SBERT(args.model) if args.backend == "sbert" else TfidfSVD()
        embedder.fit(list(sents["sentence"]) + q_texts)
        print(f"Embedding {len(sents)} sentences ({args.scope}) with backend={args.backend}"
              + (" [DEBUG ONLY]" if args.backend == "tfidf" else ""))
        E = embedder.encode(sents["sentence"].tolist())
        Q = embedder.encode(q_texts)

        # B: SDG text route
        sc = score_queries(sents, E, Q[:17], [SDG_RX[s] for s in sdg_ids], args.sdg_hi, args.sdg_lo)
        sc["sdg"] = sc["q"].map(lambda j: sdg_ids[j])
        sc = sc[sc["assigned"]]
        hits_unlisted = sc[~sc["sdg"].isin(allowed)]
        unlisted = (hits_unlisted.groupby("sdg").agg(n_papers=("EID", "nunique"), best_score=("score", "max"),
                                                      example=("evidence_sentence", "first")).reset_index()
                    .assign(sdg_name=lambda d: d["sdg"].map(SDG_NAMES)).sort_values("n_papers", ascending=False))
        keep = sc[sc["sdg"].isin(allowed) & (args.include_intrinsic | ~sc["sdg"].isin(INTRINSIC_SDGS))]
        for r in keep.itertuples():
            links.append(dict(EID=r.EID, sdg=r.sdg, link_type="synergy", route="text", via="text similarity",
                              score=r.score, evidence_sentence=r.evidence_sentence))
        print(f"ROUTE B: {len(keep)} text->SDG links ({len(hits_unlisted)} hits on SDGs not listed for this method)")

        # C: risk route
        if risk_items:
            names = list(risk_items)
            rs = score_queries(sents, E, Q[17:], [re.compile(v["kw"], re.I) for v in risk_items.values()],
                               args.risk_hi, args.risk_lo)
            rs = rs[rs["assigned"]]
            n0 = len(links)
            for r in rs.itertuples():
                for sdg in cfg["RISK_TO_SDG"][names[r.q]]:
                    links.append(dict(EID=r.EID, sdg=sdg, link_type="trade-off", route="risk text",
                                      via=names[r.q], score=r.score, evidence_sentence=r.evidence_sentence))
            print(f"ROUTE C: {len(links) - n0} risk->SDG links")

    # ---------------- combine ----------------
    L = pd.DataFrame(links, columns=["EID", "sdg", "link_type", "route", "via", "score", "evidence_sentence"])
    if L.empty:
        sys.exit("No SDG links found. Check that the results workbook matches --method.")
    L = L.sort_values("score", ascending=False)
    agg = (L.groupby(["EID", "sdg", "link_type"], sort=False)
           .agg(routes=("route", lambda s: "; ".join(sorted(set(s)))),
                via=("via", lambda s: "; ".join(dict.fromkeys(s))),
                best_score=("score", "max"), evidence_sentence=("evidence_sentence", "first")).reset_index())
    agg["n_routes"] = agg["routes"].str.count(";") + 1
    agg["sdg_name"] = agg["sdg"].map(SDG_NAMES)
    agg["social_sdg"] = agg["sdg"].isin(SOCIAL_SDGS)
    agg["intrinsic_objective"] = agg["sdg"].isin(INTRINSIC_SDGS)
    agg["sdg_source"] = np.where(agg["sdg"].isin(listed), "listed in Sheet1", "typed in risks row only")
    paper_sdg = agg.merge(meta, on="EID", how="left")
    paper_sdg = paper_sdg[["EID", "Title", "Year", "DOI", "sdg", "sdg_name", "link_type", "social_sdg",
                           "intrinsic_objective", "sdg_source", "routes", "n_routes", "via", "best_score",
                           "evidence_sentence"]].sort_values(["sdg", "link_type", "best_score"], ascending=[True, True, False])

    # ---------------- summaries ----------------
    rows = []
    for sdg in sorted(allowed):
        for lt in ("synergy", "trade-off"):
            g = agg[(agg["sdg"] == sdg) & (agg["link_type"] == lt)]
            if g.empty and lt == "trade-off":
                continue
            Lg = L[(L["sdg"] == sdg) & (L["link_type"] == lt)]
            titles = meta.set_index("EID").loc[g["EID"], "Title"].head(3).tolist() if len(g) else []
            rows.append(dict(sdg=sdg, sdg_name=SDG_NAMES[sdg], link_type=lt, n_papers=g["EID"].nunique(),
                             pct_of_papers=round(100 * g["EID"].nunique() / N, 1),
                             n_via_category=Lg.loc[Lg["route"] == "category", "EID"].nunique(),
                             n_via_text=Lg.loc[Lg["route"].isin(["text", "risk text"]), "EID"].nunique(),
                             social_sdg=sdg in SOCIAL_SDGS, intrinsic_objective=sdg in INTRINSIC_SDGS,
                             sdg_source="listed in Sheet1" if sdg in listed else "typed in risks row only",
                             example_titles=" || ".join(titles)))
    sdg_summary = pd.DataFrame(rows).sort_values(["link_type", "n_papers"], ascending=[False, False])

    matrix = (L[L["route"] == "category"].drop_duplicates(["EID", "via", "sdg"])
              .pivot_table(index="via", columns="sdg", values="EID", aggfunc="nunique", fill_value=0)
              .rename_axis("cobenefit_category").reset_index())
    syn = agg[(agg["link_type"] == "synergy") & ~agg["intrinsic_objective"]]
    per_paper = meta.copy()
    grp = lambda d: d.groupby("EID")["sdg"].apply(lambda s: "; ".join(str(v) for v in sorted(set(s))))
    per_paper["synergy_sdgs"] = per_paper["EID"].map(grp(syn))
    per_paper["tradeoff_sdgs"] = per_paper["EID"].map(grp(agg[agg["link_type"] == "trade-off"]))
    per_paper["n_social_synergy_sdgs"] = per_paper["EID"].map(syn[syn["social_sdg"]].groupby("EID")["sdg"].nunique()).fillna(0).astype(int)
    per_paper["n_other_synergy_sdgs"] = per_paper["EID"].map(syn[~syn["social_sdg"]].groupby("EID")["sdg"].nunique()).fillna(0).astype(int)
    per_paper["no_sdg_link"] = per_paper["synergy_sdgs"].isna() & per_paper["tradeoff_sdgs"].isna()
    coverage = pd.DataFrame({"sdg": sorted(listed), "sdg_name": [SDG_NAMES[s] for s in sorted(listed)]})
    coverage["n_papers_synergy"] = coverage["sdg"].map(syn.groupby("sdg")["EID"].nunique()).fillna(0).astype(int)
    coverage["status"] = np.where(coverage["sdg"].isin(INTRINSIC_SDGS), "intrinsic objective",
                                  np.where(coverage["n_papers_synergy"] == 0, "listed in Sheet1 but no paper found", "ok"))

    print(f"\nPapers: {N} | with >=1 co-benefit SDG: {int(per_paper['synergy_sdgs'].notna().sum())} "
          f"| with a social SDG: {int((per_paper['n_social_synergy_sdgs'] > 0).sum())} "
          f"| with a trade-off SDG: {int(per_paper['tradeoff_sdgs'].notna().sum())} | no link: {int(per_paper['no_sdg_link'].sum())}")
    print(sdg_summary[["sdg", "sdg_name", "link_type", "n_papers", "n_via_category", "n_via_text", "social_sdg"]].to_string(index=False))
    if unmapped:
        print("\nCo-benefit categories with NO SDG link:\n" + pd.DataFrame(unmapped).to_string(index=False))

    # ---------------- write ----------------
    outputs = {"sdg_summary": sdg_summary, "paper_sdg_links": paper_sdg, "cobenefit_sdg_matrix": matrix,
               "paper_level": per_paper, "unmapped_cobenefits": pd.DataFrame(unmapped),
               "sdg_coverage_check": coverage, "sdg_unlisted_hits": unlisted}
    for name, df in outputs.items():
        df.to_csv(os.path.join(outdir, f"{args.method}_{name}.csv"), index=False)
    with pd.ExcelWriter(os.path.join(outdir, f"{args.method}_cobenefit_sdg_mapping.xlsx"), engine="openpyxl") as xw:
        for name, df in outputs.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        s = sdg_summary[sdg_summary["link_type"] == "synergy"].sort_values("sdg", ascending=False)
        # Get percentage mapping for trade-offs as well
        t_pct = sdg_summary[sdg_summary["link_type"] == "trade-off"].set_index("sdg")["pct_of_papers"]
        
        fig, ax = plt.subplots(figsize=(8, max(3, 0.55 * len(s))))
        y = np.arange(len(s))
        
        # Plot percentages instead of absolute paper counts
        ax.barh(y + 0.2, s["pct_of_papers"], 0.4, label="co-benefit (synergy)",
                color=["#548235" if v else "#2e75b6" for v in s["social_sdg"]])
        ax.barh(y - 0.2, s["sdg"].map(t_pct).fillna(0), 0.4, label="risk (trade-off)", color="#c55a11")
        ax.set_yticks(y); ax.set_yticklabels([f"SDG {a}: {b}" for a, b in zip(s["sdg"], s["sdg_name"])])
        ax.set_xlabel("percentage of papers (%)"); ax.set_title(f"{cfg['label']}: percentage of papers per SDG") # Changed label
        ax.legend(); ax.tick_params(axis='y', labelsize=5); ax.tick_params(axis='x', labelsize=8)
        plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{args.method}_sdg_counts.png"), dpi=200); plt.close()
    except Exception as e:
        print("(plot skipped:", e, ")")
    print(f"\nDone. Results in ./{outdir}/")


if __name__ == "__main__":
    main()
