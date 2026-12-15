"""Gene-set tests over published differential-expression results."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom, mannwhitneyu, spearmanr

DATA_DIR = Path(__file__).resolve().parent / "data"
ATLAS_PATH = DATA_DIR / "Clarence_et_al_SupplData.parquet"
NIGRA_PATH = DATA_DIR / "Catching_et_al_Table_S2.parquet"

REGIONS = {
    "DMNX": ("AMP-PD", "DMNX", "Dorsal motor nucleus of the vagus nerve"),
    "GPI": ("AMP-PD", "GPI", "Globus pallidus internus"),
    "PMC": ("AMP-PD", "PMC", "Primary motor cortex"),
    "PFC": ("AMP-PD", "PFC", "Prefrontal cortex"),
    "PVC": ("AMP-PD", "PVC", "Primary visual cortex"),
    "SN_ASAP": ("ASAP", "SN", "Substantia nigra"),
    "MFG_ASAP": ("ASAP", "MFG", "Middle frontal gyrus"),
    "PFC_ASAP": ("ASAP", "PFC", "Prefrontal cortex"),
}
JOINT_MODELS = {
    "all_AMP": "AMP-PD · joint",
    "all_ASAP": "ASAP · joint",
    "all_AMP_donorid_cova": "AMP-PD · covariate model",
}
RANKINGS = {
    "Signed t-statistic": ("t", False),
    "Absolute t-statistic": ("t", True),
    "Signed log fold change": ("logFC", False),
}
ATLAS_CELLS = {
    "DOPA": "Dopaminergic neurons", "Chol": "Cholinergic neurons",
    "Chol_signature": "Cholinergic signature", "EN": "Excitatory neurons",
    "IN": "Inhibitory neurons", "IN_MSN": "Medium spiny neurons",
    "MSN_signature": "Medium spiny neuron signature", "Astro": "Astrocytes",
    "Oligo": "Oligodendrocytes", "OPC": "Oligodendrocyte precursors",
    "OPC/Oligo": "OPCs / oligodendrocytes", "Myeloid": "Myeloid cells",
    "Adaptive": "Adaptive immune cells", "Endo": "Endothelial cells",
    "Mural": "Mural cells", "Endo/Mural": "Endothelial / mural cells",
    "Ependymal": "Ependymal cells",
}
NIGRA_CELLS = {
    "DaN": "Dopaminergic neurons", "InN": "Inhibitory neurons",
    "Astro": "Astrocytes", "Oligo": "Oligodendrocytes",
    "OPC": "Oligodendrocyte precursors", "MG": "Microglia",
    "EC": "Endothelial cells", "PC": "Pericytes", "FB": "Fibroblasts",
}
# Match broad annotations. ASAP mural cells are broader than Catching pericytes.
SN_MATCHES = {"InN": "IN", "Astro": "Astro", "Oligo": "Oligo", "OPC": "OPC",
              "MG": "Myeloid", "EC": "Endo"}


def parse_genes(value):
    return list(dict.fromkeys(gene for gene in re.split(r"[\s,;]+", value) if gene))


def validate_keys(frame, keys):
    if frame[keys].isna().any().any() or frame[keys].eq("").any().any():
        raise ValueError(f"Missing identifiers for {', '.join(keys)}.")
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate rows for {', '.join(keys)}.")
    return frame


def load_atlas(path=ATLAS_PATH):
    columns = ["Dataset", "Region", "assay", "ID", "t", "logFC", "P.Value", "adj.P.Val"]
    if Path(path).suffix.lower() == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
    else:
        numeric = columns[4:]
        frame = pd.read_csv(path, usecols=columns, keep_default_na=False,
                            na_values={name: ["", "NA"] for name in numeric})
    frame = frame.rename(columns={"assay": "Cell", "ID": "Gene", "P.Value": "p", "adj.P.Val": "q"})
    return validate_keys(frame, ["Dataset", "Region", "Cell", "Gene"])


def load_nigra(path=NIGRA_PATH):
    names = {"gene": "Gene", "celltype": "Cell", "diagnosis": "Contrast", "logfc": "logFC",
             "p-value": "p", "adj. p-value": "q"}
    if Path(path).suffix.lower() == ".parquet":
        frame = pd.read_parquet(path, columns=list(names))
    else:
        frame = pd.read_excel(path, sheet_name="Sheet1", usecols=list(names), keep_default_na=False)
        frame = frame.loc[~frame.eq("").all(axis=1)].copy()
        for column in ["logfc", "p-value", "adj. p-value"]:
            frame[column] = pd.to_numeric(frame[column])
    frame = frame.rename(columns=names)
    return validate_keys(frame, ["Contrast", "Cell", "Gene"])


def eligible_rows(frame, background):
    return frame if background is None else frame.loc[frame["Gene"].isin(background)]


def add_fdr(frame, p_column, q_column):
    valid = frame[p_column].notna()
    frame[q_column] = np.nan
    if valid.any():
        frame.loc[valid, q_column] = false_discovery_control(frame.loc[valid, p_column].to_numpy())


def rank_test(scores, is_target):
    targets = scores[is_target]
    other = scores[~is_target]
    if not len(targets) or not len(other):
        return np.nan, np.nan
    # U assigns half credit to ties, with the same asymptotic test as PsychAD.
    test = mannwhitneyu(targets, other, alternative="two-sided", method="asymptotic")
    return test.statistic / (len(targets) * len(other)), test.pvalue


def run_atlas(atlas, targets, background=None, ranking="Signed t-statistic", include_joint=False):
    column, absolute = RANKINGS[ranking]
    rows = []
    for (dataset, region, cell), group in atlas.groupby(["Dataset", "Region", "Cell"], sort=False):
        if region not in REGIONS and (not include_joint or region not in JOINT_MODELS):
            continue
        available = group.loc[np.isfinite(group[column])]
        used = eligible_rows(available, background)
        is_target = used["Gene"].isin(targets).to_numpy()
        scores = used[column].to_numpy()
        auc, p = rank_test(np.abs(scores) if absolute else scores, is_target)
        matched = set(used.loc[is_target, "Gene"])
        rows.append({"Dataset": dataset, "Region": region, "Cell": cell, "AUROC": auc,
                     "Target n": int(is_target.sum()), "Comparison n": int((~is_target).sum()),
                     "Eligible n": len(used), "Available n": len(available), "p-value": p, "Ranking": ranking,
                     "Status": ("No eligible targets" if not is_target.any() else
                                "No comparison genes" if is_target.all() else "OK"),
                     "Targets used": ";".join(sorted(matched)),
                     "Targets missing or excluded": ";".join(sorted(set(targets) - matched))})
    result = pd.DataFrame(rows)
    add_fdr(result, "p-value", "Gene-set FDR")
    return result


def overlap_p(universe, hits, query, overlap):
    if 0 < query < universe and 0 < hits < universe:
        return hypergeom.sf(overlap - 1, universe, hits, query)
    return np.nan


def reported_hits(nigra, targets, background=None, contrast="PD"):
    """Describe target genes among the reported hits for one contrast."""
    contrast_rows = nigra.loc[nigra["Contrast"].eq(contrast)]
    rows = []
    for cell, group in contrast_rows.groupby("Cell", sort=False):
        used = eligible_rows(group, background)
        is_target = used["Gene"].isin(targets).to_numpy()
        matches = used.loc[is_target]
        auc, _ = rank_test(used["logFC"].to_numpy(), is_target)
        rows.append({"Catching cell": cell, "Reported hits in background": len(used),
                     "Target hits": len(matches), "Target up": int(matches["logFC"].gt(0).sum()),
                     "Target down": int(matches["logFC"].lt(0).sum()),
                     "Within-hit AUROC": auc, "Targets reported": ";".join(sorted(matches["Gene"]))})
    return pd.DataFrame(rows)


def nigra_agreement(atlas, nigra, targets, background=None, atlas_fdr=0.05):
    """Compare Catching's reported PD hits with Clarence's ASAP nigra statistics."""
    sn = atlas.loc[atlas["Dataset"].eq("ASAP") & atlas["Region"].eq("SN_ASAP")]
    pd_hits = nigra.loc[nigra["Contrast"].eq("PD")]
    rows, details = [], []
    for catching_cell, atlas_cell in SN_MATCHES.items():
        reference = sn.loc[sn["Cell"].eq(atlas_cell)]
        reported = eligible_rows(pd_hits.loc[pd_hits["Cell"].eq(catching_cell)], background)
        reference = eligible_rows(reference, background)
        reference = reference.loc[np.isfinite(reference["logFC"]) & np.isfinite(reference["q"])]
        paired = reported.merge(reference, on="Gene", suffixes=("_Catching", "_ASAP"),
                                how="inner", validate="one_to_one")
        query = reference["Gene"].isin(targets)
        asap_hit = reference["q"].lt(atlas_fdr)
        both_hit = paired["q_ASAP"].lt(atlas_fdr)
        paired_target = paired["Gene"].isin(targets)
        signed = paired["logFC_Catching"].ne(0) & paired["logFC_ASAP"].ne(0)
        same = np.sign(paired["logFC_Catching"]).eq(np.sign(paired["logFC_ASAP"]))
        n, catching_n, asap_n = len(reference), len(paired), int(asap_hit.sum())
        shared_n = int(both_hit.sum())
        target_n, target_hits = int(query.sum()), int(paired_target.sum())
        rho = np.nan
        if len(paired) >= 3 and paired["logFC_Catching"].nunique() > 1 and paired["logFC_ASAP"].nunique() > 1:
            rho = spearmanr(paired["logFC_Catching"], paired["logFC_ASAP"]).statistic
        rows.append({
            "Catching cell": catching_cell, "ASAP cell": atlas_cell, "ASAP universe n": n,
            "Catching hits in background": len(reported), "Catching hits in ASAP universe": catching_n,
            "ASAP hits": asap_n, "Shared hits": shared_n,
            "Shared hits with same sign": int((both_hit & signed & same).sum()),
            "Paired nonzero effects": int(signed.sum()), "Paired same sign": int((signed & same).sum()),
            "Same sign (%)": 100 * same[signed].mean(), "Spearman ρ": rho,
            "Study overlap p": overlap_p(n, asap_n, catching_n, shared_n),
            "Targets in ASAP universe": target_n, "Target hits in Catching": target_hits,
            "Target hits in ASAP": int((query & asap_hit).sum()),
            "Target hits in both": int((paired_target & both_hit).sum()),
            "Paired targets with same sign": int((paired_target & signed & same).sum()),
            "Paired targets with nonzero effects": int((paired_target & signed).sum()),
            "Target overlap p (proxy)": overlap_p(n, catching_n, target_n, target_hits),
            "ASAP hit FDR cutoff": atlas_fdr,
        })
        detail = paired[["Gene", "logFC_Catching", "q_Catching", "logFC_ASAP", "q_ASAP"]].rename(columns={
            "logFC_Catching": "Catching logFC", "q_Catching": "Catching gene FDR",
            "logFC_ASAP": "ASAP logFC", "q_ASAP": "ASAP gene FDR",
        })
        details.append(detail.assign(**{"Catching cell": catching_cell, "ASAP cell": atlas_cell,
                                        "Target gene": paired_target, "ASAP hit": both_hit,
                                        "Direction": np.select([~signed, same], ["Zero effect", "Same"],
                                                               default="Opposite")}))
    summary = pd.DataFrame(rows)
    add_fdr(summary, "Study overlap p", "Study overlap FDR")
    add_fdr(summary, "Target overlap p (proxy)", "Target overlap FDR (proxy)")
    return summary, pd.concat(details, ignore_index=True)
