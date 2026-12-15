"""Streamlit interface for the Parkinson's disease differential-expression explorer."""

import os
import tempfile
from io import BytesIO
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pd_de_matplotlib"))

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis import (
    ATLAS_CELLS, ATLAS_PATH, JOINT_MODELS, NIGRA_CELLS, NIGRA_PATH, RANKINGS, REGIONS,
    eligible_rows, load_atlas, load_nigra, nigra_agreement, parse_genes, reported_hits, run_atlas,
)

APP_TITLE = "Parkinson’s disease DE Explorer"
CLARENCE_URL = "https://doi.org/10.1038/s41588-026-02834-1"
CATCHING_URL = "https://doi.org/10.64898/2026.12.08.772279"
SOURCE_CITATIONS = f"""
<div style="color: #000; font-size: 1rem; line-height: 1.5;">
    Regional DE from
    <a href="{CLARENCE_URL}" target="_blank" rel="noopener noreferrer">Clarence et al., <i>Nature Genetics</i> (2026, Supplementary Data 1)</a><br>
    Nigra hits from
    <a href="{CATCHING_URL}" target="_blank" rel="noopener noreferrer">Catching et al., <i>bioRxiv</i> preprint (2026, Table S2)</a>
</div>
"""
EXAMPLE_GENES = "SNCA\nLRRK2\nATP13A2\nPRKN\nPINK1\nPARK7\nVPS35"
CONTRASTS = {"PD": "PD vs control", "LBD": "LBD vs control", "PD vs. LBD": "PD vs LBD"}


@st.cache_resource(show_spinner="Reading the two differential-expression tables…")
def source_tables(atlas_path, atlas_mtime, nigra_path, nigra_mtime):
    return load_atlas(atlas_path), load_nigra(nigra_path)


def model_name(code):
    if code in REGIONS:
        cohort, short_name, _ = REGIONS[code]
        return f"{cohort} · {short_name}"
    return JOINT_MODELS.get(code, code)


def export(label, frame, filename):
    st.download_button(label, frame.to_csv(index=False), filename, "text/csv", on_click="ignore")


def show_table(frame, columns, height=350):
    number_formats = {column: st.column_config.NumberColumn(format="%.3f") for column in frame
                      if "AUROC" in column or column in {"Same sign (%)", "Spearman ρ", "logFC", "t",
                                                        "Catching logFC", "ASAP logFC"}}
    number_formats.update({column: st.column_config.NumberColumn(format="%.3g") for column in frame
                           if "FDR" in column or column.endswith(" p") or column in {"p", "p-value",
                                                                                      "Target overlap p (proxy)"}})
    st.dataframe(frame[columns], hide_index=True, width="stretch", height=height,
                 column_config=number_formats)


def heatmap(results, regional=True):
    regions = list(REGIONS) if regional else list(JOINT_MODELS)
    observed_regions = set(results["Region"])
    regions = [region for region in regions if region in observed_regions]
    observed = set(results.loc[results["Region"].isin(regions), "Cell"])
    cells = [cell for cell in ATLAS_CELLS if cell in observed] + sorted(observed - set(ATLAS_CELLS))
    index = pd.MultiIndex.from_product([cells, regions], names=["Cell", "Region"])
    laid_out = results.set_index(["Cell", "Region"]).reindex(index)
    shape = len(cells), len(regions)
    auc, fdr, targets, totals = (laid_out[col].to_numpy().reshape(shape)
                                 for col in ("AUROC", "Gene-set FDR", "Target n", "Eligible n"))
    fig = Figure(figsize=(10 if regional else 8.5, 1.6 + 0.36 * len(cells)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.imshow(auc, cmap="RdBu_r", vmin=0, vmax=1, aspect="auto")
    image.cmap.set_bad("#f0f2f5")
    labels = [f"{REGIONS[r][0]}\n{REGIONS[r][1]}" if regional else JOINT_MODELS[r] for r in regions]
    ax.set_xticks(range(len(regions)), labels, fontsize=10)
    ax.set_yticks(range(len(cells)), [ATLAS_CELLS.get(c, c) for c in cells], fontsize=12)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7)
    ax.set_xticks(np.arange(-0.5, len(regions), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cells), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.25)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.ndindex(shape):
        if pd.isna(totals[i, j]):
            continue
        value, q = auc[i, j], fdr[i, j]
        stars = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
        score_label = f"{value:.2f}{stars}" if np.isfinite(value) else "—"
        count_label = f"n={targets[i, j]:,.0f}/{totals[i, j]:,.0f}"
        color = "white" if abs(value - 0.5) > 0.31 else "#182538"
        ax.text(j, i, score_label, ha="center", va="bottom", fontsize=9, color=color)
        ax.text(j, i, count_label, ha="center", va="top", fontsize=7, color=color)
    if regional and "SN_ASAP" in regions:
        ax.axvline(regions.index("SN_ASAP") - 0.5, color="#8795a5", linewidth=1.3)
    fig.colorbar(image, ax=ax, fraction=0.026, pad=0.025, label="AUROC", ticks=[0, 0.25, 0.5, 0.75, 1])
    return fig


def atlas_view(results, ranking, include_joint):
    with st.container(key="pd_heatmap"):
        st.subheader("Regional gene-set AUROC")
        fig = heatmap(results)
        st.pyplot(fig, width="stretch")

    region_names = {abbreviation: name for _, abbreviation, name in REGIONS.values()}
    st.caption("**Brain regions**  \n" + " · ".join(
        f"**{abbreviation}** ({name.lower()})" for abbreviation, name in region_names.items()
    ))
    direction = ("Higher values indicate stronger DE associations in either direction."
                 if ranking == "Absolute t-statistic" else
                 "Red indicates more positive PD-versus-control scores among targets. "
                 "Blue indicates more negative scores.")
    st.caption(f"{direction} The midpoint is 0.5. Each tile shows target genes / total eligible genes. "
               "The total includes targets and follows the custom background if one is supplied.")
    st.caption("A dash marks a comparison with an empty target or comparison group. Blank cells have no "
               "source model. Stars indicate gene-set FDR < 0.05 `*`, < 0.01 `**`, or < 0.001 `***`.")
    image = BytesIO()
    fig.savefig(image, format="png", dpi=180)
    st.download_button("Download regional heatmap PNG", image.getvalue(), "pd_regional_auroc.png", "image/png",
                       on_click="ignore")
    if include_joint:
        with st.expander("Joint and covariate models", expanded=True):
            st.pyplot(heatmap(results, regional=False), width="stretch")

    view = results.assign(**{"Cell type": results["Cell"].map(ATLAS_CELLS).fillna(results["Cell"]),
                             "Model": results["Region"].map(model_name)})
    view = view.sort_values(["Gene-set FDR", "p-value"], kind="stable")
    st.subheader("Gene-set test results")
    show_table(view, ["Model", "Cell type", "AUROC", "Target n", "Eligible n", "Comparison n", "p-value",
                      "Gene-set FDR", "Status", "Targets used", "Targets missing or excluded"])
    export("Download AUROC results CSV", view, "pd_gene_set_auroc.csv")


def nigra_view(nigra, atlas, targets, background, atlas_fdr):
    st.subheader("Substantia nigra · PD vs control")
    st.caption("Catching’s reported PD hits are compared with Clarence’s ASAP substantia nigra model. "
               "The six broad cell matches include microglia ↔ myeloid cells. Catching’s dopaminergic "
               "neurons, pericytes and fibroblasts are shown in the Nigra PD & LBD tab.")
    summary, details = nigra_agreement(atlas, nigra, targets, background, atlas_fdr)
    summary.insert(0, "Catching cell type", summary["Catching cell"].map(NIGRA_CELLS))
    summary.insert(1, "ASAP cell type", summary["ASAP cell"].map(ATLAS_CELLS))

    if targets:
        st.markdown("**Overlap for your gene set**")
        show_table(summary, ["Catching cell type", "ASAP cell type", "Targets in ASAP universe",
                             "Target hits in Catching", "Target hits in ASAP", "Target hits in both",
                             "Paired targets with same sign", "Paired targets with nonzero effects",
                             "Target overlap p (proxy)", "Target overlap FDR (proxy)"], height=250)
        st.caption("These counts use genes eligible in ASAP. The exploratory target overlap test uses "
                   "ASAP-tested genes as a proxy for the unpublished Catching tested universe. "
                   "The Nigra PD & LBD tab shows counts across all reported Catching hits.")

    st.markdown("**Study agreement**")
    show_table(summary, ["Catching cell type", "ASAP cell type", "Catching hits in background",
                         "Catching hits in ASAP universe", "ASAP universe n", "ASAP hits", "Shared hits",
                         "Shared hits with same sign", "Paired nonzero effects", "Same sign (%)", "Spearman ρ",
                         "Study overlap p", "Study overlap FDR"], height=250)
    st.caption(f"ASAP hits use gene-level FDR < {atlas_fdr:g}. Sign agreement and Spearman ρ use paired "
               "effects for every Catching hit with eligible ASAP results, regardless of ASAP FDR. "
               "The overlap test asks whether Catching’s hit list is enriched among ASAP hits.")
    export("Download nigra agreement CSV", summary, "pd_nigra_agreement.csv")

    with st.expander("Paired gene-level evidence"):
        only_targets = st.checkbox("Show submitted genes only", value=bool(targets))
        paired = details.loc[details["Target gene"]] if only_targets else details
        if paired.empty:
            st.info("No submitted genes have paired effects in the matched cell types.")
        else:
            paired = paired.assign(**{"Catching cell type": paired["Catching cell"].map(NIGRA_CELLS),
                                      "ASAP cell type": paired["ASAP cell"].map(ATLAS_CELLS)})
            show_table(paired, ["Gene", "Catching cell type", "ASAP cell type", "Catching logFC",
                                "Catching gene FDR", "ASAP logFC", "ASAP gene FDR", "Direction", "ASAP hit"])
            export("Download displayed paired effects CSV", paired, "pd_nigra_paired_effects.csv")


def catching_view(nigra, targets, background):
    st.subheader("Catching · Substantia nigra reported hits")
    st.caption("LBD is Lewy body dementia. Each cell shows submitted genes among the reported hits "
               "out of all reported hits eligible under the current background. A dash means the "
               "workbook supplies no hits for that cell type and contrast.")
    within = pd.concat([
        reported_hits(nigra, targets, background, contrast).assign(Contrast=label)
        for contrast, label in CONTRASTS.items()
    ], ignore_index=True)
    within.insert(0, "Cell type", within["Catching cell"].map(NIGRA_CELLS))
    counts = within.assign(Count=within["Target hits"].map("{:,}".format) + " / "
                           + within["Reported hits in background"].map("{:,}".format))
    comparison = counts.pivot(index="Cell type", columns="Contrast", values="Count")
    comparison = comparison.reindex(columns=list(CONTRASTS.values())).fillna("—").reset_index()
    show_table(comparison, list(comparison), height=355)

    st.subheader("Target hits and within-hit AUROC")
    st.caption("Within-hit AUROC ranks log fold changes among reported hits in each cell type and "
               "contrast. The AUROC is descriptive because Catching released only the hits. "
               "Up and down follow the sign of the published log fold change.")
    show_table(within, ["Contrast", "Cell type", "Reported hits in background", "Target hits", "Target up",
                        "Target down", "Within-hit AUROC", "Targets reported"])
    export("Download Catching hit summary CSV", within, "pd_catching_hit_summary.csv")


def target_view(atlas, nigra, targets, background, include_joint):
    st.subheader("Published effects for submitted genes")
    if not targets:
        st.info("Enter genes in the sidebar to view their published effects.")
        return
    genes = st.multiselect("Filter submitted genes", targets, placeholder="All submitted genes") or targets
    atlas_models = list(REGIONS) + (list(JOINT_MODELS) if include_joint else [])
    selected = st.multiselect("Filter Clarence models", atlas_models, format_func=model_name,
                              placeholder="All displayed models") or atlas_models
    reference = eligible_rows(atlas, background)
    reference = reference.loc[reference["Gene"].isin(genes) & reference["Region"].isin(selected)].copy()
    reference["Model"] = reference["Region"].map(model_name)
    reference["Cell type"] = reference["Cell"].map(ATLAS_CELLS).fillna(reference["Cell"])
    reference = reference.rename(columns={"p": "Gene p", "q": "Gene FDR"}).sort_values(["Gene", "Gene FDR"])
    st.markdown("**Clarence · atlas and ASAP**")
    show_table(reference, ["Gene", "Model", "Cell type", "logFC", "t", "Gene p", "Gene FDR"])
    export("Download Clarence target effects CSV", reference, "pd_clarence_target_effects.csv")

    reported = eligible_rows(nigra, background)
    reported = reported.loc[reported["Gene"].isin(genes)].copy()
    reported["Cell type"] = reported["Cell"].map(NIGRA_CELLS).fillna(reported["Cell"])
    reported["Contrast"] = reported["Contrast"].map(CONTRASTS).fillna(reported["Contrast"])
    reported = reported.rename(columns={"p": "Gene p", "q": "Gene FDR"}).sort_values(["Gene", "Gene FDR"])
    st.markdown("**Catching · substantia nigra reported hits**")
    show_table(reported, ["Gene", "Contrast", "Cell type", "logFC", "Gene p", "Gene FDR"])
    export("Download Catching target effects CSV", reported, "pd_catching_target_effects.csv")


def main():
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.html(f"""
        <style>
            [data-testid="stMainBlockContainer"] {{ padding-top: 4rem; }}
            [data-testid="stMainBlockContainer"] .st-key-pd_header {{ row-gap: 0.5rem; }}
            .st-key-pd_header h1, .st-key-pd_heatmap h3 {{ padding: 0 0 0.35rem; }}
            .st-key-pd_header p {{ margin-bottom: 0.35rem; }}
            a[href="{CLARENCE_URL}"]:any-link,
            a[href="{CATCHING_URL}"]:any-link {{ color: #000; text-decoration: underline; }}
        </style>
    """)
    with st.container(key="pd_header", gap=None):
        st.title(APP_TITLE)
        st.write("Test one gene set across brain regions and compare published differential expression results.")
        st.html(SOURCE_CITATIONS)
    with st.sidebar:
        target_text = st.text_area("Target gene symbols", value=EXAMPLE_GENES, height=175,
                                   help="Separate exact, case-sensitive symbols with spaces, commas or newlines.")
        st.caption("The prefilled symbols are an illustrative example. Paste your own set to replace them.")
        background_text = st.text_area("Custom background (optional)", height=100,
                                       help="Supply the full eligible universe, including your target genes.")
        ranking = st.selectbox("Clarence ranking", list(RANKINGS))
        include_joint = st.checkbox("Include joint and covariate models")
        atlas_fdr = st.selectbox("ASAP gene FDR cutoff for overlap", [0.01, 0.05, 0.10], index=1,
                                 format_func=lambda value: f"{value:.2f}")
        st.divider()
        st.html(SOURCE_CITATIONS)
    try:
        atlas, nigra = source_tables(str(ATLAS_PATH), ATLAS_PATH.stat().st_mtime_ns,
                                    str(NIGRA_PATH), NIGRA_PATH.stat().st_mtime_ns)
    except (OSError, ValueError, ImportError) as exc:
        st.error(f"Could not load the source tables. {exc}")
        st.stop()
    targets = parse_genes(target_text)
    background = set(parse_genes(background_text)) or None
    if background is not None:
        outside = set(targets) - background
        if outside:
            st.warning("Outside the custom background: " + ", ".join(sorted(outside)))
    if targets:
        missing = set(targets) - set(atlas["Gene"]) - set(nigra["Gene"])
        if missing:
            st.caption("No matching source symbol: " + ", ".join(sorted(missing)))
        universe = "all eligible source genes" if background is None else f"{len(background):,} background symbols"
        st.caption(f"{len(targets):,} unique target symbols · {ranking} · {universe}")

    regional, agreement, catching, genes = st.tabs([
        "Regional AUROC", "Nigra agreement & overlap", "Nigra PD & LBD", "Target gene effects",
    ])
    with regional:
        if targets:
            results = run_atlas(atlas, targets, background, ranking, include_joint)
            atlas_view(results, ranking, include_joint)
        else:
            st.info("Enter genes in the sidebar to calculate regional AUROCs.")
    with agreement:
        nigra_view(nigra, atlas, targets, background, atlas_fdr)
    with catching:
        catching_view(nigra, targets, background)
    with genes:
        target_view(atlas, nigra, targets, background, include_joint)

    with st.expander("Sources and statistical methods"):
        st.markdown(f"""
**Clarence et al. · Supplementary Data 1.** Donor-level pseudobulk Dreamlet PD-versus-control estimates.
AMP-PD contributes five regions. ASAP contributes its own PFC, middle frontal gyrus and substantia nigra.
The joint models pool regions within a cohort.
[A multi-regional single-cell transcriptomic atlas of Parkinson’s disease]({CLARENCE_URL})

**Catching et al. · Table S2.** Substantia nigra pseudobulk Dreampy results for PD, LBD and PD vs LBD.
Sheet1 supplies the reported hits (gene FDR < 0.05 and |logFC| ≥ 0.5 in the supplied rows). Sheet2 is
a list of reported genes and provides no tested-gene denominator.
[Paired single nucleus multiome analysis identifies disrupted cis-regulatory networks in the substantia nigra of donors with Parkinson’s Disease and Lewy Body Dementia]({CATCHING_URL})

**Regional AUROC.** Mann–Whitney U divided by the product of target and comparison sizes. Each model
uses eligible genes with finite ranking scores. Comparison genes exclude targets. Benjamini–Hochberg
adjustment spans all valid regional tests and any joint model tests included in the run. The gene-set
p-values are exploratory and do not model correlated expression across genes.

**Nigra overlap.** Both one-sided hypergeometric analyses use the eligible ASAP genes with finite logFC
and FDR in the matched cell class. Study overlap treats the reobserved Catching hits as a query against
ASAP DEGs. Target overlap treats the submitted genes as a query against Catching’s hit list, using the ASAP
universe as a proxy. Each overlap family has its own Benjamini–Hochberg adjustment across the matched pairs
with valid tests. A blank p-value indicates an empty or fixed-size margin. Cross-study agreement is
conditional on a hit having been reported by Catching. Donor independence across studies is unverified.
        """)


if __name__ == "__main__":
    main()
