# Parkinson’s disease DE Explorer

The app reads the two differential expression Parquet files included under `data/`.

- `Clarence_et_al_SupplData.parquet` is the Parquet conversion of `SupplData.csv`. The paper identifies the work as a U.S. Government work and notes that foreign copyright protection may apply. [Clarence Supplementary Data 1](https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-026-02834-1/MediaObjects/41588_2026_2834_MOESM3_ESM.zip)
- `Catching_et_al_Table_S2.parquet` contains the DE hits from the first worksheet in Catching's Table S2. `Catching_et_al_Table_S2_gene_list.parquet` preserves its second worksheet. The bioRxiv preprint carries a CC0 dedication. [Catching Table S2](https://www.biorxiv.org/content/10.64898/2026.12.08.772279v1.supplementary-material#DC5)

Launch from this directory with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8504
```

Paste a case-sensitive list of human gene symbols. Results update together across both source tables. The optional background is the full eligible universe, including the target genes. The app provides a downloadable heatmap and CSVs with test results, gene membership, paired effects and published gene-level statistics.

## Regional AUROC

[Clarence et al., Nature Genetics](https://www.nature.com/articles/s41588-026-02834-1), Supplementary Data 1, supplies genome-wide, donor-level pseudobulk PD-versus-control DE results in `data/Clarence_et_al_SupplData.parquet`. The app displays the five AMP-PD regions and the three ASAP regions as cohort-labeled columns. Both PFC models retain their cohort labels. The three pooled and covariate models are optional. The source supplies 74 regional cell-class models and another 38 pooled or covariate models.

The default score is signed t. Absolute t and signed log fold change are also available. AUROC is the Mann–Whitney U statistic divided by the number of target–comparison pairs. The test uses finite scores, excludes targets from the comparison group, and includes tie and continuity corrections. Benjamini–Hochberg correction covers every valid model in the run. Gene correlation is unmodeled, so the p-values are exploratory.

Heatmap tiles show `n=target/total`. The denominator is the full eligible universe for that model, including target genes, after applying any custom background and excluding nonfinite ranking scores.

## Substantia nigra

[Catching et al., bioRxiv](https://doi.org/10.64898/2026.12.08.772279), Table S2, supplies reported hits in `data/Catching_et_al_Table_S2.parquet`. The Parquet file preserves Sheet1’s 3,027 gene–cell–contrast rows, including 1,935 PD-versus-control rows. The gene cell stored as a date in Excel is represented as the string `2026-03-03 00:00:00`. The original 2,146 Sheet2 entries are in `data/Catching_et_al_Table_S2_gene_list.parquet`. The tested-gene universe is unavailable. The app uses the workbook’s signed `logfc` and source gene-level p-values and FDR. Positive PD-versus-control `logfc` agrees with the directions reported for SNCA in the preprint. The workbook’s `z_std` has the opposite sign from `logfc` across its reported rows and is excluded. Within-hit AUROC describes target rank among the reported hits only. Per-gene effects are available for all three contrasts in the workbook.

Nigra agreement joins exact symbols between Catching PD and Clarence ASAP substantia nigra in six broad cell classes. The mapping pairs inhibitory neurons, astrocytes, oligodendrocytes, oligodendrocyte precursors and endothelial cells by class. Catching microglia are paired with the broader ASAP myeloid class. Catching pericytes, fibroblasts and dopaminergic neurons appear in the hit view without a paired agreement estimate. The source table does not provide a dopaminergic SN-specific ASAP model. Mural cells are a broader annotation than pericytes.

- **Effect agreement** reports the fraction of nonzero paired log fold changes with the same sign and Spearman ρ across paired effects. All paired genes are ascertainment-selected by the Catching hit list. Donor independence across studies is unverified.
- **Study hit overlap** asks whether reobserved Catching hits are enriched among ASAP hits. The default ASAP cutoff is gene FDR < 0.05. The ASAP universe contains the eligible genes with finite log fold change and FDR for that assay.
- **Target hit overlap** tests the submitted genes against the Catching list using that same ASAP universe as a proxy for Catching’s unreported universe. It also reports target counts in each study and their intersection. Broader hit counts, including genes absent from the ASAP universe, are in the Catching hit view.

Both overlap tests use one-sided hypergeometric p-values with a separate BH correction for each test family over valid cell pairs. Blank test results indicate degenerate margins, such as an ASAP class with zero DEGs at the selected cutoff. Custom backgrounds restrict these tests by intersection with the source genes.
