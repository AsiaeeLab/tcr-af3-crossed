## Manuscript crosswalk {#crosswalk}

The links cover Figures 1–5, Tables 1–2 and Tables S1–S13.

| Manuscript item | What to look for | Walkthrough |
|---|---|---|
| Figure 1 | Identifiable contrasts on a bipartite graph | [Figure](eda_walkthrough.html#figure-1) · [Cancellation on one square](02_bipartite_identifiability_and_repertoire_projection.html#projection) |
| Figure 2 | Repertoire discrimination and shared-corner uncertainty | [Figure](eda_walkthrough.html#figure-2) · [Allele intervals and null](02_bipartite_identifiability_and_repertoire_projection.html#immrep) |
| Figure 3 | Zero-parameter geometry, supervised comparisons and sample pooling | [Figure](eda_walkthrough.html#figure-3) · [Three assays](03_interface_geometry_on_crossed_loop_swaps.html#table-s5) |
| Figure 4 | Measured coupling energies, burial and MD occupancy | [Figure](eda_walkthrough.html#figure-4) · [Exact assignments](04_thermodynamic_cycles_and_template_memorization.html#table-s8) |
| Figure 5 | Paired crystal shams and post-cutoff generalization | [Figure](eda_walkthrough.html#figure-5) · [Paired shifts](04_thermodynamic_cycles_and_template_memorization.html#table-s10) |
| Table 1 | Cohort inventory and assay graph architecture | [Stage 01 coverage](01_data_loading_and_bipartite_graph_qc.html#cohort-coverage) |
| Table 2 | Cross-tier quantitative synthesis | [Verified headlines](#headlines) |
| Table S1 | Score scales, graph rank and experimental units | [Biological and mathematical framing](00_index.html#framing) |
| Table S2 | All 17 repertoire decompositions and residual discrimination | [Stage 02 decomposition](02_bipartite_identifiability_and_repertoire_projection.html#table-s2) |
| Table S3 | CRESTA features, score transforms and Woods controls | [Stage 02 feature and scale checks](02_bipartite_identifiability_and_repertoire_projection.html#table-s3) |
| Table S4 | Class-stratified discordant tetrads and cognate four-cycles | [Stage 02 cycle counts](02_bipartite_identifiability_and_repertoire_projection.html#table-s4) |
| Table S5 | Fixed-direction structural scores | [Stage 03 raw scores](03_interface_geometry_on_crossed_loop_swaps.html#table-s5) |
| Table S6 | Paired held-out gains over sequence | [Stage 03 model comparisons](03_interface_geometry_on_crossed_loop_swaps.html#table-s6) |
| Table S7 | Historical 48-tetrad sample pooling and 364 feature triples | [Stage 03 pooling](03_interface_geometry_on_crossed_loop_swaps.html#table-s7) |
| Table S8 | ATLAS and SKEMPI shared-WT nulls and out-of-system errors | [Stage 04 soluble cycles](04_thermodynamic_cycles_and_template_memorization.html#table-s8) |
| Table S9 | SKEMPI burial, DynaTPH occupancy and Woods affinities | [Stage 04 physical controls](04_thermodynamic_cycles_and_template_memorization.html#table-s9) |
| Table S10 | One-to-one three-seed sham calibration | [Stage 04 matched shams](04_thermodynamic_cycles_and_template_memorization.html#table-s10) |
| Table S11 | IMGT regions in receptor and groove alignment frames | [Stage 04 regional RMSD](04_thermodynamic_cycles_and_template_memorization.html#table-s11) |
| Table S12 | Common six-predictor comparison and Woods dihedrals | [Stage 04 cutoff and angles](04_thermodynamic_cycles_and_template_memorization.html#table-s12) |
| Table S13 | Continuous Yang CD69 prediction error by holdout and model | [Stage 03 quantitative activation](03_interface_geometry_on_crossed_loop_swaps.html#table-s13) |

## Verified headlines {#headlines}

**Rationale / Thought.** I read the four saved stages together and check that they used the same cohort denominators. The figure inventory requires all three formats for every figure, including the graphical abstract. When the manuscript accompanies the deposit, its passage-level verifier also checks the rounded estimates against the numerical sources.

```{r head-check}
cohorts <- step_read(1)
repertoire <- step_read(2)
swaps <- step_read(3)
physics <- step_read(4)
stopifnot(identical(cohorts$counts, repertoire$counts), identical(cohorts$counts, swaps$counts),
          identical(cohorts$counts, physics$counts), repertoire$s2_rows == 17,
          repertoire$discordant == 153711, repertoire$rank == 430, repertoire$refit_p == .0625,
          all(unlist(swaps$trap[c("n_corners", "n_paired", "n_tetrads")]) == cohorts$trap_counts))
check_at(swaps$models$bits[1:2], c(1.293,.344))
check_at(physics$rmse$rmse, c(1.192,1.058,1.058,0.997))
check_at(physics$off$median_difference, c(-.761,.116))
assets <- outer(fig_names, c("pdf","svg","png"), paste, sep = ".")
stopifnot(all(file.info(file.path(figures_dir, assets))$size > 0))
if (file.exists("../../paper/main.tex")) {
  verification <- system2(Sys.getenv("RETICULATE_PYTHON"),
    c("../src/verify_v2_manuscript.py", "--results-dir", shQuote(v2_dir),
      "--paper-dir", "../../paper"), stdout = TRUE)
  stopifnot(is.null(attr(verification, "status")))
} else {
  verification <- "Verified four stage summaries and 18 figure files against the deposited results."
}
headline <- data.frame(
  comparison = c("Same-HLA repertoire", "Wang and Yang CD69", "All yeast, motif holdout",
                 "System-holdout coupling", "Templates-OFF CDR3 shift", "HLA-A*02:01 T-RAP"),
  result = c(sprintf("%s tetrads, refit P = %.4f", format(repertoire$discordant, big.mark=","),
                     repertoire$refit_p),
             sprintf("%+.3f and %+.3f bits over seq3", swaps$models$bits[1], swaps$models$bits[2]),
             sprintf("%.3f to %.3f AUROC with local contacts", swaps$models$seq_AUC[3],
                     swaps$models$model_AUC[3]),
             sprintf("%.3f vs %.3f kcal/mol RMSE, mean vs sequence + local",
                     physics$rmse$rmse[2], physics$rmse$rmse[4]),
             sprintf("%+.3f and %+.3f Å, crystal and AF3 minus WT sham",
                     physics$off$median_difference[1], physics$off$median_difference[2]),
             sprintf("%d template-cleared corners, %d paired receptors and %d four-corner tetrads. Top-ranked −PAE AUROC %.3f",
                     swaps$trap$n_corners, swaps$trap$n_paired, swaps$trap$n_tetrads,
                     swaps$trap$tetrad_sym_auroc)))
tbl(headline, "Results carried through the four-stage analysis")
```

**What do we see?** `r paste(verification, collapse = " ")` A score can rank the preferred diagonal while providing little information about the magnitude of an energetic or coordinate perturbation. Each row retains the outcome, unit and reference needed to interpret it.
