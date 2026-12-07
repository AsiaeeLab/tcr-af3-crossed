# Resolve caller-relative paths before knitr switches into notebooks/.
for (key in c("DATA_DIR", "PROCESSED_DIR", "RESULTS_DIR", "FIGURES_DIR")) {
  path <- Sys.getenv(key)
  if (nzchar(path)) {
    relative <- xfun::relative_path(normalizePath(path, mustWork = TRUE), dir = normalizePath("notebooks"))
    do.call(Sys.setenv, setNames(list(relative), key))
  }
}
Sys.setenv(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
reports <- c("01_data_loading_and_bipartite_graph_qc",
             "02_bipartite_identifiability_and_repertoire_projection",
             "03_interface_geometry_on_crossed_loop_swaps",
             "04_thermodynamic_cycles_and_template_memorization",
             "00_index", "eda_walkthrough")
for (report in reports) {
  rmarkdown::render(file.path("notebooks", paste0(report, ".Rmd")), envir = new.env())
}
