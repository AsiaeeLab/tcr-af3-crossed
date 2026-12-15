knitr::opts_chunk$set(error = FALSE, message = FALSE, echo = TRUE, fig.align = "center",
                      fig.width = 8, fig.height = 4, dpi = 120, out.width = "100%")
library(dplyr)
library(ggplot2)
theme_set(theme_minimal(base_size = 12) + theme(panel.grid.minor = element_blank()))
data_dir <- Sys.getenv("DATA_DIR", "../data")
processed_dir <- Sys.getenv("PROCESSED_DIR")
if (!nzchar(processed_dir)) {
  processed_dir <- file.path(data_dir, "processed")
  if (!file.exists(file.path(processed_dir, "curated", "wang2026_yeast_v2_tetrads.csv"))) {
    processed_dir <- "../data/processed"
  }
}
results_dir <- Sys.getenv("RESULTS_DIR", "../results")
figures_dir <- Sys.getenv("FIGURES_DIR", "../figures")
v2_dir <- file.path(results_dir, "v2")
derived_dir <- file.path(results_dir, "derived")

read_table <- function(path) {
  read.csv(path, na.strings = c("", "NA", "NaN"), check.names = FALSE,
           stringsAsFactors = FALSE, comment.char = "")
}
v2 <- function(name) read_table(file.path(v2_dir, paste0(name, ".csv")))
v2_json <- function(name) jsonlite::fromJSON(file.path(v2_dir, paste0(name, ".json")))
curated <- function(name) read_table(file.path(processed_dir, "curated", paste0(name, ".csv")))
tbl <- function(x, caption, digits = 3) {
  html <- knitr::kable(x, format = "html", digits = digits, caption = caption, row.names = FALSE,
                      table.attr = 'class="table table-striped table-hover"')
  knitr::asis_output(paste0('<div class="table-responsive">', html, '</div>'))
}
# Test the value at the precision displayed in the manuscript. Check lengths as
# well, so a missing stratum cannot pass through an empty comparison.
check_at <- function(actual, expected, digits = 3) {
  stopifnot(length(actual) == length(expected), all(is.finite(actual)),
            all(round(actual, digits) == expected))
}
step_files <- c("step01_cohorts.rds", "step02_repertoire.rds",
                "step03_swaps.rds", "step04_biophysics.rds")
step_read <- function(i) {
  path <- file.path(derived_dir, step_files[i])
  if (!file.exists(path)) stop("Render stage ", i, " first (missing ", step_files[i], ").")
  stopifnot(file.size(path) < 5e6)
  readRDS(path)
}
step_write <- function(i, value) {
  if (!dir.exists(derived_dir)) dir.create(derived_dir, recursive = TRUE)
  tmp <- tempfile(tmpdir = derived_dir)
  on.exit(unlink(tmp))
  saveRDS(value, tmp)
  stopifnot(file.size(tmp) < 5e6, file.rename(tmp, file.path(derived_dir, step_files[i])))
}
fig_names <- c("fig1_identifiability_concept", "fig2_repertoire_cycles",
               "fig3_wang_b27_gain", "fig4_biophysical_cycles",
               "fig5_template_ablation", "graphical_abstract", "fig_crossed_workflow")
publication_figure <- function(i) {
  knitr::include_graphics(file.path(figures_dir, paste0(fig_names[i], ".png")), rel_path = FALSE)
}
trap_status <- function() {
  rows <- v2("tier2_trap_a0201_raw_summary")
  stopifnot(nrow(rows) > 0, !anyNA(rows$status))
  paste(unique(rows$status), collapse = ", ")
}
