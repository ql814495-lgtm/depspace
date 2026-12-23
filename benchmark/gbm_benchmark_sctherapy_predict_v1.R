# Benchmark, scTherapy: drug predictions from the malignant-versus-normal differential expression of each tumour and of all tumours pooled.
# predict_drugs() is the repository's function; it posts the gene-level fold changes to the authors' prediction service (sctype.app).
suppressMessages({library(dplyr); library(logger); library(httr); library(jsonlite); library(readr)})
root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; out <- file.path(root, "sctherapy"); source(file.path(root, "tools/sctherapy_src/scTherapy/R/predict_compounds.R"))
gi <- read.delim(file.path(root, "tools/sctherapy_src/scTherapy/geneinfo_beta_input.txt"))
for (f in list.files(out, pattern = "^deg_.*csv$")) {
  o <- file.path(out, sub("^deg_", "pred_", f)); if (file.exists(o)) next
  d <- read.csv(file.path(out, f), row.names = 1)
  dd <- d %>% mutate(gene_symbol = rownames(.)) %>% inner_join(gi, by = "gene_symbol") %>% filter((p_val_adj <= 0.05 & (avg_log2FC > 1 | avg_log2FC < -1)) | (avg_log2FC > -0.1 & avg_log2FC < 0.1))
  dd <- dd[!duplicated(dd$gene_symbol), ]; L <- setNames(as.list(dd$avg_log2FC), dd$gene_symbol)
  r <- tryCatch(predict_drugs(L, exclude_low_confidence = FALSE), error = function(e) { cat(f, "failed:", conditionMessage(e), "\n"); NULL })
  if (!is.null(r)) { write.csv(r, o, row.names = FALSE); cat(f, "genes sent", length(L), "| rows returned", nrow(r), "\n") }
  Sys.sleep(5)
}
