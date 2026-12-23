# Benchmark, C-SIDE step 2: per-section estimates, the package's population inference, and the tumour-swap null.
# Swapping the malignant and normal labels of a tumour negates the log fold change of its sections and leaves the standard errors.
suppressMessages(library(spacexr))
args <- commandArgs(trailingOnly = TRUE); f <- if (length(args)) args[1] else "RCTD_replicates.rds"; NSWAP <- if (length(args) > 1) as.integer(args[2]) else 100
root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; out <- file.path(root, "cside"); tag <- sub("RCTD_replicates", "", sub(".rds", "", f))
R <- readRDS(file.path(out, f)); secs <- names(R@RCTD.reps); if (is.null(secs)) secs <- sapply(R@RCTD.reps, function(x) sub("_s[0-9]+$", "", colnames(x@spatialRNA@counts)[1]))
sec <- read.csv(file.path(root, "sections.csv")); tum <- sec$tumour[match(secs, sec$section)]; stopifnot(!any(is.na(tum)))
# the population step indexes a matrix by the cell types present and fails with one; both reference types are named and the
# expression-share filter is switched off (CT.PROP = 0), so no gene is dropped by it
for (i in seq_along(R@RCTD.reps)) R@RCTD.reps[[i]]@internal_vars_de$cell_types_present <- colnames(R@RCTD.reps[[i]]@cell_type_info$info[[1]])
genes <- unique(unlist(lapply(R@RCTD.reps, function(x) rownames(x@de_results$gene_fits$mean_val))))
M <- S <- matrix(NA, length(genes), length(secs), dimnames = list(genes, secs))
for (i in seq_along(secs)) { gf <- R@RCTD.reps[[i]]@de_results$gene_fits; g <- rownames(gf$con_mat)[gf$con_mat[, "tissue"]]; M[g, i] <- gf$mean_val[g, "tissue"]; S[g, i] <- gf$s_mat[g, 2] }
write.csv(M, file.path(out, paste0("cside_section_logfc", tag, ".csv"))); write.csv(S, file.path(out, paste0("cside_section_se", tag, ".csv")))
cat("sections", length(secs), "tumours", length(unique(tum)), "genes fitted per section:", range(colSums(!is.na(M))), "\n")
pop <- function(RR, ug) { P <- suppressMessages(CSIDE.population.inference(RR, use.groups = ug, fdr = 0.05, log_fc_thresh = 0, CT.PROP = 0)); P@population_de_results[["tissue"]] }
flip <- function(RR, sgn) { for (i in seq_along(secs)) if (sgn[tum[i]] < 0) RR@RCTD.reps[[i]]@de_results$gene_fits$mean_val <- -RR@RCTD.reps[[i]]@de_results$gene_fits$mean_val; RR }
set.seed(0); ut <- unique(tum); res <- list()
for (ug in c(FALSE, TRUE)) {
  nm <- ifelse(ug, "tumour_groups", "sections"); t0 <- Sys.time()
  d <- tryCatch(pop(R, ug), error = function(e) { cat(nm, "failed:", conditionMessage(e), "\n"); NULL }); if (is.null(d)) next
  write.csv(d, file.path(out, paste0("cside_population_", nm, tag, ".csv")))
  cat(nm, "one inference, seconds:", round(as.numeric(difftime(Sys.time(), t0, units = "secs")), 1), " tested:", sum(d$tau >= 0), " q<0.05:", sum(d$q_val < 0.05 & d$tau >= 0, na.rm = TRUE), "\n")
  nul <- c()
  for (k in seq_len(NSWAP)) { repeat { sgn <- setNames(sample(c(1, -1), length(ut), TRUE), ut); if (abs(sum(sgn)) < length(ut)) break }
    dd <- pop(flip(R, sgn), ug); nul <- c(nul, sum(dd$q_val < 0.05 & dd$tau >= 0, na.rm = TRUE)) }
  write.csv(data.frame(swap = seq_len(NSWAP), calls = nul), file.path(out, paste0("cside_null_", nm, tag, ".csv")), row.names = FALSE)
  cat(nm, "null calls: median", median(nul), "mean", round(mean(nul), 1), "share of swaps with any call", mean(nul > 0), "\n")
}
