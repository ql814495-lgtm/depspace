# Per-section C-SIDE estimates from the full fit, plus one run of the package's population inference (sections as replicates) as a check.
suppressMessages(library(spacexr)); root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; out <- file.path(root, "cside")
R <- readRDS(file.path(out, "RCTD_replicates.rds")); sec <- read.csv(file.path(root, "sections.csv"))
secs <- sapply(R@RCTD.reps, function(x) sub("_s[0-9]+$", "", colnames(x@spatialRNA@counts)[1])); stopifnot(all(secs %in% sec$section), !any(duplicated(secs)))
for (i in seq_along(R@RCTD.reps)) R@RCTD.reps[[i]]@internal_vars_de$cell_types_present <- colnames(R@RCTD.reps[[i]]@cell_type_info$info[[1]])
genes <- unique(unlist(lapply(R@RCTD.reps, function(x) rownames(x@de_results$gene_fits$mean_val))))
M <- S <- matrix(NA, length(genes), length(secs), dimnames = list(genes, secs))
for (i in seq_along(secs)) { gf <- R@RCTD.reps[[i]]@de_results$gene_fits; g <- rownames(gf$con_mat)[gf$con_mat[, "tissue"]]; M[g, i] <- gf$mean_val[g, "tissue"]; S[g, i] <- gf$s_mat[g, 2] }
write.csv(M, file.path(out, "cside_section_logfc.csv")); write.csv(S, file.path(out, "cside_section_se.csv"))
cat("sections", length(secs), "genes", length(genes), "fitted per section range", range(colSums(!is.na(M))), "\n")
P <- suppressMessages(CSIDE.population.inference(R, use.groups = FALSE, fdr = 0.05, log_fc_thresh = 0, CT.PROP = 0))
write.csv(P@population_de_results[["tissue"]], file.path(out, "cside_population_sections.csv")); cat("package population done\n")
