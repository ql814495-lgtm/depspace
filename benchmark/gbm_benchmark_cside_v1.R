# Benchmark, C-SIDE (spacexr 2.2.1) on the 32 paired sections, candidates only.
# One tissue component per spot (weight 1), explanatory variable = spot class (malignant 1, normal 0).
# Sections are replicates and tumours are groups. Per-section estimates are saved, then the package's own
# population inference is run with and without groups.
suppressMessages({library(spacexr); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE); NSEC <- if (length(args)) as.integer(args[1]) else Inf
root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; inp <- file.path(root, "cside_input"); out <- file.path(root, "cside"); dir.create(out, showWarnings = FALSE)
sec <- read.csv(file.path(root, "sections.csv")); genes <- read.csv(file.path(inp, "genes.csv"))$gene
if (is.finite(NSEC)) sec <- sec[sec$tumour %in% names(which(table(sec$tumour) >= 2))[1:2], ][1:NSEC, ]
set.seed(0); sp <- list(); ev <- list(); refc <- list(); reft <- c(); refn <- c()
for (s in sec$section) {
  m <- as(readMM(file.path(inp, paste0(s, ".mtx"))), "CsparseMatrix"); meta <- read.csv(file.path(inp, paste0(s, "_spots.csv")))
  bc <- paste0(s, "_", meta$spot); rownames(m) <- genes; colnames(m) <- bc
  coords <- data.frame(x = meta$x, y = meta$y, row.names = bc); nUMI <- setNames(meta$nUMI, bc)
  sp[[s]] <- SpatialRNA(coords, m, nUMI); ev[[s]] <- setNames(as.numeric(meta$malignant), bc)
  k <- sample(seq_along(bc), min(400, length(bc))); refc[[s]] <- m[, k]; reft <- c(reft, setNames(ifelse(meta$malignant[k] == 1, "tissue", "reference_normal"), bc[k])); refn <- c(refn, nUMI[k])
}
ref <- Reference(do.call(cbind, refc), factor(reft), refn, min_UMI = 100)
R <- create.RCTD.replicates(sp, ref, sec$section, max_cores = 8,   # groups are set at the population step: one tumour has a single section
                            gene_cutoff = 0, fc_cutoff = 0, gene_cutoff_reg = 0, fc_cutoff_reg = 0, UMI_min = 100, CELL_MIN_INSTANCE = 25)
for (i in seq_along(R@RCTD.reps)) {
  bc <- colnames(R@RCTD.reps[[i]]@spatialRNA@counts)
  w <- Matrix(cbind(tissue = rep(1, length(bc)), reference_normal = 0), sparse = TRUE); rownames(w) <- bc
  w <- w[, R@RCTD.reps[[i]]@cell_type_info$info[[2]], drop = FALSE]
  R@RCTD.reps[[i]] <- import_weights(R@RCTD.reps[[i]], w)
  ev[[i]] <- ev[[i]][bc]
}
t0 <- Sys.time()
R <- run.CSIDE.replicates(R, cell_types = "tissue", explanatory.variable.replicates = unname(ev), doublet_mode = FALSE, cell_types_present = "tissue",
                          gene_threshold = 1e-5, cell_type_threshold = 40, weight_threshold = 0.9, population_de = FALSE, fdr = 0.05, log_fc_thresh = 0)
cat("CSIDE fit minutes:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "\n")
saveRDS(R, file.path(out, if (is.finite(NSEC)) "RCTD_replicates_test.rds" else "RCTD_replicates.rds"))
cat("fit saved; population inference is in gbm_benchmark_cside_population_v1.R\n")
