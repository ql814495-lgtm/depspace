# Benchmark, Beyondcell 2.2.2: drug sensitivity signatures (SSc, 581 signatures) scored on every malignant and normal spot of the
# 32 paired sections. Writes, per section, the mean Beyondcell score of each signature in malignant and in normal spots.
suppressMessages({library(beyondcell); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE); NSEC <- if (length(args)) as.integer(args[1]) else Inf
root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; inp <- file.path(root, "beyondcell_input"); out <- file.path(root, "beyondcell"); dir.create(out, showWarnings = FALSE)
sec <- read.csv(file.path(root, "sections.csv")); genes <- read.csv(file.path(inp, "genes.csv"))$gene; if (is.finite(NSEC)) sec <- sec[seq_len(NSEC), ]
gs <- GetCollection(SSc); res <- list()
for (s in sec$section) {
  f <- file.path(out, paste0(s, "_mean_bcs.csv")); if (file.exists(f)) next
  m <- as(readMM(file.path(inp, paste0(s, ".mtx"))), "CsparseMatrix"); meta <- read.csv(file.path(inp, paste0(s, "_spots.csv")))
  rownames(m) <- genes; colnames(m) <- meta$spot; m <- m[rowSums(m) > 0, ]
  x <- as.matrix(log1p(t(t(m) / colSums(m)) * 1e4))
  bc <- suppressWarnings(suppressMessages(bcScore(x, gs, expr.thres = 0.1))); b <- bc@normalized[, meta$spot, drop = FALSE]
  d <- data.frame(signature = rownames(b), malignant = rowMeans(b[, meta$malignant == 1, drop = FALSE], na.rm = TRUE), normal = rowMeans(b[, meta$malignant == 0, drop = FALSE], na.rm = TRUE),
                  switch_point = bc@switch.point[rownames(b)], n_malignant = sum(meta$malignant == 1), n_normal = sum(meta$malignant == 0))
  write.csv(d, f, row.names = FALSE); cat(s, nrow(d), "signatures scored,", sum(is.finite(d$malignant) & is.finite(d$normal)), "with both classes\n")
}
