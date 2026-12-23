# Benchmark, scTherapy step: differential expression between malignant and normal spots, per tumour and pooled, in the form the
# tool asks for (Seurat FindMarkers on log-normalised data; columns avg_log2FC and p_val_adj). scTherapy's own malignant-cell
# identification is not run because the spot classes are already defined.
suppressMessages({library(Seurat); library(Matrix)}); options(future.globals.maxSize = 8e9)
root <- "F:/LUAD_DepMap/05_results/benchmark_v1"; inp <- file.path(root, "beyondcell_input"); out <- file.path(root, "sctherapy"); dir.create(out, showWarnings = FALSE)
sec <- read.csv(file.path(root, "sections.csv")); genes <- read.csv(file.path(inp, "genes.csv"))$gene
gi <- read.delim(file.path(root, "tools/sctherapy_src/scTherapy/geneinfo_beta_input.txt")); keep <- genes %in% gi$gene_symbol; cat("genes in the model's gene space:", sum(keep), "of", nrow(gi), "\n")
load_tumour <- function(tm) { L <- list(); cl <- c()
  for (s in sec$section[sec$tumour == tm]) { m <- as(readMM(file.path(inp, paste0(s, ".mtx"))), "CsparseMatrix"); meta <- read.csv(file.path(inp, paste0(s, "_spots.csv")))
    tot <- colSums(m); m <- m[keep, ]; rownames(m) <- genes[keep]; colnames(m) <- paste0(s, "_", meta$spot)
    ok <- tot > 0; if (any(!ok)) cat(s, "spots with no counts dropped:", sum(!ok), "\n")
    L[[s]] <- as(log1p(t(t(m[, ok]) / tot[ok]) * 1e4), "CsparseMatrix"); cl <- c(cl, setNames(ifelse(meta$malignant == 1, "malignant", "normal"), colnames(m))[ok]) }
  list(x = do.call(cbind, L), cl = cl) }
deg <- function(x, cl, f) { cat(basename(f), "classes:", table(cl), " non-finite:", sum(!is.finite(x@x)), "\n"); so <- CreateSeuratObject(counts = x); so <- SetAssayData(so, layer = "data", new.data = x); Idents(so) <- factor(cl[colnames(so)])
  d <- FindMarkers(so, ident.1 = "malignant", ident.2 = "normal", logfc.threshold = 0, min.pct = 0, verbose = FALSE); write.csv(d[, c("avg_log2FC", "p_val_adj")], f)
  cat(basename(f), "spots", ncol(x), "| up", sum(d$p_val_adj <= 0.05 & d$avg_log2FC > 1), "down", sum(d$p_val_adj <= 0.05 & d$avg_log2FC < -1), "unchanged", sum(abs(d$avg_log2FC) < 0.1), "\n") }
X <- list(); CL <- c()
for (tm in unique(sec$tumour)) { d <- load_tumour(tm); deg(d$x, d$cl, file.path(out, paste0("deg_", tm, ".csv"))); X[[tm]] <- d$x; CL <- c(CL, d$cl) }
deg(do.call(cbind, X), CL, file.path(out, "deg_pooled.csv"))
