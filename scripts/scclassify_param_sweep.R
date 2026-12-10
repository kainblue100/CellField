suppressMessages(library(scClassify))
HLCA_DIR <- "/mnt/storage/bzhang/CellField/data/scclassify_hlca"
QC_DIR <- "/mnt/storage/bzhang/CellField/data/scclassify_luad_qc"

hlca_ref <- as.matrix(read.csv(file.path(HLCA_DIR, "hlca_reference_log1p.csv")))  # 6400 x 301
hlca_meta <- read.csv(file.path(HLCA_DIR, "hlca_reference_meta.csv"))
measured <- as.matrix(read.csv(file.path(QC_DIR, "measured_log1p.csv")))  # 41207 x 302

common <- intersect(colnames(hlca_ref), colnames(measured))
hlca_ref <- hlca_ref[, common]; measured_c <- measured[, common]

trainMat <- t(hlca_ref)
rownames(trainMat) <- common
colnames(trainMat) <- paste0("r", seq_len(ncol(trainMat)))
labels_ref <- hlca_meta$celltype

set.seed(0)
qry_idx <- sample(seq_len(nrow(measured_c)), 3000)
testMat <- t(measured_c[qry_idx, , drop = FALSE])
rownames(testMat) <- common
colnames(testMat) <- paste0("q", seq_len(ncol(testMat)))

try_run <- function(tag, tree = "HOPACH", selectFeatures = "limma", topN = 50) {
    cat("\n=====", tag, "=====\n")
    tr <- tryCatch(
        train_scClassify(exprsMat_train = trainMat, cellTypes_train = labels_ref,
                         tree = tree, selectFeatures = selectFeatures, topN = topN),
        error = function(e) { cat("train error:", conditionMessage(e), "\n"); return(NULL) }
    )
    if (is.null(tr)) return()
    hvg <- unique(unlist(tr$hierarchyKNNRes[[selectFeatures]]$hvg))
    cat("selected HVG:", length(hvg), "\n")
    cat("intersect with query:", length(intersect(rownames(testMat), hvg)), "\n")
    pr <- tryCatch(predict_scClassify(exprsMat_test = testMat, trainRes = tr), error = function(e) NULL)
    if (!is.null(pr)) {
        p <- pr[[1]]$predRes
        cat("coverage:", round(mean(!is.na(p)), 4), " abstention:", round(mean(is.na(p)), 4), "\n")
        cat("pred dist:", paste(names(head(sort(table(p, useNA="ifany"), decreasing=TRUE), 5)), collapse=", "), "\n")
    }
}

try_run("tree=NULL", tree = NULL, selectFeatures = "limma")
try_run("tree=HOPACH, topN=100", tree = "HOPACH", selectFeatures = "limma", topN = 100)
try_run("selectFeatures=all", tree = "HOPACH", selectFeatures = "all")
try_run("selectFeatures=wilcox", tree = "HOPACH", selectFeatures = "wilcox")
cat("\nPARAM_SWEEP_DONE\n")
