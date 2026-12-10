suppressMessages(library(scClassify))
HLCA_DIR <- "/mnt/storage/bzhang/CellField/data/scclassify_hlca"
QC_DIR <- "/mnt/storage/bzhang/CellField/data/scclassify_luad_qc"
OUT <- "/mnt/storage/bzhang/CellField/data/scclassify_luad_bi"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)

hlca_ref <- as.matrix(read.csv(file.path(HLCA_DIR, "hlca_reference_log1p.csv")))
hlca_meta <- read.csv(file.path(HLCA_DIR, "hlca_reference_meta.csv"))
measured <- as.matrix(read.csv(file.path(QC_DIR, "measured_log1p.csv")))
meta_q <- read.csv(file.path(QC_DIR, "celltype.csv"))

common <- intersect(colnames(hlca_ref), colnames(measured))
hlca_ref <- hlca_ref[, common]; measured_c <- measured[, common]

trainMat <- t(hlca_ref); rownames(trainMat) <- common; colnames(trainMat) <- paste0("r", seq_len(ncol(trainMat)))
labels_ref <- hlca_meta$celltype

set.seed(0); qry_idx <- sample(seq_len(nrow(measured_c)), 3000)
testMat <- t(measured_c[qry_idx, , drop = FALSE]); rownames(testMat) <- common; colnames(testMat) <- paste0("q", seq_len(ncol(testMat)))

# BI feature selection
tr <- train_scClassify(exprsMat_train = trainMat, cellTypes_train = labels_ref, selectFeatures = "BI")
hvg <- unique(unlist(tr$hierarchyKNNRes[["BI"]]$hvg))
cat("selected HVG (BI):", length(hvg), "\n")
cat("intersect with query:", length(intersect(rownames(testMat), hvg)), "\n")

pr <- predict_scClassify(exprsMat_test = testMat, trainRes = tr, features = "BI")
p <- pr[[1]]$predRes
cat("coverage:", round(mean(!is.na(p)), 4), " abstention:", round(mean(is.na(p)), 4), "\n")
cat("prediction distribution:\n")
print(sort(table(p, useNA = "ifany"), decreasing = TRUE))

# save
write.csv(data.frame(query_cell = qry_idx, pred = p), file.path(OUT, "scclassify_bi_oracle_pred.csv"), row.names = FALSE)
cat("BI_ORACLE_DONE\n")
