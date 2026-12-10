suppressMessages(library(scClassify))
REF <- "/mnt/storage/bzhang/CellField/data/scclassify_breast_cxg"
QRY <- "/mnt/storage/bzhang/CellField/data/scclassify_breast_cxg/query"

ref <- as.matrix(read.csv(file.path(REF, "breast_ref_log1p.csv")))
ref_meta <- read.csv(file.path(REF, "breast_ref_meta.csv"))
measured <- as.matrix(read.csv(file.path(QRY, "measured_log1p.csv")))
predicted <- as.matrix(read.csv(file.path(QRY, "predicted_log1p.csv")))
gt <- read.csv(file.path(QRY, "celltype.csv"))$celltype

common <- intersect(colnames(ref), colnames(measured))
ref <- ref[, common]; measured <- measured[, common]; predicted <- predicted[, common]

trainMat <- t(ref); rownames(trainMat) <- common; colnames(trainMat) <- paste0("r", seq_len(ncol(trainMat)))
labels_ref <- ref_meta$celltype

set.seed(0)
qry_idx <- sample(seq_len(nrow(measured)), 3000)
gt_q <- gt[qry_idx]
gt_q[is.na(gt_q)] <- "Other"

tr <- train_scClassify(exprsMat_train = trainMat, cellTypes_train = labels_ref, selectFeatures = "BI")
hvg <- unique(unlist(tr$hierarchyKNNRes[["BI"]]$hvg))
cat("selected HVG (BI):", length(hvg), "\n")

run <- function(qm, tag) {
    tm <- t(qm[qry_idx, , drop = FALSE]); rownames(tm) <- common; colnames(tm) <- paste0("q", seq_len(ncol(tm)))
    pr <- predict_scClassify(exprsMat_test = tm, trainRes = tr, features = "BI")
    p <- pr[[1]]$predRes
    cov <- mean(!is.na(p)); abst <- mean(is.na(p))
    p2 <- ifelse(is.na(p), "unassigned", p)
    acc <- mean(p2 == gt_q)
    cts <- sort(unique(c(gt_q, p2)))
    mf <- 0; nu <- 0
    for (ct in cts) {
        tp <- sum(gt_q == ct & p2 == ct); fp <- sum(gt_q != ct & p2 == ct); fn <- sum(gt_q == ct & p2 != ct)
        prec <- ifelse(tp+fp>0, tp/(tp+fp), 0); rec <- ifelse(tp+fn>0, tp/(tp+fn), 0)
        f1 <- ifelse(prec+rec>0, 2*prec*rec/(prec+rec), 0)
        mf <- mf + f1; nu <- nu + 1
    }
    cat("\n---", tag, "---\n")
    cat("coverage:", round(cov,4), " abstention:", round(abst,4), " accuracy:", round(acc,4), " macro-F1:", round(mf/nu,4), "\n")
    cat("pred dist:", paste(names(head(sort(table(p2,useNA="ifany"),decreasing=TRUE),6)), collapse=", "), "\n")
}

run(measured, "ORACLE (measured)")
run(predicted, "PREDICTED (CellField)")
cat("\nBREAST_SCCLASSIFY_DONE\n")
