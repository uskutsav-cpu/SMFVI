#!/usr/bin/env Rscript
# Called by m6_raw_audit.py after checksum verification. No source decoder or
# scored patient vector from the reference implementation enters a calculation.
Sys.setenv(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
options(warn=2, digits=17)
invisible(Sys.setlocale("LC_COLLATE", "C"))
suppressPackageStartupMessages(library(survival))

args <- commandArgs(TRUE)
stopifnot(length(args) == 1L, file.exists(file.path(args, "sites.csv")))
local_file <- function(name) file.path(args, name)
raw_file <- function(name) file.path("data/m6_clinical", name)
result <- function(name) file.path("results/m6", name)
get_json <- function(path) jsonlite::fromJSON(path, simplifyVector=FALSE)
get_api <- function(name) get_json(raw_file(paste0("TARGET-OS.", name, ".json")))$data$hits
lock <- get_json("results/m6_locked_signatures.json")
genes <- get_json(result("gene_panels.json"))
panel <- sort(unlist(c(genes$view_A, genes$view_B), use.names=FALSE))
stopifnot(length(panel) == 401L, !anyDuplicated(toupper(panel)))

max_gap <- function(x, y) {
  stopifnot(length(x) == length(y), all(is.na(x) == is.na(y)))
  max(0, abs(x-y), na.rm=TRUE)
}

# Collapse on the assay scale before standardization. Select from the entire
# locked input panel so the coverage and decile membership can be checked.
collapse <- function(labels, data) {
  ids <- match(toupper(trimws(labels)), toupper(panel))
  ok <- !is.na(ids)
  mat <- rowsum(data[ok, , drop=FALSE], ids[ok], reorder=TRUE)
  ix <- as.integer(rownames(mat))
  mat <- mat / tabulate(ids[ok], length(panel))[ix]
  rownames(mat) <- panel[ix]
  t(mat[apply(mat, 1, sd) > 1e-12, , drop=FALSE])
}

read_target <- function() {
  cases <- get_api("cases")
  files <- get_api("expression_files")
  follow <- get_api("follow_ups")
  names(cases) <- vapply(cases, function(r) r$submitter_id, "")
  names(follow) <- vapply(follow, function(r) r$submitter_id, "")
  keys <- vapply(files, function(r) {
    stopifnot(length(r$cases) == 1L, r$cases[[1]]$samples[[1]]$sample_type == "Primary Tumor")
    r$cases[[1]]$submitter_id
  }, "")
  stopifnot(length(keys) == 88L, !anyDuplicated(keys), all(keys %in% names(cases)))
  names(files) <- keys
  keys <- sort(keys)
  status <- vapply(cases[keys], function(r) r$demographic$vital_status, "")
  keys <- keys[status %in% c("Dead", "Alive")]
  sites <- read.csv(local_file("sites.csv"), colClasses="character")
  stopifnot(!anyDuplicated(sites$key), length(keys) == 86L)
  d <- do.call(rbind, lapply(keys, function(id) {
    case <- cases[[id]]
    dg <- case$diagnoses[[1]]
    dead <- case$demographic$vital_status == "Dead"
    days <- if (dead) case$demographic$days_to_death else {
      contact <- unlist(lapply(follow[[id]]$follow_ups, function(r) r$days_to_follow_up))
      max(c(dg$days_to_last_follow_up, contact), na.rm=TRUE)
    }
    loc <- if (is.null(dg$tissue_or_organ_of_origin)) "" else dg$tissue_or_organ_of_origin
    site <- if (grepl("Pelvic bones", loc)) 1 else if (grepl("limb", loc)) 0 else NA_real_
    extra <- sites[sites$key == id, , drop=FALSE]
    if (nrow(extra) == 1L) {
      if (extra$specific %in% c("Ilium", "Sacrum", "Pelvis")) site <- 1
      if (is.na(site) && extra$broad %in% c("Arm/hand", "Leg/foot")) site <- 0
    }
    stage <- match(c(dg$metastasis_at_diagnosis, NA_character_)[1],
                   c("No Metastasis", "Metastasis, NOS"))-1L
    data.frame(time=days/365.25*12, event=as.integer(dead), age10=dg$age_at_diagnosis/3652.5,
               male=as.integer(case$demographic$sex_at_birth=="male"),
               metastatic_dx=stage, axial=site)
  }))
  stopifnot(nrow(d) == 86L, sum(d$event)==29L, all(d$time >= 0))
  labels <- NULL
  measurements <- matrix(NA_real_, 60660L, length(keys))
  for (i in seq_along(keys)) {
    path <- raw_file(paste0(files[[keys[i]]]$file_id, ".star.tsv"))
    head <- readLines(path, n=2L)
    stopifnot(strsplit(head[2], "\t", fixed=TRUE)[[1]][7] == "tpm_unstranded")
    tab <- scan(path, what=list(NULL, "", NULL, NULL, NULL, NULL, 0, NULL, NULL),
                quiet=TRUE, skip=6L, sep="\t", quote="", comment.char="")
    if (i == 1L) labels <- tab[[2]]
    stopifnot(identical(labels, tab[[2]]), length(labels) == 60660L,
              abs(sum(tab[[7]])-1e6) < 10)
    measurements[,i] <- log2(tab[[7]] + 1)
  }
  list(d=d, x=collapse(labels, measurements))
}

read_geo <- function() {
  platform <- gzfile(raw_file("GPL10295_family.soft.gz"), "rt", encoding="latin1")
  on.exit(close(platform))
  repeat {
    line <- readLines(platform, n=1L)
    stopifnot(length(line)==1L)
    if (identical(line, "!platform_table_begin")) break
  }
  h <- strsplit(readLines(platform, n=1L), "\t", fixed=TRUE)[[1]]
  keep <- h %in% c("ID", "Symbol")
  stopifnot(identical(h[keep], c("ID", "Symbol")))
  ann <- read.delim(platform, nrows=48701L, header=FALSE, quote="", comment.char="",
                    col.names=h, colClasses=ifelse(keep, "character", "NULL"), check.names=FALSE)
  matrix_file <- gzfile(raw_file("GSE21257_series_matrix.txt.gz"), "rt")
  on.exit(close(matrix_file), add=TRUE)
  traits <- list()
  repeat {
    line <- readLines(matrix_file, n=1L)
    stopifnot(length(line)==1L)
    if (identical(line, "!series_matrix_table_begin")) break
    if (startsWith(line, "!Sample_characteristics_ch1")) {
      fields <- gsub('^"|"$', "", strsplit(line, "\t", fixed=TRUE)[[1]][-1])
      key <- unique(sub(": .*", "", fields))
      stopifnot(length(key)==1L)
      traits[[key]] <- sub("^[^:]+: ", "", fields)
    }
  }
  expr <- read.delim(matrix_file, nrows=48701L, check.names=FALSE, comment.char="",
                     colClasses=c("character",rep("numeric",53L)))
  idx <- match(expr[[1]], ann$ID)
  stopifnot(nrow(expr)==48701L, ncol(expr)==54L, !anyNA(idx), !anyDuplicated(idx))
  x <- collapse(ann$Symbol[idx], as.matrix(expr[,-1]))
  grade <- traits[["huvos grade"]]
  d <- data.frame(time=as.numeric(gsub("[^0-9]", "", traits$status)),
                  event=as.integer(startsWith(traits$status, "Deceased")),
                  age10=as.numeric(sub(" months", "", traits$age))/120,
                  male=as.integer(traits$gender == "M"),
                  huvos_good=ifelse(grade=="Unknown", NA_real_, as.numeric(grade %in% c("3","4"))))
  case <- traits$group != "No metastases"
  stopifnot(nrow(d)==53L, sum(case)==34L, sum(d$event)==23L)
  list(d=d, x=x, case=case)
}

check_tail <- function(ref, z, simulated, center) {
  n <- sum(abs(simulated-center) >= abs(z-center)-1e-12)
  stopifnot(nrow(ref)==1L, ref$extreme==n, ref$n==length(simulated),
            abs(ref$empirical_p - (n+1)/(length(simulated)+1)) < 1e-12)
  n
}

models <- read.csv("data/m6_cache/clinical/models.csv")
summary_cox <- read.csv(result("cox.csv"))
metastasis <- read.csv(result("metastasis.csv"))
matched <- read.csv(result("matched_null.csv"))

audit <- function(name, sample) {
  reference <- read.csv(local_file(paste0(name, ".csv")))
  raw <- sample$x
  x <- scale(raw)
  n <- nrow(x)
  average <- colMeans(raw)
  bin <- floor((rank(average, ties.method="first")-1L)*10/ncol(raw))
  stopifnot(identical(colnames(raw), reference$gene), all(bin==reference$bin))
  y <- Surv(sample$d$time, sample$d$event)
  ctrl <- coxph.control(eps=1e-10, iter.max=60)
  wald <- function(v) {
    fit <- coxph.fit(x=matrix(v, ncol=1L), y=y, strata=NULL, offset=rep(0, n), init=NULL,
                     control=ctrl, weights=rep(1, n), method="efron",
                     rownames=as.character(seq_len(n)), resid=FALSE)
    unname(fit$coefficients[1]/sqrt(fit$var[1,1]))
  }
  auc <- function(v) {
    cases <- sum(sample$case)
    (sum(rank(v)[sample$case])-cases*(cases+1)/2)/(cases*(n-cases))
  }
  audit_score <- function(sig) {
    keys <- paste(name, sig, sep="__")
    draws <- as.matrix(read.csv(local_file(paste0(keys, ".csv")), header=FALSE))+1L
    ref <- as.matrix(read.csv(local_file(paste0(keys, ".ref")), header=FALSE))
    weights <- unlist(lock$signatures[[sig]]$weights)
    idx <- which(colnames(x) %in% names(weights))
    w <- weights[colnames(x)[idx]]
    stopifnot(nrow(draws)==1000L, ncol(draws)==length(idx), !any(draws %in% idx),
              all(apply(draws, 1L, anyDuplicated) == 0L),
              all(bin[draws] == rep(bin[idx], each=nrow(draws))))
    score <- as.vector(scale(x[,idx,drop=FALSE] %*% w))
    simulated <- scale(vapply(seq_len(nrow(draws)), function(i) {
      as.vector(x[,draws[i,], drop=FALSE] %*% w)
    }, numeric(n)))
    z <- wald(score)
    zs <- apply(simulated, 2L, wald)
    stopifnot(all(is.finite(zs)))
    evaluated <- models[models$cohort==name & models$signature==sig, ]
    stopifnot(nrow(evaluated)==n)
    observed <- summary_cox[summary_cox$cohort==name & summary_cox$signature==sig &
                            summary_cox$model=="univariate", ]
    null <- matched[matched$cohort==name & matched$signature==sig, ]
    clinical_err <- max(vapply(names(sample$d), function(k)
                                     max_gap(sample$d[[k]], evaluated[[k]]), 0.0))
    row <- data.frame(cohort=name, signature=sig, n=n, deaths=sum(sample$d$event),
                      universe=ncol(x), matched=length(w), draws=ncol(simulated),
                      abs_mean=max_gap(average, reference$average), abs_clinical=clinical_err,
                      abs_score=max_gap(score, evaluated$score), abs_z=max_gap(z, observed$wald_z),
                      abs_null_z=max_gap(zs, ref[,1]),
                      os_hits=check_tail(null[null$endpoint=="OS_Wald_z",], z, zs, 0),
                      abs_auc=NA_real_, abs_u=NA_real_, abs_p=NA_real_,
                      abs_null_auc=NA_real_, auc_hits=NA_integer_)
    if (name=="GSE21257") {
      u <- wilcox.test(score[sample$case], score[!sample$case], exact=FALSE, correct=TRUE)
      roc <- metastasis[metastasis$signature==sig, ]
      a <- auc(score)
      aa <- apply(simulated, 2L, auc)
      row$abs_auc <- max_gap(a, roc$auc)
      row$abs_u <- max_gap(u$statistic, roc$mann_whitney_u)
      row$abs_p <- max_gap(u$p.value, roc$p)
      row$abs_null_auc <- max_gap(aa, ref[,2])
      row$auc_hits <- check_tail(null[null$endpoint=="metastasis_AUC",], a, aa, .5)
    }
    stopifnot(max(row[grep("^abs_", names(row))], na.rm=TRUE) < 2e-6)
    row
  }
  do.call(rbind, lapply(names(lock$signatures), audit_score))
}

a <- audit("TARGET-OS", read_target())
b <- audit("GSE21257", read_geo())
write.csv(rbind(a,b), local_file("raw_agreement.csv"), row.names=FALSE, quote=FALSE, na="")
