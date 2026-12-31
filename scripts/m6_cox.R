#!/usr/bin/env Rscript
# R survival supplies the Efron fits and a second implementation of the KM tests.
Sys.setenv(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
options(warn=2, digits=17)
invisible(Sys.setlocale("LC_COLLATE", "C"))
suppressPackageStartupMessages(library(survival))

fit_score <- function(d, covariates, model) {
  vars <- c("score", covariates)
  sample <- d[complete.cases(d[, c("time", "event", vars)]), , drop=FALSE]
  out <- data.frame(cohort=d$cohort[1], signature=d$signature[1], model=model,
                    adjusted_for=paste(covariates, collapse="+"),
                    n=nrow(sample), deaths=sum(sample$event), beta=NA_real_, se=NA_real_,
                    hr=NA_real_, lower=NA_real_, upper=NA_real_, wald_z=NA_real_, p=NA_real_,
                    c_index=NA_real_, fixed_c=NA_real_, ph_score_p=NA_real_, ph_global_p=NA_real_,
                    status="ok", ph_status="ok")
  tryCatch({
    if (out$n == 0) stop("no complete cases")
    if (out$deaths == 0) stop("no deaths")
    if (any(vapply(sample[, vars, drop=FALSE], function(v) length(unique(v)) < 2, logical(1))))
      stop("constant covariate")
    form <- reformulate(vars, response="Surv(time, event)")
    fit <- coxph(form, data=sample, ties="efron", x=TRUE, y=TRUE, model=TRUE, singular.ok=FALSE,
                 control=coxph.control(eps=1e-10, iter.max=60))
    b <- unname(coef(fit)["score"])
    se <- sqrt(vcov(fit)["score", "score"])
    if (!is.finite(b) || !is.finite(se) || se <= 0) stop("singular information")
    out$beta <- b
    out$se <- se
    out$hr <- exp(b)
    out$lower <- exp(b-qnorm(.975)*se)
    out$upper <- exp(b+qnorm(.975)*se)
    out$wald_z <- b/se
    out$p <- 2*pnorm(-abs(b/se))
    out$c_index <- concordance(fit, timefix=FALSE)$concordance
    out$fixed_c <- concordance(Surv(time,event) ~ score, data=sample, reverse=TRUE,
                               timefix=FALSE)$concordance
    if (!all(is.finite(c(out$hr, out$lower, out$upper, out$c_index, out$fixed_c, out$p))))
      stop("non-finite model estimate")
    ph <- tryCatch(cox.zph(fit, transform="km")$table, error=function(e) conditionMessage(e))
    if (is.character(ph)) {
      out$ph_status <- ph
    } else {
      out$ph_score_p <- ph["score", "p"]
      out$ph_global_p <- ph["GLOBAL", "p"]
      if (!all(is.finite(c(out$ph_score_p, out$ph_global_p))))
        out$ph_status <- "undefined proportional hazards test"
    }
    out
  }, error=function(e) {
    for (column in c("beta", "se", "hr", "lower", "upper", "wald_z", "p", "c_index",
                      "fixed_c", "ph_score_p", "ph_global_p")) out[[column]] <- NA_real_
    out$status <- conditionMessage(e)
    out$ph_status <- "not fitted"
    out
  })
}

check_curves <- function(d) {
  bins <- quantile(d$score, c(1/3, .5, 2/3), names=FALSE, type=7)
  d$half <- as.integer(d$score > bins[2])
  d$third <- as.integer(d$score > bins[1]) + as.integer(d$score > bins[3])
  m <- survdiff(Surv(time,event) ~ half, data=d)
  t <- survdiff(Surv(time,event) ~ third, data=d)
  u <- c(0,1,2)
  z <- sum(u*(t$obs-t$exp))/sqrt(as.numeric(t(u) %*% t$var %*% u))
  data.frame(cohort=d$cohort[1], signature=d$signature[1], median_p=m$pvalue,
             tertile_p=t$pvalue, trend_p=2*pnorm(-abs(z)))
}

args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args) == 3)
x <- read.csv(args[1], check.names=FALSE, na.strings=c("NA", ""))
models <- list()
checks <- list()
groups <- split(x, interaction(x$cohort, x$signature, drop=TRUE))
for (d in groups) {
  basic <- c("age10", "male")
  specs <- list(univariate=character(0), age_sex=basic)
  if (d$cohort[1] == "TARGET-OS") {
    specs$clinical <- c(basic, "metastatic_dx")
    specs$clinical_site <- c(basic, "metastatic_dx", "axial")
  } else {
    specs$huvos <- c(basic, "huvos_good")
  }
  if (d$signature[1] != "Proliferation") specs$proliferation <- c("proliferation")
  for (model in names(specs)) {
    models[[length(models)+1]] <- fit_score(d, specs[[model]], model)
  }
  checks[[length(checks)+1]] <- check_curves(d)
}
write.csv(do.call(rbind,models),args[2],na="",row.names=FALSE)
write.csv(do.call(rbind,checks),args[3],na="",row.names=FALSE)
cat(R.version.string, "survival", as.character(packageVersion("survival")), "\n")
