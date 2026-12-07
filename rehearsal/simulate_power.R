# Power for H1 by simulation, analysed with the paper's primary model.
#
#   Rscript paper/websci27/power/simulate_power.R [sims_per_cell] [cores]
#
# H1 is the drill-vs-awareness difference in the pre-to-post change in d'.
# Each simulated study generates item-level "scam?" answers for two arms
# (drill, awareness) on the real form structure: three parallel forms of
# 14 vignettes (7 scam + 7 legitimate look-alikes), A/B counterbalanced across
# pre- and post-test within arm. It then fits the paper's probit mixed model
#
#   scam ~ status * phase * arm + form + (1 + status | pid) + (0 + sp | pid) + (1 | item)
#
# and tests the status:phase:arm coefficient (the effect on d') with a Wald z
# at alpha = .025 two-sided (Bonferroni over the two primary contrasts).
#
# Every generating parameter below is an ASSUMPTION, stated in the paper. They
# are not estimates from data: there are no participant data yet. Rerun with
# pilot estimates when they exist.

suppressPackageStartupMessages({
  library(lme4)
  library(parallel)
})

args <- commandArgs(trailingOnly = TRUE)
SIMS <- if (length(args) >= 1) as.integer(args[1]) else 300
CORES <- if (length(args) >= 2) as.integer(args[2]) else max(1, detectCores() - 2)

ASSUME <- list(
  d_mean = 1.0,        # baseline discrimination d'
  d_sd = 0.5,          # between-participant SD of baseline d'
  c_sd = 0.4,          # between-participant SD of response bias (probit units)
  gain_sd = 0.25,      # between-participant SD of the change in d'
  item_sd = 0.5,       # SD of item "scamminess" (crossed random effect)
  form_shift = c(A = 0, B = 0.1, C = -0.1),
  practice_gain = 0.10,  # change in d' in every arm (testing effect)
  bias_shift = c(drill = 0.10, awareness = 0.20)  # shift toward "scam" after treatment
)
ALPHA <- 0.025
N_PER_ARM <- c(100, 150, 200, 250, 300)
DELTA <- c(0.20, 0.30, 0.40)  # drill gain in d' beyond awareness (latent d' units)

simulate_study <- function(n, delta, a = ASSUME) {
  forms <- c("A", "B")
  items <- expand.grid(form = c("A", "B"), k = 1:14, stringsAsFactors = FALSE)
  items$item <- paste0(items$form, items$k)
  items$status <- ifelse(items$k <= 7, 0.5, -0.5)   # +0.5 scam, -0.5 legitimate
  items$b <- rnorm(nrow(items), 0, a$item_sd)

  arms <- rep(c("drill", "awareness"), each = n)
  pid <- seq_along(arms)
  # Form order counterbalanced within arm: half A->B, half B->A.
  order_ab <- rep(rep(c(TRUE, FALSE), length.out = n), 2)
  d0 <- rnorm(length(pid), a$d_mean, a$d_sd)
  c0 <- rnorm(length(pid), 0, a$c_sd)
  gain <- a$practice_gain + ifelse(arms == "drill", delta, 0) + rnorm(length(pid), 0, a$gain_sd)

  rows <- vector("list", 2 * length(pid))
  i <- 0
  for (p in pid) {
    for (phase in 0:1) {
      form <- if (xor(order_ab[p], phase == 1)) "A" else "B"
      it <- items[items$form == form, ]
      d <- d0[p] + phase * gain[p]
      bias <- c0[p] + phase * a$bias_shift[[arms[p]]] + a$form_shift[[form]]
      eta <- bias + it$b + d * it$status
      i <- i + 1
      rows[[i]] <- data.frame(
        pid = p, arm = arms[p], phase = phase, form = form, item = it$item,
        status = it$status, scam = rbinom(nrow(it), 1, pnorm(eta))
      )
    }
  }
  df <- do.call(rbind, rows)
  df$arm <- factor(df$arm, levels = c("awareness", "drill"))
  df$sp <- df$status * df$phase
  df$pid <- factor(df$pid)
  df
}

fit_one <- function(n, delta) {
  df <- simulate_study(n, delta)
  m <- tryCatch(
    suppressMessages(suppressWarnings(glmer(
      scam ~ status * phase * arm + form + (1 + status | pid) + (0 + sp | pid) + (1 | item),
      data = df, family = binomial(link = "probit"),
      control = glmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
    ))),
    error = function(e) NULL
  )
  if (is.null(m)) return(c(p = NA, est = NA))
  co <- summary(m)$coefficients
  row <- "status:phase:armdrill"
  c(p = co[row, "Pr(>|z|)"], est = co[row, "Estimate"])
}

cells <- expand.grid(n = N_PER_ARM, delta = DELTA)
cl <- makeCluster(CORES)
clusterSetRNGStream(cl, 20261111)
clusterExport(cl, c("simulate_study", "fit_one", "ASSUME"))
clusterEvalQ(cl, suppressPackageStartupMessages(library(lme4)))

results <- list()
for (r in seq_len(nrow(cells))) {
  n <- cells$n[r]; delta <- cells$delta[r]
  out <- parSapply(cl, seq_len(SIMS), function(s, n, delta) fit_one(n, delta), n = n, delta = delta)
  p <- out["p", ]; est <- out["est", ]
  ok <- !is.na(p)
  results[[r]] <- data.frame(
    n_per_arm = n, delta = delta, sims = SIMS, fitted = sum(ok),
    power = mean(p[ok] < ALPHA), mean_estimate = mean(est[ok])
  )
  print(results[[r]], row.names = FALSE)
  flush.console()
}
stopCluster(cl)

res <- do.call(rbind, results)
here <- tryCatch(dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))),
                 error = function(e) ".")
write.csv(res, file.path(here, "power_results.csv"), row.names = FALSE)
writeLines(capture.output(str(ASSUME)), file.path(here, "power_assumptions.txt"))
cat("\nWrote", file.path(here, "power_results.csv"), "\n")
