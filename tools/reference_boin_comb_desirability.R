# Independent base-R reference for BOINComb enumerated desirability-rank tables.
# Validates Beta(y + 0.5, n - y + 0.5) posterior interval mass, Beta(1, 1)
# overdose elimination, pure posterior average ranks, and separate +0.0005*n
# conduct tie-breaking scores.

boin_boundaries <- function(target, p_safe = 0.6 * target, p_tox = 1.4 * target) {
  lambda_e <- log((1 - p_safe) / (1 - target)) /
    log(target * (1 - p_safe) / (p_safe * (1 - target)))
  lambda_d <- log((1 - target) / (1 - p_tox)) /
    log(p_tox * (1 - target) / (target * (1 - p_tox)))
  c(lambda_e = lambda_e, lambda_d = lambda_d)
}

desirability_reference <- function(target, sample_sizes, elim = 0.95) {
  b <- boin_boundaries(target)
  rows <- do.call(rbind, lapply(sample_sizes, function(n) {
    data.frame(n = rep(n, n + 1L), y = 0:n)
  }))
  a <- rows$y + 0.5
  bb <- rows$n - rows$y + 0.5
  # Tail-safe interval mass
  cdf_hi <- pbeta(b["lambda_d"], a, bb)
  mass <- ifelse(
    cdf_hi <= 0.5,
    cdf_hi - pbeta(b["lambda_e"], a, bb),
    pbeta(b["lambda_e"], a, bb, lower.tail = FALSE) -
      pbeta(b["lambda_d"], a, bb, lower.tail = FALSE)
  )
  overdose <- pbeta(target, rows$y + 1, rows$n - rows$y + 1, lower.tail = FALSE)
  eliminated <- (rows$n >= 3L) & (overdose > elim)
  pure_rank <- rep(NA_real_, nrow(rows))
  keep <- !eliminated
  pure_rank[keep] <- rank(mass[keep], ties.method = "average")
  conduct_score <- ifelse(eliminated, -Inf, mass + 0.0005 * rows$n)
  rows$interval_probability <- mass
  rows$overdose_probability <- overdose
  rows$eliminated <- eliminated
  rows$rank <- pure_rank
  rows$conduct_score <- conduct_score
  rows
}

for (target in c(0.2, 0.3)) {
  cat(sprintf("=== TARGET %.2f ===\n", target))
  tbl <- desirability_reference(target, c(0L, 3L, 6L))
  for (i in seq_len(nrow(tbl))) {
    cat(sprintf(
      "n=%d y=%d mass=%.17g overdose=%.17g elim=%s rank=%.17g conduct=%.17g\n",
      tbl$n[i], tbl$y[i], tbl$interval_probability[i], tbl$overdose_probability[i],
      if (tbl$eliminated[i]) "TRUE" else "FALSE",
      tbl$rank[i], tbl$conduct_score[i]
    ))
  }
}
