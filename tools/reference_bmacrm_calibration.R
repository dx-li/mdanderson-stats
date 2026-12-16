# Independent base-R reference for BMA-CRM skeleton generation, nonequivalence Q,
# candidate Q-ranking, and Yin & Yuan (2009) JASA one-level conduct decisions.
# Uses pinned dfcrm::getprior from research/raw/dfcrm/dfcrm.R plus base-R lm()
# and scalar quadrature. No Python calls or external R packages are required.
# Run from the repository root with:
#   Rscript tools/reference_bmacrm_calibration.R
options(warn = 2, digits = 17)

native <- new.env()
sys.source("research/raw/dfcrm/dfcrm.R", envir = native)

# Minimal deterministic base-R JSON emitter (handles nested lists, vectors, scalars).
to_json <- function(x, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  pad_in <- paste(rep("  ", indent + 1L), collapse = "")
  if (is.null(x)) return("null")
  if (is.logical(x) && length(x) == 1L) return(if (x) "true" else "false")
  if (is.character(x) && length(x) == 1L) {
    escaped <- gsub("\\\\", "\\\\\\\\", x)
    escaped <- gsub("\"", "\\\\\"", escaped)
    return(paste0("\"", escaped, "\""))
  }
  if (is.numeric(x) && length(x) == 1L) {
    if (is.integer(x)) return(as.character(x))
    return(sprintf("%.17g", x))
  }
  if (is.matrix(x)) {
    rows <- vapply(seq_len(nrow(x)), function(i) to_json(as.numeric(x[i, ]), indent + 1L), character(1))
    return(paste0("[\n", pad_in, paste(rows, collapse = paste0(",\n", pad_in)), "\n", pad, "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (!is.null(nms) && all(nzchar(nms))) {
      entries <- vapply(seq_along(x), function(i) {
        paste0("\"", nms[i], "\": ", to_json(x[[i]], indent + 1L))
      }, character(1))
      return(paste0("{\n", pad_in, paste(entries, collapse = paste0(",\n", pad_in)), "\n", pad, "}"))
    }
    entries <- vapply(x, function(el) to_json(el, indent + 1L), character(1))
    return(paste0("[\n", pad_in, paste(entries, collapse = paste0(",\n", pad_in)), "\n", pad, "]"))
  }
  if (is.atomic(x)) {
    elems <- vapply(seq_along(x), function(i) to_json(x[[i]], indent), character(1))
    return(paste0("[", paste(elems, collapse = ", "), "]"))
  }
  stop("Unsupported type in to_json")
}

# 1. dfcrm::getprior reference cases (1-based nu in R, 0-based prior_mtd in JSON).
getprior_specs <- list(
  list(name = "empiric_paper_crm", halfwidth = 0.05, target = 0.30, nu = 5L, nlevel = 8L, model = "empiric", intercept = 3.0),
  list(name = "empiric_nu1", halfwidth = 0.05, target = 0.30, nu = 1L, nlevel = 8L, model = "empiric", intercept = 3.0),
  list(name = "empiric_nu_last", halfwidth = 0.05, target = 0.30, nu = 8L, nlevel = 8L, model = "empiric", intercept = 3.0),
  list(name = "empiric_wide_extreme", halfwidth = 0.15, target = 0.30, nu = 8L, nlevel = 8L, model = "empiric", intercept = 3.0),
  list(name = "empiric_narrow", halfwidth = 0.02, target = 0.20, nu = 3L, nlevel = 6L, model = "empiric", intercept = 3.0),
  list(name = "empiric_single_dose", halfwidth = 0.05, target = 0.25, nu = 1L, nlevel = 1L, model = "empiric", intercept = 3.0),
  list(name = "logistic_default", halfwidth = 0.05, target = 0.30, nu = 4L, nlevel = 8L, model = "logistic", intercept = 3.0),
  list(name = "logistic_nu1", halfwidth = 0.04, target = 0.25, nu = 1L, nlevel = 5L, model = "logistic", intercept = 3.0),
  list(name = "logistic_nu_last", halfwidth = 0.06, target = 0.30, nu = 5L, nlevel = 5L, model = "logistic", intercept = 4.5)
)

getprior_cases <- lapply(getprior_specs, function(sp) {
  sk <- native$getprior(sp$halfwidth, sp$target, sp$nu, sp$nlevel, model = sp$model, intcpt = sp$intercept)
  list(
    name = sp$name,
    halfwidth = sp$halfwidth,
    target = sp$target,
    prior_mtd = as.integer(sp$nu - 1L),
    n_doses = as.integer(sp$nlevel),
    model = sp$model,
    intercept = sp$intercept,
    skeleton = as.list(as.numeric(sk))
  )
})

# 2. Base-R lm() nonequivalence measure Q = 1 - mean(R_k^2).
compute_q <- function(skels, include_intercept) {
  q <- t(log(skels)) # J x K
  K <- ncol(q)
  r2 <- vapply(seq_len(K), function(k) {
    fit <- if (include_intercept) lm(q[, k] ~ q[, -k]) else lm(q[, k] ~ q[, -k] - 1)
    # Suppress near-perfect-fit summary.lm warning when R^2 == 1 identically.
    suppressWarnings(summary(fit)$r.squared)
  }, numeric(1))
  r2 <- pmin(pmax(r2, 0.0), 1.0)
  list(
    r_squared = as.list(r2),
    mean_r_squared = mean(r2),
    nonequivalence = max(0.0, 1.0 - mean(r2))
  )
}

pan_yuan_empirical <- rbind(
  c(0.30, 0.39, 0.48, 0.57, 0.64, 0.71, 0.76, 0.81),
  c(0.15, 0.19, 0.22, 0.26, 0.30, 0.34, 0.38, 0.42),
  c(0.0001, 0.002, 0.01, 0.038, 0.095, 0.19, 0.30, 0.42)
)
theorem3_equiv <- rbind(
  native$getprior(0.05, 0.30, 3L, 8L),
  native$getprior(0.05, 0.30, 5L, 8L),
  native$getprior(0.05, 0.30, 8L, 8L)
)
distinct_top1 <- rbind(
  native$getprior(0.02, 0.30, 3L, 8L),
  native$getprior(0.14, 0.30, 5L, 8L),
  native$getprior(0.15, 0.30, 8L, 8L)
)
distinct_mid <- rbind(
  native$getprior(0.02, 0.30, 3L, 8L),
  native$getprior(0.08, 0.30, 5L, 8L),
  native$getprior(0.15, 0.30, 8L, 8L)
)
p_base <- c(0.05, 0.15, 0.30, 0.50, 0.70)
nonpower_shift <- rbind(p_base, 0.5 * (p_base^0.8))
four_skel <- rbind(
  native$getprior(0.02, 0.25, 1L, 6L),
  native$getprior(0.05, 0.25, 3L, 6L),
  native$getprior(0.09, 0.25, 4L, 6L),
  native$getprior(0.13, 0.25, 6L, 6L)
)

neq_sets <- list(
  pan_yuan_empirical = pan_yuan_empirical,
  theorem3_equivalent_same_delta = theorem3_equiv,
  distinct_getprior_top1 = distinct_top1,
  distinct_getprior_mid = distinct_mid,
  two_skeleton_nonpower_shift = nonpower_shift,
  four_skeleton_six_dose = four_skel
)

nonequivalence_cases <- list()
for (nm in names(neq_sets)) {
  mat <- neq_sets[[nm]]
  for (inc in c(TRUE, FALSE)) {
    res <- compute_q(mat, inc)
    nonequivalence_cases[[length(nonequivalence_cases) + 1L]] <- list(
      name = nm,
      include_intercept = inc,
      skeletons = mat,
      r_squared = res$r_squared,
      mean_r_squared = res$mean_r_squared,
      nonequivalence = res$nonequivalence
    )
  }
}

# 3. Top-10 distinct combinations C(14, 3) on Pan & Yuan's [0.02..0.15] grid.
deltas <- round(seq(0.02, 0.15, by = 0.01), 4)
nu_vec <- c(3L, 5L, 8L)
pools <- lapply(nu_vec, function(nu) lapply(deltas, function(d) native$getprior(d, 0.30, nu, 8L)))
combs <- combn(seq_along(deltas), 3L, simplify = FALSE)

rank_top10 <- function(include_intercept) {
  vals <- vapply(combs, function(idx) {
    mat <- rbind(pools[[1L]][[idx[1L]]], pools[[2L]][[idx[2L]]], pools[[3L]][[idx[3L]]])
    compute_q(mat, include_intercept)$nonequivalence
  }, numeric(1))
  ord <- order(-vals)[1:10]
  lapply(seq_along(ord), function(r) {
    i <- ord[r]
    idx <- combs[[i]]
    list(
      rank = as.integer(r),
      halfwidths = as.list(deltas[idx]),
      nonequivalence = vals[i]
    )
  })
}

top_q_rankings <- list(
  target = 0.30,
  n_doses = 8L,
  n_skeletons = 3L,
  prior_mtds = as.list(as.integer(nu_vec - 1L)),
  halfwidth_grid = as.list(deltas),
  with_intercept = rank_top10(TRUE),
  without_intercept = rank_top10(FALSE)
)

# 4. Independent base-R BMA-CRM posterior + Yin & Yuan (2009) JASA one-level conduct.
fit_bma_r <- function(skels, y, n, target = 0.30, sd = sqrt(2)) {
  K <- nrow(skels)
  J <- ncol(skels)
  fits <- lapply(seq_len(K), function(k) {
    p <- skels[k, ]
    lp <- function(a) vapply(a, function(v)
      sum(dbinom(y, n, exp(log(p) * exp(v)), log = TRUE)) + dnorm(v, 0, sd, log = TRUE),
      numeric(1))
    obj <- function(a) {
      v <- -lp(a)
      if (is.infinite(v) && v > 0) .Machine$double.xmax else v
    }
    mode <- optimize(obj, c(-40 * sd, 40 * sd), tol = 1e-10)$minimum
    shift <- lp(mode)
    wt <- function(a) exp(lp(a) - shift)
    cuts <- sort(unique(c(-Inf, mode + sd * c(-12, -4, -1, -0.1, 0, 0.1, 1, 4, 12), Inf)))
    integ <- function(f, lower = -Inf, upper = Inf) {
      parts <- c(lower, cuts[cuts > lower & cuts < upper], upper)
      sum(vapply(seq_len(length(parts) - 1L), function(i)
        integrate(function(a) wt(a) * f(a), parts[i], parts[i + 1L],
                  abs.tol = 1e-13, rel.tol = 1e-10, subdivisions = 200)$value,
        numeric(1)))
    }
    one <- function(a) rep(1, length(a))
    z <- integ(one)
    dmean <- vapply(seq_len(J), function(j) integ(function(a) exp(log(p[j]) * exp(a))) / z, numeric(1))
    thr0 <- log(-log(target)) - log(-log(p[1L]))
    od0 <- if (thr0 <= mode) integ(one, upper = thr0) / z else 1.0 - integ(one, lower = thr0) / z
    list(log_ev = shift + log(z), dose_mean = dmean, od0 = od0)
  })
  lev <- vapply(fits, function(f) f$log_ev, numeric(1))
  w <- exp(lev - max(lev))
  w <- w / sum(w)
  bma_mean <- Reduce(`+`, Map(function(f, wk) wk * f$dose_mean, fits, w))
  bma_od0 <- sum(w * vapply(fits, function(f) f$od0, numeric(1)))
  list(weights = w, dose_mean = bma_mean, safety_probability = bma_od0)
}

jasa_skels <- rbind(
  c(0.10, 0.21, 0.24, 0.30, 0.45),
  c(0.15, 0.26, 0.29, 0.35, 0.50),
  c(0.20, 0.31, 0.34, 0.40, 0.55)
)

jasa_specs <- list(
  list(name = "escalate_step_limited", y = c(0L, 0L, 0L, 0L, 0L), n = c(3L, 3L, 0L, 0L, 0L), current_dose = 1L, final = FALSE),
  list(name = "stay_at_target", y = c(0L, 1L, 1L, 1L, 0L), n = c(3L, 6L, 6L, 3L, 0L), current_dose = 3L, final = FALSE),
  list(name = "deescalate_step_limited", y = c(0L, 0L, 2L, 3L, 0L), n = c(3L, 3L, 3L, 3L, 0L), current_dose = 3L, final = FALSE),
  list(name = "safety_stop", y = c(3L, 0L, 0L, 0L, 0L), n = c(3L, 0L, 0L, 0L, 0L), current_dose = 0L, final = FALSE),
  list(name = "final_mtd_selection", y = c(0L, 1L, 2L, 2L, 0L), n = c(3L, 6L, 9L, 3L, 0L), current_dose = 2L, final = TRUE)
)

jasa_cases <- lapply(jasa_specs, function(sp) {
  post <- fit_bma_r(jasa_skels, sp$y, sp$n, target = 0.30, sd = sqrt(2))
  jstar <- which.min(abs(post$dose_mean - 0.30)) - 1L
  if (post$safety_probability > 0.9) {
    action <- "stop"
    dose <- NULL
    direction <- "stop"
    step_limited <- FALSE
  } else if (sp$final) {
    action <- "select_mtd"
    dose <- as.integer(jstar)
    direction <- "select_mtd"
    step_limited <- FALSE
  } else if (jstar > sp$current_dose) {
    action <- "treat"
    dose <- as.integer(sp$current_dose + 1L)
    direction <- "escalate"
    step_limited <- (jstar > dose)
  } else if (jstar < sp$current_dose) {
    action <- "treat"
    dose <- as.integer(sp$current_dose - 1L)
    direction <- "deescalate"
    step_limited <- (jstar < dose)
  } else {
    action <- "treat"
    dose <- as.integer(sp$current_dose)
    direction <- "stay"
    step_limited <- FALSE
  }
  list(
    name = sp$name,
    events = as.list(sp$y),
    subjects = as.list(sp$n),
    current_dose = sp$current_dose,
    final = sp$final,
    dose_mean = as.list(post$dose_mean),
    safety_probability = post$safety_probability,
    unconstrained_dose = as.integer(jstar),
    action = action,
    dose = dose,
    direction = direction,
    step_limited = step_limited
  )
})

payload <- list(
  source = list(
    dfcrm = "research/raw/dfcrm/dfcrm.R (Lee & Cheung 2009 getprior)",
    pan_yuan = "research/raw/pmc-efetch-2026-12-16/PMC5026535.xml (Pan & Yuan 2017)",
    yin_yuan = "Yin & Yuan (2009 JASA) one-level BMA-CRM conduct"
  ),
  getprior_cases = getprior_cases,
  nonequivalence_cases = nonequivalence_cases,
  top_q_rankings = top_q_rankings,
  jasa_decision = list(
    skeletons = jasa_skels,
    target = 0.30,
    prior_sd = sqrt(2),
    safety_cutoff = 0.9,
    cases = jasa_cases
  )
)

writeLines(to_json(payload), "tests/fixtures/bmacrm-calibration-reference.json", useBytes = TRUE)
cat("Wrote tests/fixtures/bmacrm-calibration-reference.json\n")
