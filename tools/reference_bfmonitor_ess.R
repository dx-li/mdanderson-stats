# Independent base-R numerical quadrature references for BFMonitor Morita (2008)
# ESS and iMOM shape calibration (Zhou, Lin, & Lee, 2021, Section 3.4; PMC9308506).
# Uses only base R stats::integrate, stats::uniroot, stats::optimize, and
# original-coordinate p in (p0, 1) integration with finite-difference curvature
# cross-checks. No external R packages, Python routines, or vendor code.
options(digits = 17, warn = 2)

imom_log_tau <- function(p0, mode, k) {
  2 * log(mode - p0) + log1p(1 / (2 * k)) / k
}

imom_tau <- function(p0, mode, k) {
  exp(imom_log_tau(p0, mode, k))
}

imom_log_pdf <- function(p, p0, mode, k) {
  lt <- imom_log_tau(p0, mode, k)
  c_val <- exp(k * (lt - 2 * log1p(-p0)))
  gap <- p - p0
  z <- exp(k * (lt - 2 * log(gap)))
  log(2 * k) + k * lt - (2 * k + 1) * log(gap) - z + c_val
}

imom_pdf <- function(p, p0, mode, k) {
  out <- numeric(length(p))
  active <- p > p0 & p < 1
  if (any(active)) {
    out[active] <- exp(imom_log_pdf(p[active], p0, mode, k))
  }
  out
}

imom_mean_direct <- function(p0, mode, k) {
  # Verify normalization directly in original p-coordinate first.
  mass_lo <- integrate(
    function(p) imom_pdf(p, p0, mode, k),
    lower = p0, upper = mode, rel.tol = 1e-12, abs.tol = 1e-14, subdivisions = 2000L
  )$value
  mass_hi <- integrate(
    function(p) imom_pdf(p, p0, mode, k),
    lower = mode, upper = 1, rel.tol = 1e-12, abs.tol = 1e-14, subdivisions = 2000L
  )$value
  stopifnot(abs((mass_lo + mass_hi) - 1) < 1e-10)

  mean_lo <- integrate(
    function(p) p * imom_pdf(p, p0, mode, k),
    lower = p0, upper = mode, rel.tol = 1e-12, abs.tol = 1e-14, subdivisions = 2000L
  )$value
  mean_hi <- integrate(
    function(p) p * imom_pdf(p, p0, mode, k),
    lower = mode, upper = 1, rel.tol = 1e-12, abs.tol = 1e-14, subdivisions = 2000L
  )$value
  mean_lo + mean_hi
}

morita_ess_direct <- function(p0, mode, k, reference_ess = 1e-4, check_fd = TRUE) {
  mu <- imom_mean_direct(p0, mode, k)
  lt <- imom_log_tau(p0, mode, k)
  gap <- mu - p0
  z <- exp(k * (lt - 2 * log(gap)))

  i_pi <- (2 * k + 1) * (2 * k * z - 1) / (gap^2)
  a0 <- reference_ess * mu
  b0 <- reference_ess * (1 - mu)
  i_pi0 <- (a0 - 1) / (mu^2) + (b0 - 1) / ((1 - mu)^2)
  fisher <- 1 / (mu * (1 - mu))

  if (check_fd) {
    h <- min(1e-4, 0.05 * min(gap, 1 - mu))
    fd_pi <- -(
      imom_log_pdf(mu + h, p0, mode, k) -
      2 * imom_log_pdf(mu, p0, mode, k) +
      imom_log_pdf(mu - h, p0, mode, k)
    ) / (h^2)
    fd_pi0 <- -(
      dbeta(mu + h, a0, b0, log = TRUE) -
      2 * dbeta(mu, a0, b0, log = TRUE) +
      dbeta(mu - h, a0, b0, log = TRUE)
    ) / (h^2)
    stopifnot(abs(fd_pi - i_pi) <= max(1e-4, abs(i_pi) * 1e-5))
    stopifnot(abs(fd_pi0 - i_pi0) <= max(1e-4, abs(i_pi0) * 1e-5))
  }

  list(
    null_rate = p0,
    mode = mode,
    shape = k,
    nu = 2 * k,
    tau = exp(lt),
    reference_ess = reference_ess,
    prior_mean = mu,
    prior_information = i_pi,
    reference_information = i_pi0,
    fisher_information = fisher,
    ess = (i_pi - i_pi0) / fisher
  )
}

calibrate_shape_direct <- function(p0, mode, target_ess, reference_ess = 1e-4) {
  grid <- exp(seq(log(0.1), log(25), length.out = 60L))
  vals <- vapply(
    grid,
    function(k) morita_ess_direct(p0, mode, k, reference_ess, check_fd = FALSE)$ess,
    numeric(1)
  )
  min_idx <- which.min(vals)
  if (min_idx > 1L) {
    opt <- optimize(
      function(k) morita_ess_direct(p0, mode, k, reference_ess, check_fd = FALSE)$ess,
      interval = c(grid[min_idx - 1L], grid[min(length(grid), min_idx + 1L)]),
      tol = 1e-11
    )
    k_floor <- opt$minimum
    ess_floor <- opt$objective
  } else {
    k_floor <- grid[1L]
    ess_floor <- vals[1L]
  }
  keep <- grid > k_floor
  b_ks <- c(k_floor, grid[keep])
  b_vals <- c(ess_floor, vals[keep])
  stopifnot(all(diff(b_vals) >= -1e-9))
  stopifnot(target_ess >= b_vals[1L], target_ess <= b_vals[length(b_vals)])

  idx <- max(which(b_vals <= target_ess))
  if (b_vals[idx] == target_ess) {
    k_star <- b_ks[idx]
  } else {
    root <- uniroot(
      function(k) morita_ess_direct(p0, mode, k, reference_ess, check_fd = FALSE)$ess - target_ess,
      interval = c(b_ks[idx], b_ks[idx + 1L]),
      tol = 1e-13
    )
    k_star <- root$root
  }

  exact <- morita_ess_direct(p0, mode, k_star, reference_ess, check_fd = TRUE)
  stopifnot(abs(exact$ess - target_ess) < 1e-9)

  k_r01 <- round(k_star, 2)
  r01 <- morita_ess_direct(p0, mode, k_r01, reference_ess, check_fd = FALSE)
  k_r05 <- round(round(k_star * 20) * 0.05, 2)
  r05 <- morita_ess_direct(p0, mode, k_r05, reference_ess, check_fd = FALSE)

  list(
    null_rate = p0,
    mode = mode,
    target_ess = target_ess,
    reference_ess = reference_ess,
    exact_shape = k_star,
    exact_nu = 2 * k_star,
    exact_tau = exact$tau,
    exact_prior_mean = exact$prior_mean,
    exact_ess = exact$ess,
    rounded_0_01 = list(
      shape = k_r01,
      nu = 2 * k_r01,
      tau = r01$tau,
      prior_mean = r01$prior_mean,
      ess = r01$ess
    ),
    rounded_0_05 = list(
      shape = k_r05,
      nu = 2 * k_r05,
      tau = r05$tau,
      prior_mean = r05$prior_mean,
      ess = r05$ess
    )
  )
}

direct_specs <- list(
  list(p0 = 0.2, mode = 0.4, k = 0.5, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 1.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 1.24, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 1.25, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 2.04, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 5.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.3, k = 0.5, ref = 1e-4),
  list(p0 = 0.2, mode = 0.3, k = 0.8, ref = 1e-4),
  list(p0 = 0.2, mode = 0.3, k = 1.5, ref = 1e-4),
  list(p0 = 0.1, mode = 0.3, k = 1.5, ref = 1e-4),
  list(p0 = 0.5, mode = 0.7, k = 2.0, ref = 1e-4),
  list(p0 = 0.7, mode = 0.85, k = 1.2, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, k = 1.24, ref = 1e-3),
  list(p0 = 0.2, mode = 0.4, k = 1.24, ref = 1e-6)
)

calibration_specs <- list(
  list(p0 = 0.2, mode = 0.4, target_ess = 5.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, target_ess = 20.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, target_ess = 10.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, target_ess = 50.0, ref = 1e-4),
  list(p0 = 0.1, mode = 0.3, target_ess = 5.0, ref = 1e-4),
  list(p0 = 0.1, mode = 0.3, target_ess = 15.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.3, target_ess = 1.5, ref = 1e-4),
  list(p0 = 0.2, mode = 0.3, target_ess = 5.0, ref = 1e-4),
  list(p0 = 0.3, mode = 0.5, target_ess = 10.0, ref = 1e-4),
  list(p0 = 0.5, mode = 0.7, target_ess = 10.0, ref = 1e-4),
  list(p0 = 0.7, mode = 0.85, target_ess = 25.0, ref = 1e-4),
  list(p0 = 0.2, mode = 0.4, target_ess = 5.0, ref = 1e-3)
)

direct_results <- lapply(
  direct_specs,
  function(s) morita_ess_direct(s$p0, s$mode, s$k, s$ref, check_fd = TRUE)
)
calibration_results <- lapply(
  calibration_specs,
  function(s) calibrate_shape_direct(s$p0, s$mode, s$target_ess, s$ref)
)

# Assert Table 1 Zhou, Lin, & Lee (2021) benchmarks directly in R.
stopifnot(calibration_results[[1]]$rounded_0_01$shape == 1.24)
stopifnot(abs(calibration_results[[1]]$rounded_0_01$tau - 0.0526) < 5e-5)
stopifnot(calibration_results[[2]]$rounded_0_01$shape == 2.04)
stopifnot(abs(calibration_results[[2]]$rounded_0_01$tau - 0.0445) < 5e-5)

to_json <- function(x, indent = 0L) {
  pad <- paste(rep("  ", indent), collapse = "")
  pad_next <- paste(rep("  ", indent + 1L), collapse = "")
  if (is.null(x)) {
    return("null")
  }
  if (is.logical(x) && length(x) == 1L) {
    return(if (x) "true" else "false")
  }
  if (is.character(x) && length(x) == 1L) {
    escaped <- gsub("\\\\", "\\\\\\\\", x)
    escaped <- gsub("\"", "\\\\\"", escaped)
    return(paste0("\"", escaped, "\""))
  }
  if (is.numeric(x) && length(x) == 1L) {
    stopifnot(is.finite(x))
    return(sprintf("%.17g", x))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      if (length(x) == 0L) return("[]")
      elems <- vapply(x, function(el) paste0(pad_next, to_json(el, indent + 1L)), character(1))
      return(paste0("[\n", paste(elems, collapse = ",\n"), "\n", pad, "]"))
    }
    pairs <- vapply(
      seq_along(x),
      function(i) paste0(pad_next, to_json(nms[i]), ": ", to_json(x[[i]], indent + 1L)),
      character(1)
    )
    return(paste0("{\n", paste(pairs, collapse = ",\n"), "\n", pad, "}"))
  }
  stop("unsupported JSON type")
}

payload <- list(
  generator = "tools/reference_bfmonitor_ess.R",
  r_version = R.version.string,
  source = "Zhou, Lin, & Lee (2021) Section 3.4 (PMC9308506); Morita, Thall, & Mueller (2008)",
  direct_ess = direct_results,
  calibrations = calibration_results
)

writeLines(to_json(payload), "tests/fixtures/bfmonitor-ess-reference.json", useBytes = TRUE)
cat("Wrote tests/fixtures/bfmonitor-ess-reference.json successfully.\n")
