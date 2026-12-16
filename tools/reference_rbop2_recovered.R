# Independent base-R numerical reference for recovered two-arm BOP2 (rBOP2) contracts.
# Generates tests/fixtures/rbop2-recovered-reference.json with zero external R packages.
# References Zhao et al. (2022) and official rBOP2 v1.1.1.0 (Figshare 10.6084/m9.figshare.19329384).

options(digits = 17)

to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.logical(x) && length(x) == 1) return(if (is.na(x)) "null" else if (x) "true" else "false")
  if (is.numeric(x) && length(x) == 1) {
    if (is.na(x)) return("null")
    return(sprintf("%.17g", x))
  }
  if (is.character(x) && length(x) == 1) {
    escaped <- gsub("\\\\", "\\\\\\\\", x)
    escaped <- gsub("\"", "\\\\\"", escaped)
    return(paste0("\"", escaped, "\""))
  }
  if (is.list(x) && !is.null(names(x))) {
    parts <- mapply(function(k, v) paste0(to_json(k), ": ", to_json(v)), names(x), x, SIMPLIFY = TRUE)
    return(paste0("{", paste(parts, collapse = ", "), "}"))
  }
  if (is.list(x)) {
    return(paste0("[", paste(vapply(x, to_json, character(1)), collapse = ", "), "]"))
  }
  if (is.matrix(x)) {
    rows <- lapply(seq_len(nrow(x)), function(i) as.list(unname(x[i, ])))
    return(to_json(rows))
  }
  # Atomic vector of length != 1
  if (length(x) == 0) return("[]")
  return(paste0("[", paste(vapply(as.list(unname(x)), to_json, character(1)), collapse = ", "), "]"))
}

beta_diff_prob <- function(endpoint, a_e, b_e, a_c, b_c, margin) {
  # Exact probability integral transform U ~ Unif(0, 1), X = Q_1(U), removing all
  # Beta(a < 1) endpoint singularities cleanly.
  if (margin >= 1) return(0.0)
  if (margin <= -1) return(1.0)
  if (endpoint == "efficacy") {
    a1 <- a_e; b1 <- b_e; a2 <- a_c; b2 <- b_c
  } else {
    a1 <- a_c; b1 <- b_c; a2 <- a_e; b2 <- b_e
  }
  # P(X1 > X2 + margin) = int_0^1 F2(Q1(u) - margin) du
  # Split at breakpoints where Q1(u) = margin or Q1(u) = 1 + margin.
  u_lo <- if (margin > 0) pbeta(margin, a1, b1) else 0.0
  u_hi <- if (margin < 0) pbeta(1.0 + margin, a1, b1) else 1.0
  integrand <- function(u) {
    x <- qbeta(u, a1, b1) - margin
    pbeta(pmin(pmax(x, 0.0), 1.0), a2, b2)
  }
  val <- 1.0 - u_hi
  if (u_hi > u_lo) {
    cuts <- c(u_lo, u_hi)
    mu2 <- a2 / (a2 + b2)
    sd2 <- sqrt(a2 * b2 / ((a2 + b2)^2 * (a2 + b2 + 1)))
    for (pt in c(mu2 - 3 * sd2, mu2, mu2 + 3 * sd2) + margin) {
      if (pt > 0 && pt < 1) {
        up <- pbeta(pt, a1, b1)
        if (up > u_lo && up < u_hi) cuts <- c(cuts, up)
      }
    }
    cuts <- sort(unique(cuts))
    for (k in seq_len(length(cuts) - 1)) {
      if (cuts[k + 1] - cuts[k] <= 1e-14) next
      res <- integrate(
        integrand,
        lower = cuts[k],
        upper = cuts[k + 1],
        rel.tol = 1e-9,
        abs.tol = 1e-11,
        subdivisions = 500,
        stop.on.error = FALSE
      )
      stopifnot(is.finite(res$value), is.finite(res$abs.error), res$abs.error < 1e-9)
      val <- val + res$value
    }
  }
  val
}

parametric_cutoffs <- function(totals, lam, gamma, monitoring) {
  info <- totals / max(totals)
  lower <- lam * (info ^ gamma)
  lower[length(lower)] <- lam
  if (monitoring == "futility") {
    upper <- rep(1.0, length(totals))
    upper[length(upper)] <- lam
  } else {
    z <- qnorm(0.5 + lam / 2)
    upper <- 2 * pnorm(z / sqrt(info)) - 1
    upper[length(upper)] <- lam
  }
  list(information_fraction = info, lower_cutoffs = lower, upper_cutoffs = upper)
}

# 1. Parametric cutoffs & native grids
cutoffs_cases <- list(
  list(
    totals = c(20, 40, 60, 80), lam = 0.92, gamma = 1.0, monitoring = "superiority_and_futility",
    result = parametric_cutoffs(c(20, 40, 60, 80), 0.92, 1.0, "superiority_and_futility")
  ),
  list(
    totals = c(20, 40, 60, 80), lam = 0.78, gamma = 0.89, monitoring = "superiority_and_futility",
    result = parametric_cutoffs(c(20, 40, 60, 80), 0.78, 0.89, "superiority_and_futility")
  ),
  list(
    totals = c(15, 30, 45), lam = 0.85, gamma = 0.65, monitoring = "futility",
    result = parametric_cutoffs(c(15, 30, 45), 0.85, 0.65, "futility")
  )
)

shiny_lam <- sort(unique(round(c(seq(0.5, 0.975, by = 0.025), seq(0.90, 0.99, by = 0.01), seq(0.80, 0.90, by = 0.005)), 12)))
shiny_gamma <- log(seq(0.7, 0.5, by = -0.01)) / log(0.5)
script_lam_005 <- sort(unique(round(c(seq(0.5, 0.95, by = 0.025), seq(0.90, 0.99, by = 0.01), seq(0.9 - 0.05, 1 - 0.05, by = 0.005)), 12)))
script_gamma <- log(seq(0.7, 0.5, by = -0.05)) / log(0.5)

# 2. Exact binary DP helper
binom_kernel <- function(old_n, new_n, p) {
  dn <- new_n - old_n
  K <- matrix(0, nrow = new_n + 1, ncol = old_n + 1)
  for (j in 0:old_n) {
    for (add in 0:dn) {
      K[j + add + 1, j + 1] <- dbinom(add, dn, p)
    }
  }
  K
}

binary_surface <- function(looks, prior, endpoint, margin) {
  lapply(seq_len(nrow(looks)), function(l) {
    ne <- looks[l, 1]; nc <- looks[l, 2]
    mat <- matrix(0, nrow = ne + 1, ncol = nc + 1)
    for (e in 0:ne) {
      for (c in 0:nc) {
        mat[e + 1, c + 1] <- beta_diff_prob(
          endpoint,
          prior[1, 1] + e, prior[1, 2] + ne - e,
          prior[2, 1] + c, prior[2, 2] + nc - c,
          margin
        )
      }
    }
    mat
  })
}

binary_oc <- function(looks, surface, lower, upper, monitoring, pe, pc) {
  alive <- matrix(1, 1, 1)
  old_e <- 0; old_c <- 0
  n_looks <- nrow(looks)
  pos <- 0; en <- 0
  for (l in seq_len(n_looks)) {
    ne <- looks[l, 1]; nc <- looks[l, 2]
    cur <- binom_kernel(old_e, ne, pe) %*% alive %*% t(binom_kernel(old_c, nc, pc))
    q <- surface[[l]]
    fut <- q < lower[l]
    if (l == n_looks) {
      sup <- q >= upper[l]
      pos <- pos + sum(cur[sup])
      en <- en + (ne + nc) * sum(cur)
    } else {
      sup <- if (monitoring == "futility") matrix(FALSE, nrow(q), ncol(q)) else (q >= upper[l])
      pos <- pos + sum(cur[sup])
      stopped <- fut | sup
      en <- en + (ne + nc) * sum(cur[stopped])
      cur[stopped] <- 0
      alive <- cur
    }
    old_e <- ne; old_c <- nc
  }
  list(positive = pos, expected_total = en)
}

# Binary Case A: Unequal allocation ratio 1.5 -> looks [[3,2],[6,4]], efficacy margin -0.05
looks_a <- rbind(c(3, 2), c(6, 4))
prior_a <- rbind(c(0.3, 0.7), c(0.25, 0.75))
surf_a <- binary_surface(looks_a, prior_a, "efficacy", -0.05)
lam_g <- c(0.65, 0.75, 0.85, 0.90)
gam_g <- c(0.6, 0.8, 1.0)

cal_binary_case <- function(looks, prior, surface, endpoint, margin, pc, pe_alt, alpha, monitoring) {
  pe_null <- if (endpoint == "efficacy") pc + margin else pc - margin
  totals <- looks[, 1] + looks[, 2]
  t1_mat <- matrix(0, length(lam_g), length(gam_g))
  pwr_mat <- matrix(0, length(lam_g), length(gam_g))
  en0_mat <- matrix(0, length(lam_g), length(gam_g))
  en1_mat <- matrix(0, length(lam_g), length(gam_g))
  best_i <- NA; best_j <- NA; best_pwr <- -1; best_en0 <- Inf
  for (i in seq_along(lam_g)) {
    for (j in seq_along(gam_g)) {
      cuts <- parametric_cutoffs(totals, lam_g[i], gam_g[j], monitoring)
      oc0 <- binary_oc(looks, surface, cuts$lower_cutoffs, cuts$upper_cutoffs, monitoring, pe_null, pc)
      oc1 <- binary_oc(looks, surface, cuts$lower_cutoffs, cuts$upper_cutoffs, monitoring, pe_alt, pc)
      t1_mat[i, j] <- oc0$positive
      pwr_mat[i, j] <- oc1$positive
      en0_mat[i, j] <- oc0$expected_total
      en1_mat[i, j] <- oc1$expected_total
      if (oc0$positive <= alpha) {
        if (oc1$positive > best_pwr || (oc1$positive == best_pwr && oc0$expected_total < best_en0)) {
          best_pwr <- oc1$positive; best_en0 <- oc0$expected_total
          best_i <- i; best_j <- j
        }
      }
    }
  }
  list(
    endpoint = endpoint, monitoring = monitoring, margin = margin,
    control_rate = pc, null_experimental_rate = pe_null, alternative_experimental_rate = pe_alt,
    alpha = alpha, lam_grid = lam_g, gamma_grid = gam_g,
    selected_lam = if (is.na(best_i)) NULL else lam_g[best_i],
    selected_gamma = if (is.na(best_j)) NULL else gam_g[best_j],
    type_i_error = t1_mat, power = pwr_mat, expected_null_n = en0_mat, expected_alt_n = en1_mat
  )
}

bin_eff_sf <- cal_binary_case(looks_a, prior_a, surf_a, "efficacy", -0.05, 0.25, 0.55, 0.15, "superiority_and_futility")
bin_eff_f  <- cal_binary_case(looks_a, prior_a, surf_a, "efficacy", -0.05, 0.25, 0.55, 0.15, "futility")

# Binary Case B: Toxicity with nonzero margins (-0.05 and +0.05) verifying boundary null p_E0 = p_C - margin
surf_tox_neg <- binary_surface(looks_a, prior_a, "toxicity", -0.05)
surf_tox_pos <- binary_surface(looks_a, prior_a, "toxicity", 0.05)
bin_tox_neg <- cal_binary_case(looks_a, prior_a, surf_tox_neg, "toxicity", -0.05, 0.35, 0.15, 0.15, "superiority_and_futility")
bin_tox_pos <- cal_binary_case(looks_a, prior_a, surf_tox_pos, "toxicity", 0.05, 0.40, 0.15, 0.15, "futility")

# Binary Case C: Realistic 80-patient non-inferiority design matching Table S2 (lam=0.92, gamma=1.0, margin=-0.05)
looks_80 <- rbind(c(10, 10), c(20, 20), c(30, 30), c(40, 40))
prior_80 <- rbind(c(0.2, 0.8), c(0.2, 0.8))
surf_80 <- binary_surface(looks_80, prior_80, "efficacy", -0.05)
cuts_80 <- parametric_cutoffs(c(20, 40, 60, 80), 0.92, 1.0, "superiority_and_futility")
s2_rates <- c(0.10, 0.15, 0.20, 0.30, 0.40)
s2_ocs <- lapply(s2_rates, function(pe) {
  oc <- binary_oc(looks_80, surf_80, cuts_80$lower_cutoffs, cuts_80$upper_cutoffs, "superiority_and_futility", pe, 0.20)
  list(experimental_rate = pe, control_rate = 0.20, overall_positive = oc$positive, expected_total = oc$expected_total)
})

# 3. Paired endpoints: null experimental construction (calculation.cpp lines 775-808)
paired_null_exp <- function(pc, endpoint, margins) {
  p11_c <- pc[1]; p1_c <- pc[1] + pc[2]; p2_c <- pc[1] + pc[3]
  d1 <- margins[1]
  d2 <- if (endpoint == "co_primary_efficacy") margins[2] else -margins[2]
  p1_e <- p1_c + d1
  p2_e <- p2_c + d2
  p11_e <- (p11_c / (p1_c * p2_c)) * p1_e * p2_e
  c(p11_e, p1_e - p11_e, p2_e - p11_e, 1 - p1_e - p2_e + p11_e)
}

paired_null_cases <- list(
  list(
    endpoint = "co_primary_efficacy", control_probs = c(0.05, 0.15, 0.15, 0.65),
    margins = c(-0.05, -0.05),
    null_experimental_probs = paired_null_exp(c(0.05, 0.15, 0.15, 0.65), "co_primary_efficacy", c(-0.05, -0.05))
  ),
  list(
    endpoint = "efficacy_toxicity", control_probs = c(0.05, 0.15, 0.20, 0.60),
    margins = c(-0.05, -0.05),
    null_experimental_probs = paired_null_exp(c(0.05, 0.15, 0.20, 0.60), "efficacy_toxicity", c(-0.05, -0.05))
  ),
  list(
    endpoint = "efficacy_toxicity", control_probs = c(0.10, 0.20, 0.15, 0.55),
    margins = c(0.05, 0.05),
    null_experimental_probs = paired_null_exp(c(0.10, 0.20, 0.15, 0.55), "efficacy_toxicity", c(0.05, 0.05))
  )
)

# 4. Independent brute-force path enumeration for paired endpoints!
# Every single patient draws one of 4 elementary outcomes {1:(1,1), 2:(1,0), 3:(0,1), 4:(0,0)}.
# For looks = [[2, 1], [4, 2]] (total 6 patients across two arms, unequal allocation ratio 2.0!),
# there are 4^6 = 4096 complete patient paths -- exact independent enumeration with zero DP code shared!
enumerate_paired_exact <- function(looks, dir_prior, endpoint, margins, lower, upper, monitoring, pe, pc) {
  # Marginal Beta priors from Dirichlet [11, 10, 01, 00]
  p1 <- rbind(
    c(dir_prior[1, 1] + dir_prior[1, 2], dir_prior[1, 3] + dir_prior[1, 4]),
    c(dir_prior[2, 1] + dir_prior[2, 2], dir_prior[2, 3] + dir_prior[2, 4])
  )
  p2 <- rbind(
    c(dir_prior[1, 1] + dir_prior[1, 3], dir_prior[1, 2] + dir_prior[1, 4]),
    c(dir_prior[2, 1] + dir_prior[2, 3], dir_prior[2, 2] + dir_prior[2, 4])
  )
  d2_kind <- if (endpoint == "co_primary_efficacy") "efficacy" else "toxicity"
  s1 <- binary_surface(looks, p1, "efficacy", margins[1])
  s2 <- binary_surface(looks, p2, d2_kind, margins[2])

  # Looks must be 2 looks for this enumerator: look1 = (ne1, nc1), look2 = (ne2, nc2)
  ne1 <- looks[1, 1]; nc1 <- looks[1, 2]
  ne2 <- looks[2, 1]; nc2 <- looks[2, 2]
  n_tot <- ne2 + nc2
  # Map outcome code 1..4 -> (y1, y2)
  y1_map <- c(1L, 1L, 0L, 0L)
  y2_map <- c(1L, 0L, 1L, 0L)

  grid <- as.matrix(expand.grid(rep(list(1:4), n_tot)))
  e_idx <- seq_len(ne2)
  c_idx <- seq_len(nc2) + ne2

  mass_ef <- 0; mass_es <- 0; mass_fn <- 0; mass_fp <- 0
  for (r in seq_len(nrow(grid))) {
    row <- grid[r, ]
    e_cells <- row[e_idx]
    c_cells <- row[c_idx]
    w <- prod(pe[e_cells]) * prod(pc[c_cells])

    # Look 1 marginal counts
    x1_e1 <- sum(y1_map[e_cells[1:ne1]])
    x2_e1 <- sum(y2_map[e_cells[1:ne1]])
    x1_c1 <- sum(y1_map[c_cells[1:nc1]])
    x2_c1 <- sum(y2_map[c_cells[1:nc1]])

    q1_1 <- s1[[1]][x1_e1 + 1, x1_c1 + 1]
    q2_1 <- s2[[1]][x2_e1 + 1, x2_c1 + 1]

    f1 <- q1_1 < lower[1]; sup1 <- q1_1 >= upper[1]
    f2 <- q2_1 < lower[1]; sup2 <- q2_1 >= upper[1]

    dec1 <- 0L
    if (endpoint == "co_primary_efficacy") {
      if (monitoring == "superiority_and_futility" && (sup1 || sup2)) {
        dec1 <- 1L
      } else if (f1 && f2) {
        dec1 <- -1L
      }
    } else {
      if (f1 || f2) {
        dec1 <- -1L
      } else if (monitoring == "superiority_and_futility" && sup1) {
        dec1 <- 1L
      }
    }

    if (dec1 == -1L) {
      mass_ef <- mass_ef + w
    } else if (dec1 == 1L) {
      mass_es <- mass_es + w
    } else {
      x1_e2 <- sum(y1_map[e_cells])
      x2_e2 <- sum(y2_map[e_cells])
      x1_c2 <- sum(y1_map[c_cells])
      x2_c2 <- sum(y2_map[c_cells])
      q1_2 <- s1[[2]][x1_e2 + 1, x1_c2 + 1]
      q2_2 <- s2[[2]][x2_e2 + 1, x2_c2 + 1]
      pos2 <- if (endpoint == "co_primary_efficacy") {
        (q1_2 >= upper[2]) || (q2_2 >= upper[2])
      } else {
        (q1_2 >= upper[2]) && (q2_2 >= upper[2])
      }
      if (pos2) mass_fp <- mass_fp + w else mass_fn <- mass_fn + w
    }
  }
  stopifnot(abs((mass_ef + mass_es + mass_fn + mass_fp) - 1.0) < 1e-12)
  early <- mass_ef + mass_es
  no_early <- mass_fn + mass_fp
  list(
    early_futility = mass_ef,
    early_superiority = mass_es,
    early_stopping = early,
    final_negative = mass_fn,
    final_positive = mass_fp,
    overall_positive = mass_es + mass_fp,
    overall_negative = mass_ef + mass_fn,
    probability_no_early_stop = no_early,
    expected_experimental_n = ne1 * early + ne2 * no_early,
    expected_control_n = nc1 * early + nc2 * no_early,
    expected_total_n = (ne1 + nc1) * early + (ne2 + nc2) * no_early
  )
}

looks_paired <- rbind(c(2, 1), c(4, 2))
prior_paired <- rbind(c(0.15, 0.25, 0.20, 0.40), c(0.10, 0.20, 0.25, 0.45))
pc_paired <- c(0.10, 0.15, 0.20, 0.55)
pe_paired_ce <- c(0.25, 0.30, 0.20, 0.25)
pe_paired_et <- c(0.05, 0.45, 0.10, 0.40)

paired_exact_cases <- list()
for (ep in c("co_primary_efficacy", "efficacy_toxicity")) {
  margins_ep <- if (ep == "co_primary_efficacy") c(-0.05, 0.05) else c(-0.05, 0.05)
  pe_ep <- if (ep == "co_primary_efficacy") pe_paired_ce else pe_paired_et
  for (mon in c("futility", "superiority_and_futility")) {
    cuts <- parametric_cutoffs(c(3, 6), 0.72, 0.85, mon)
    res_null <- enumerate_paired_exact(looks_paired, prior_paired, ep, margins_ep, cuts$lower_cutoffs, cuts$upper_cutoffs, mon, pc_paired, pc_paired)
    res_alt  <- enumerate_paired_exact(looks_paired, prior_paired, ep, margins_ep, cuts$lower_cutoffs, cuts$upper_cutoffs, mon, pe_ep, pc_paired)
    paired_exact_cases[[length(paired_exact_cases) + 1]] <- list(
      endpoint = ep, monitoring = mon, looks = looks_paired, prior = prior_paired,
      margins = margins_ep, lam = 0.72, gamma = 0.85,
      lower_cutoffs = cuts$lower_cutoffs, upper_cutoffs = cuts$upper_cutoffs,
      control_probs = pc_paired, experimental_probs_null = pc_paired, experimental_probs_alt = pe_ep,
      oc_null = res_null, oc_alt = res_alt
    )
  }
}

# 5. Exact paired calibration reference on looks = [[1,1],[2,2]] (4^4 = 256 paths, fast & exact!)
looks_pcal <- rbind(c(1, 1), c(2, 2))
prior_pcal <- rbind(c(0.1, 0.2, 0.2, 0.5), c(0.1, 0.2, 0.2, 0.5))
pcal_lam <- c(0.60, 0.75, 0.85)
pcal_gam <- c(0.6, 1.0)

paired_cal_cases <- list()
for (ep in c("co_primary_efficacy", "efficacy_toxicity")) {
  pc_c <- c(0.10, 0.15, 0.20, 0.55)
  pe_a <- if (ep == "co_primary_efficacy") c(0.30, 0.30, 0.20, 0.20) else c(0.05, 0.55, 0.05, 0.35)
  t1_m <- matrix(0, length(pcal_lam), length(pcal_gam))
  pw_m <- matrix(0, length(pcal_lam), length(pcal_gam))
  en0_m <- matrix(0, length(pcal_lam), length(pcal_gam))
  alpha_p <- 0.35
  bi <- NA; bj <- NA; bp <- -1; be <- Inf
  for (i in seq_along(pcal_lam)) {
    for (j in seq_along(pcal_gam)) {
      cuts <- parametric_cutoffs(c(2, 4), pcal_lam[i], pcal_gam[j], "superiority_and_futility")
      r0 <- enumerate_paired_exact(looks_pcal, prior_pcal, ep, c(0, 0), cuts$lower_cutoffs, cuts$upper_cutoffs, "superiority_and_futility", pc_c, pc_c)
      r1 <- enumerate_paired_exact(looks_pcal, prior_pcal, ep, c(0, 0), cuts$lower_cutoffs, cuts$upper_cutoffs, "superiority_and_futility", pe_a, pc_c)
      t1_m[i, j] <- r0$overall_positive
      pw_m[i, j] <- r1$overall_positive
      en0_m[i, j] <- r0$expected_total_n
      if (r0$overall_positive <= alpha_p) {
        if (r1$overall_positive > bp || (r1$overall_positive == bp && r0$expected_total_n < be)) {
          bp <- r1$overall_positive; be <- r0$expected_total_n; bi <- i; bj <- j
        }
      }
    }
  }
  paired_cal_cases[[length(paired_cal_cases) + 1]] <- list(
    endpoint = ep, monitoring = "superiority_and_futility",
    looks = looks_pcal, prior = prior_pcal, margins = c(0, 0),
    control_probs = pc_c, alternative_experimental_probs = pe_a,
    alpha = alpha_p, lam_grid = pcal_lam, gamma_grid = pcal_gam,
    selected_lam = if (is.na(bi)) NULL else pcal_lam[bi],
    selected_gamma = if (is.na(bj)) NULL else pcal_gam[bj],
    type_i_error = t1_m, power = pw_m, expected_null_n = en0_m
  )
}

payload <- list(
  source = "Independent base-R reference for rBOP2 recovered from Zhao et al. (2022) and Figshare 10.6084/m9.figshare.19329384",
  r_version = R.version.string,
  parametric_cutoffs = cutoffs_cases,
  native_grids = list(
    shiny_lam = shiny_lam,
    shiny_gamma = shiny_gamma,
    script_lam_alpha_005 = script_lam_005,
    script_gamma = script_gamma
  ),
  binary_parametric_calibration = list(
    looks = looks_a,
    prior = prior_a,
    cases = list(bin_eff_sf, bin_eff_f, bin_tox_neg, bin_tox_pos)
  ),
  binary_table_s2_exact = list(
    looks = looks_80,
    prior = prior_80,
    margin = -0.05,
    lam = 0.92,
    gamma = 1.0,
    monitoring = "superiority_and_futility",
    scenarios = s2_ocs
  ),
  paired_null_construction = paired_null_cases,
  paired_exact_enumeration = paired_exact_cases,
  paired_exact_calibration = paired_cal_cases
)

out_path <- "tests/fixtures/rbop2-recovered-reference.json"
writeLines(to_json(payload), con = out_path)
cat("Wrote", out_path, "\n")
