# Independent base-R reference for U-BOIN PMC7927960 Section 2.5 models:
# 1) Eqs. (16)-(17) Bayesian normal immune-activity admissibility (exact Student-t).
# 2) Eqs. (12)-(13) Scaled logistic regression posterior means and predictive
#    probabilities via deterministic 3D Gauss-Legendre / midpoint quadrature.

cat("=== PART 1: Immune admissibility (Eqs. 16-17) ===\n")
doses <- c(1, 1, 1, 1, 2, 2, 2, 3, 3, 4)
yi <- c(1.0, 1.4, 1.2, 0.8, 3.0, 3.5, 4.0, 2.0, 2.0, 5.0)
mu_lower <- 2.0
cutoff <- 0.90

for (j in 1:5) {
  vals <- yi[doses == j]
  nj <- length(vals)
  if (nj == 0) {
    cat(sprintf("dose=%d n=0 mean=NA sd=NA prob=NA adm=TRUE\n", j))
  } else if (nj == 1) {
    cat(sprintf("dose=%d n=1 mean=%.17g sd=NA prob=NA adm=TRUE\n", j, mean(vals)))
  } else {
    mj <- mean(vals)
    sj <- sd(vals)
    if (sj == 0) {
      prob <- if (mj < mu_lower) 1.0 else 0.0
    } else {
      prob <- pt((mu_lower - mj) / (sj / sqrt(nj)), df = nj - 1)
    }
    cat(sprintf(
      "dose=%d n=%d mean=%.17g sd=%.17g prob=%.17g adm=%s\n",
      j, nj, mj, sj, prob, if (prob <= cutoff) "TRUE" else "FALSE"
    ))
  }
}

cat("\n=== PART 2: Scaled logistic posterior (Eqs. 12-13) via 3D quadrature ===\n")
# Small observed dataset with standardized Y_I (mean 0, sd 0.5)
obs_yi <- c(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
obs_ye <- c(0, 0, 0, 1, 0, 1, 1, 1)
std_mean <- mean(obs_yi)
std_scale <- 2 * sd(obs_yi)
z_obs <- (obs_yi - std_mean) / std_scale
pend_yi <- c(2.5, 6.5)
z_pend <- (pend_yi - std_mean) / std_scale

# Deterministic tensor-product midpoint quadrature on:
# beta0 in [-7, 7], beta1 in (0, 8], lambda in (0, 1)
nb0 <- 45L
nb1 <- 45L
nlam <- 40L
b0_edges <- seq(-7, 7, length.out = nb0 + 1L)
b0_grid <- 0.5 * (b0_edges[-1] + b0_edges[-(nb0 + 1L)])
db0 <- b0_edges[2] - b0_edges[1]

b1_edges <- seq(0, 8, length.out = nb1 + 1L)
b1_grid <- 0.5 * (b1_edges[-1] + b1_edges[-(nb1 + 1L)])
db1 <- b1_edges[2] - b1_edges[1]

lam_edges <- seq(0, 1, length.out = nlam + 1L)
lam_grid <- 0.5 * (lam_edges[-1] + lam_edges[-(nlam + 1L)])
dlam <- lam_edges[2] - lam_edges[1]

# Compute unnormalized posterior weights on the 3D grid
log_prior_b0 <- dnorm(b0_grid, mean = 0, sd = 1.25, log = TRUE)
log_prior_b1 <- dgamma(b1_grid, shape = 1, rate = 1.2, log = TRUE)

w_total <- 0.0
m_b0 <- 0.0
m_b1 <- 0.0
m_lam <- 0.0
m_pred <- numeric(length(z_pend))

# Vectorize over lambda for speed
for (i0 in seq_len(nb0)) {
  b0 <- b0_grid[i0]
  lp0 <- log_prior_b0[i0]
  for (i1 in seq_len(nb1)) {
    b1 <- b1_grid[i1]
    lp01 <- lp0 + log_prior_b1[i1]
    eta <- b0 + b1 * z_obs
    expit_eta <- plogis(eta)
    # matrix: nlam x n_obs
    pi_mat <- outer(lam_grid, expit_eta, "*")
    ll <- rowSums(
      sweep(log(pi_mat), 2, obs_ye, "*") +
        sweep(log(1 - pi_mat), 2, 1 - obs_ye, "*")
    )
    w <- exp(lp01 + ll) * db0 * db1 * dlam
    s_w <- sum(w)
    w_total <- w_total + s_w
    m_b0 <- m_b0 + b0 * s_w
    m_b1 <- m_b1 + b1 * s_w
    m_lam <- m_lam + sum(lam_grid * w)
    expit_p <- plogis(b0 + b1 * z_pend)
    for (k in seq_along(z_pend)) {
      m_pred[k] <- m_pred[k] + sum(lam_grid * expit_p[k] * w)
    }
  }
}

cat(sprintf("std_mean=%.17g std_scale=%.17g\n", std_mean, std_scale))
cat(sprintf("E[beta0|D]=%.12f\n", m_b0 / w_total))
cat(sprintf("E[beta1|D]=%.12f\n", m_b1 / w_total))
cat(sprintf("E[lambda|D]=%.12f\n", m_lam / w_total))
cat(sprintf("E[pi_E(2.5)|D]=%.12f\n", m_pred[1] / w_total))
cat(sprintf("E[pi_E(6.5)|D]=%.12f\n", m_pred[2] / w_total))
