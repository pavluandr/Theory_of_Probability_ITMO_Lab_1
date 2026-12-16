import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------------
# Параметры модели и эксперимента
# ----------------------------------------------------------------------
S0 = 100.0        # начальная цена
MU = 0.1          # коэффициент дрейфа
SIGMA = 0.3       # волатильность
T = 1.0           # горизонт (год)
M = 252           # число шагов (торговых дней в году)
N = 5000          # число траекторий для статистики
N_SHOW = 10       # число траекторий на рисунке
SEED = 2006

rng = np.random.default_rng(SEED)


def simulate(n_paths, n_steps=M, mu=MU, sigma=SIGMA, s0=S0, T=T):
    """Траектории ГБД по точной формуле"""
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_incr = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate(
        [np.zeros((n_paths, 1)), np.cumsum(log_incr, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


def theory_mean(t, mu=MU, s0=S0):
    return s0 * np.exp(mu * t)


def theory_var(t, mu=MU, sigma=SIGMA, s0=S0):
    return s0 ** 2 * np.exp(2 * mu * t) * (np.exp(sigma ** 2 * t) - 1)


def theory_prob_above(k, t=T, mu=MU, sigma=SIGMA, s0=S0):
    """P(S_t > K) для логнормального S_t."""
    d = (np.log(k / s0) - (mu - 0.5 * sigma ** 2) * t) / (sigma * np.sqrt(t))
    return 1.0 - stats.norm.cdf(d)


# ----------------------------------------------------------------------
# Генерация
# ----------------------------------------------------------------------
paths = simulate(N)                       # (N, M+1)
t_grid = np.linspace(0.0, T, M + 1)
S_T = paths[:, -1]

# ----------------------------------------------------------------------
# Моменты и вероятности
# ----------------------------------------------------------------------
m_emp, m_th = S_T.mean(), theory_mean(T)
v_emp, v_th = S_T.var(ddof=1), theory_var(T)
sd_emp = S_T.std(ddof=1)
se_mean = sd_emp / np.sqrt(N)             # стандартная ошибка среднего

q_emp = np.percentile(S_T, [5, 50, 95])
q_th = [S0 * np.exp((MU - 0.5 * SIGMA ** 2) * T + SIGMA * np.sqrt(T) * stats.norm.ppf(p))
        for p in (0.05, 0.5, 0.95)]

rows_prob = []
for K in (120.0, 150.0, 200.0):
    p_emp = np.mean(S_T > K)
    p_th = theory_prob_above(K)
    se = np.sqrt(p_th * (1 - p_th) / N)
    rows_prob.append((K, p_emp, p_th, se))

# логнормальность: ln S_T ~ N((mu - sigma^2/2)T, sigma^2 T)
logS = np.log(S_T)
ks_stat, ks_p = stats.kstest(
    logS, "norm",
    args=(np.log(S0) + (MU - 0.5 * SIGMA ** 2) * T, SIGMA * np.sqrt(T)))

# мартингальность: при mu = 0 среднее не зависит от t
paths_m = simulate(N, mu=0.0)
mean_t_m = paths_m.mean(axis=0)

# среднее и медиана по времени для основной модели
mean_t = paths.mean(axis=0)
median_t = np.median(paths, axis=0)

print(f"S_T: среднее {m_emp:.2f} (теория {m_th:.2f}), "
      f"ст. отклонение {sd_emp:.2f} (теория {np.sqrt(v_th):.2f})")
print(f"стандартная ошибка среднего: {se_mean:.2f}")
for K, p_emp, p_th, se in rows_prob:
    print(f"P(S_T > {K:.0f}) = {p_emp:.4f}, теория {p_th:.4f}, ст. ошибка {se:.4f}")
print(f"KS для ln S_T: D = {ks_stat:.4f}, p = {ks_p:.4f}")

# ----------------------------------------------------------------------
# Рисунок 1 — траектории
# ----------------------------------------------------------------------
show = paths[:N_SHOW]
fig, ax = plt.subplots(figsize=(9.5, 5.0))
for i in range(N_SHOW):
    ax.plot(t_grid, show[i], lw=1.0, alpha=0.9)
ax.plot(t_grid, theory_mean(t_grid), "k--", lw=2.2,
        label=r"$\mathbb{E}[S_t]=S_0e^{\mu t}$")
ax.plot(t_grid, S0 * np.exp((MU - 0.5 * SIGMA ** 2) * t_grid), color="#b2182b",
        lw=2.0, label=r"медиана $S_0e^{(\mu-\sigma^2/2)t}$")
ax.set_xlabel("время $t$, годы")
ax.set_ylabel("$S_t$")
ax.set_title("Реализации геометрического броуновского движения")
ax.grid(alpha=0.25)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("ris_3_1_trajectories.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# Рисунок 2 — среднее и медиана против теории
# ----------------------------------------------------------------------
se_t = paths.std(axis=0, ddof=1) / np.sqrt(N)      # ст. ошибка среднего в момент t
th_mean_t = theory_mean(t_grid)
th_med_t = S0 * np.exp((MU - 0.5 * SIGMA ** 2) * t_grid)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

ax1.plot(t_grid, mean_t, color="#2166ac", lw=1.8, label="среднее по ансамблю")
ax1.fill_between(t_grid, mean_t - 2 * se_t, mean_t + 2 * se_t,
                 color="#2166ac", alpha=0.25, label="доверительная полоса $\\pm 2$ ст. ош.")
ax1.plot(t_grid, th_mean_t, "k--", lw=1.6, label=r"$S_0e^{\mu t}$ (теория)")
ax1.set_xlabel("$t$")
ax1.set_ylabel("среднее $S_t$")
ax1.set_title("Среднее значение процесса")
ax1.grid(alpha=0.25)
ax1.legend(fontsize=8)

ax2.axhline(0, color="grey", lw=1)
ax2.plot(t_grid, (mean_t / th_mean_t - 1) * 100, color="#2166ac", lw=1.6,
         label="среднее")
ax2.plot(t_grid, (median_t / th_med_t - 1) * 100, color="#33a02c", lw=1.6,
         label="медиана")
ax2.set_xlabel("$t$")
ax2.set_ylabel("отклонение от теории, %")
ax2.set_title("Относительное отклонение от аналитики")
ax2.grid(alpha=0.25)
ax2.legend(fontsize=8)

plt.tight_layout()
plt.savefig("ris_3_2_mean.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# Рисунок 3 — распределение S_T и Q-Q график
# ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

ax1.hist(S_T, bins=60, density=True, color="#9ecae1", edgecolor="#4a7fa5",
         linewidth=0.5, label="гистограмма $S_T$")
grid = np.linspace(S_T.min(), S_T.max(), 600)
pdf = stats.lognorm.pdf(grid, s=SIGMA * np.sqrt(T), scale=S0 * np.exp((MU - 0.5 * SIGMA ** 2) * T))
ax1.plot(grid, pdf, color="#b2182b", lw=2, label="логнормальная плотность")
ax1.set_xlabel("$S_T$")
ax1.set_ylabel("плотность")
ax1.set_title("Распределение $S_T$ при $T=1$")
ax1.grid(alpha=0.25)
ax1.legend(fontsize=9)

stats.probplot(logS, dist="norm", plot=ax2)
ax2.set_title("Q-Q график для $\\ln S_T$")
ax2.set_xlabel("теоретические квантили $N(0,1)$")
ax2.set_ylabel("выборочные квантили $\\ln S_T$")
ax2.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("ris_3_3_distribution.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# Рисунок 4 — мартингальность при mu = 0
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(t_grid, mean_t_m, color="#2166ac", lw=1.8, label=r"среднее при $\mu=0$")
ax.axhline(S0, color="#b2182b", ls="--", lw=1.6, label=r"$S_0=100$")
ax.set_xlabel("$t$")
ax.set_ylabel("среднее $S_t$")
ax.set_title(r"Проверка мартингальности: $\mathbb{E}[S_t]=S_0$ при $\mu=0$")
ax.grid(alpha=0.25)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("ris_3_4_martingale.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# Таблицы в том же виде, что и в отчёте
# ----------------------------------------------------------------------
print("\nТаблица 1 — Характеристики S_T (K = %d, seed = %d)" % (N, SEED))
head1 = (f"{'показатель':<22} | {'модель':>10} | {'теория':>10} | "
         f"{'ст. ошибка':>11}")
print(head1)
print("-" * len(head1))
print(f"{'среднее E[S_T]':<22} | {m_emp:>10.3f} | {m_th:>10.3f} | {se_mean:>11.3f}")
print(f"{'ст. отклонение':<22} | {sd_emp:>10.3f} | {np.sqrt(v_th):>10.3f} | {'—':>11}")
print(f"{'дисперсия':<22} | {v_emp:>10.1f} | {v_th:>10.1f} | {'—':>11}")
for name, qe, qt in zip(["квантиль 5%", "медиана", "квантиль 95%"], q_emp, q_th):
    print(f"{name:<22} | {qe:>10.3f} | {qt:>10.3f} | {'—':>11}")

print("\nТаблица 2 — Вероятности P(S_T > K)")
head2 = f"{'K':>6} | {'модель':>8} | {'теория':>8} | {'ст. ошибка':>10}"
print(head2)
print("-" * len(head2))
for K, p_emp, p_th, se in rows_prob:
    print(f"{K:>6.0f} | {p_emp:>8.4f} | {p_th:>8.4f} | {se:>10.4f}")

print(f"\nКритерий Колмогорова–Смирнова для ln S_T: D = {ks_stat:.4f}, p = {ks_p:.4f}")
print(f"Максимальное отклонение среднего от S0 при mu = 0: "
      f"{np.max(np.abs(mean_t_m - S0)):.3f}")

# ----------------------------------------------------------------------
# Числовые результаты (используются в отчёте)
# ----------------------------------------------------------------------
out = {
    "S0": S0, "mu": MU, "sigma": SIGMA, "T": T, "M": M, "N": N,
    "seed": SEED,
    "mean_emp": float(m_emp), "mean_th": float(m_th), "se_mean": float(se_mean),
    "sd_emp": float(sd_emp), "sd_th": float(np.sqrt(v_th)),
    "var_emp": float(v_emp), "var_th": float(v_th),
    "q_emp": [float(x) for x in q_emp], "q_th": [float(x) for x in q_th],
    "probs": [{"K": k, "emp": float(pe), "th": float(pt), "se": float(s)}
              for k, pe, pt, s in rows_prob],
    "ks_stat": float(ks_stat), "ks_p": float(ks_p),
    "mart_max_dev": float(np.max(np.abs(mean_t_m - S0))),
}
with open("results_3.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

print("\nГотово: рисунки и results_3.json сохранены.")
