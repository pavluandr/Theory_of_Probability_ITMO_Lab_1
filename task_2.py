import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------------
# Параметры эксперимента
# ----------------------------------------------------------------------
LAM = 0.2                      # параметр базового показательного распределения
N_VALUES = [1, 2, 5, 10, 50, 200]   # размеры сумм n
K = 2000                       # число независимых сумм для каждого n
ALPHA = 0.05                   # уровень значимости
RNG_SEED = 2006

E_X = 1.0 / LAM                # математическое ожидание Exp(lambda)
D_X = 1.0 / LAM ** 2           # дисперсия Exp(lambda)

rng = np.random.default_rng(RNG_SEED)


def exponential_sample(size, lam=LAM):
    """Выборка из Exp(lambda) методом обратной функции: X = -ln(U)/lambda."""
    u = rng.random(size)
    return -np.log(u) / lam


def chi2_normal_test(z):
    """
    Критерий хи-квадрат для гипотезы H0: Z ~ N(0, 1).
    Границы интервалов группировки выбираются как квантили N(0, 1),
    чтобы все интервалы были равновероятными (по 1/m).
    """
    m = 12                                   # число интервалов
    probs = np.full(m, 1.0 / m)
    edges = stats.norm.ppf(np.linspace(0.0, 1.0, m + 1))
    edges[0], edges[-1] = -np.inf, np.inf

    observed, _ = np.histogram(z, bins=edges)
    expected = probs * len(z)
    chi2_stat = np.sum((observed - expected) ** 2 / expected)
    dof = m - 1                              # параметры не оценивались
    p_value = 1.0 - stats.chi2.cdf(chi2_stat, dof)
    return chi2_stat, dof, p_value


results = []

for n in N_VALUES:
    # K независимых сумм по n слагаемых каждая
    sums = np.zeros(K)
    for _ in range(n):
        sums += exponential_sample(K)

    # центрирование и нормировка
    z = (sums - n * E_X) / np.sqrt(n * D_X)

    # критерий хи-квадрат
    chi2_stat, dof, p_chi2 = chi2_normal_test(z)

    # критерий Колмогорова–Смирнова (проверка против N(0, 1))
    ks_stat, p_ks = stats.kstest(z, "norm")

    results.append((n, z.mean(), z.std(ddof=1), stats.skew(z),
                    chi2_stat, p_chi2, ks_stat, p_ks))

    print(f"n = {n:3d} | mean = {z.mean():+.4f} | std = {z.std(ddof=1):.4f} | "
          f"skew = {stats.skew(z):+.4f} | chi2 = {chi2_stat:6.2f} (p = {p_chi2:.4f}) | "
          f"KS D = {ks_stat:.4f} (p = {p_ks:.4f})")

# ----------------------------------------------------------------------
# Гистограммы и теоретическая плотность N(0, 1)
# ----------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
axes = axes.ravel()
x_grid = np.linspace(-4.5, 4.5, 400)
pdf = stats.norm.pdf(x_grid)

for ax, n in zip(axes, N_VALUES):
    sums = np.zeros(K)
    for _ in range(n):
        sums += exponential_sample(K)
    z = (sums - n * E_X) / np.sqrt(n * D_X)

    ax.hist(z, bins=40, density=True, range=(-4.5, 4.5),
            color="#9ecae1", edgecolor="#4a7fa5", linewidth=0.6,
            label="гистограмма $Z_n$")
    ax.plot(x_grid, pdf, color="#b2182b", lw=2.0, label="плотность $N(0,1)$")
    ax.set_title(f"$n = {n}$", fontsize=12)
    ax.set_xlim(-4.5, 4.5)
    ax.set_xlabel("$z$", fontsize=10)
    ax.set_ylabel("плотность", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig("ris_2_1_gistogrammy.png", dpi=200)
plt.close()

# ----------------------------------------------------------------------
# Дополнительный рисунок: зависимость p-value от n и сходимость среднего
# ----------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(N_VALUES, [r[5] for r in results], "o-", color="#2166ac",
         lw=2, label="p-value хи-квадрат")
ax1.plot(N_VALUES, [r[7] for r in results], "s--", color="#33a02c",
         lw=2, label="p-value Колмогорова–Смирнова")
ax1.axhline(ALPHA, color="#b2182b", ls=":", lw=1.5, label=r"$\alpha = 0.05$")
ax1.set_xscale("log")
ax1.set_xlabel("$n$", fontsize=11)
ax1.set_ylabel("p-value", fontsize=11)
ax1.set_title("Согласие с нормальным законом", fontsize=12)
ax1.grid(alpha=0.25, which="both")
ax1.legend(fontsize=9)

n_big = 3000
traj = np.cumsum(exponential_sample(n_big))
avg = traj / np.arange(1, n_big + 1)
ax2.plot(avg, color="#2166ac", lw=1.5, label=r"$\bar X_n$")
ax2.axhline(E_X, color="#b2182b", ls="--", lw=1.5, label=r"$\mathbb{E}[X] = 5$")
ax2.set_xlabel("$n$", fontsize=11)
ax2.set_ylabel("выборочное среднее", fontsize=11)
ax2.set_title("Сходимость выборочного среднего", fontsize=12)
ax2.grid(alpha=0.25)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("ris_2_2_pvalue.png", dpi=200)
plt.close()
