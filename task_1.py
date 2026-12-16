import numpy as np
import matplotlib.pyplot as plt

# Параметры равномерного распределения U(a,b)
a = 0.0
b = 10.0
np.random.seed(2006)

E_th = (a + b) / 2
sigma_th = (b - a) / np.sqrt(12)

def gen_uniform(n):
    U = np.random.uniform(0.0, 1.0, n)
    return a + (b - a) * U

# ========== Часть 1: генерация выборки, среднее и дисперсия ==========
N = 10000
sample = gen_uniform(N)

print("Первые 10 значений выборки:")
print(sample[:10])
print("\nОбъём выборки:", len(sample))
print("Выборочное среднее:", sample.mean())
print("Выборочная дисперсия:", sample.var())

# ========== Часть 2: гистограмма + теоретическая плотность ==========
x = np.linspace(a, b, 500)
f = np.full_like(x, 1.0 / (b - a))

plt.figure(figsize=(8, 5))
plt.hist(sample, bins=50, density=True, alpha=0.6,
         color='steelblue', edgecolor='black', label='Выборка')
plt.plot(x, f, 'r-', linewidth=2, label='Теоретическая плотность 1/10')
plt.xlabel('x')
plt.ylabel('Плотность')
plt.title('Гистограмма выборки U(0,10), N=10000')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('hist.png', dpi=150)
plt.show()

# ========== Часть 3: ЗБЧ, графики сходимости ==========
M = 200
N_lln = 500
means = np.array([gen_uniform(N_lln).mean() for _ in range(M)])

# График Xbar по номеру эксперимента
plt.figure(figsize=(8, 5))
plt.plot(range(1, M + 1), means, 'o-', markersize=4, alpha=0.7,
         label=r'$\bar X_N$')
plt.axhline(E_th, color='red', linewidth=2, label='E[X] = 5')
plt.xlabel('Номер эксперимента')
plt.ylabel(r'$\bar X_N$')
plt.title(f'Проверка ЗБЧ: M={M}, N={N_lln}')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('lln.png', dpi=150)
plt.show()

# Последовательное накопление среднего
long = gen_uniform(50000)
running = np.cumsum(long) / np.arange(1, len(long) + 1)

plt.figure(figsize=(8, 5))
plt.plot(running, linewidth=0.8, label=r'$\bar X_n$')
plt.axhline(E_th, color='red', linewidth=2, label='E[X] = 5')
plt.xlabel('N')
plt.ylabel(r'$\bar X_n$')
plt.title('Выборочное среднее при последовательном увеличении N')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('running.png', dpi=150)
plt.show()

# Скорость сходимости
Ns = np.array([10, 30, 100, 300, 1000, 3000, 10000, 30000])
K = 300
stds = np.array([np.std([gen_uniform(n).mean() for _ in range(K)])
                 for n in Ns])

plt.figure(figsize=(8, 5))
plt.loglog(Ns, stds, 'o-', label=r'эксп. std($\bar X_N$)')
plt.loglog(Ns, sigma_th / np.sqrt(Ns), 'r--', linewidth=2,
           label=r'теория $\sigma/\sqrt{N}$')
plt.xlabel('N (лог. шкала)')
plt.ylabel(r'std($\bar X_N$)')
plt.title('Скорость сходимости выборочного среднего')
plt.legend()
plt.grid(which='both', alpha=0.3)
plt.tight_layout()
plt.savefig('rate.png', dpi=150)
plt.show()

# Итоговые числовые выводы
print(f"\nСреднее по M экспериментам: {means.mean():.4f}  (теория {E_th})")
print(f"std выборочных средних:    {means.std():.4f}  "
      f"(теория {sigma_th/np.sqrt(N_lln):.4f})")
slope = np.polyfit(np.log(Ns), np.log(stds), 1)[0]
print(f"Наклон log-log: {slope:.3f}  (теория -0.500)")
