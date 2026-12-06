# Jacob Kurtz

import matplotlib.pyplot as plt
import numpy as np

# Base parameters (e.g., lambda = 2, mu = 3)
lam = 2.0
mu = 3.0

# Scaling factors k from 1 to 10
k = np.linspace(1, 10, 100)

# Scaled metrics
rho = np.full_like(k, lam / mu)
throughput = k * lam
E_N = rho / (1 - rho)
E_T = 1 / (k * (mu - lam))

# Plotting
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle(f'Effect of Scaling $\\lambda$ and $\\mu$ by Factor $k$ ($\\lambda={lam}, \\mu={mu}$)', fontsize=14)

# a. Utilization
axs[0, 0].plot(k, rho, color='blue', linewidth=2)
axs[0, 0].set_title('a. Utilization ($\\rho$)')
axs[0, 0].set_ylabel('$\\rho$')
axs[0, 0].set_ylim(0, 1)
axs[0, 0].grid(True)

# b. Throughput
axs[0, 1].plot(k, throughput, color='green', linewidth=2)
axs[0, 1].set_title('b. Throughput ($X$)')
axs[0, 1].set_ylabel('$X$')
axs[0, 1].grid(True)

# c. Mean Number in System
axs[1, 0].plot(k, E_N, color='orange', linewidth=2)
axs[1, 0].set_title('c. Mean Number in System ($E[N]$)')
axs[1, 0].set_xlabel('Scaling Factor ($k$)')
axs[1, 0].set_ylabel('$E[N]$')
axs[1, 0].set_ylim(0, max(E_N) * 1.5)
axs[1, 0].grid(True)

# d. Mean Time in System
axs[1, 1].plot(k, E_T, color='red', linewidth=2)
axs[1, 1].set_title('d. Mean Time in System ($E[T]$)')
axs[1, 1].set_xlabel('Scaling Factor ($k$)')
axs[1, 1].set_ylabel('$E[T]$')
axs[1, 1].grid(True)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()