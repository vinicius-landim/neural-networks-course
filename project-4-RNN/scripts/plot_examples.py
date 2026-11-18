"""Gera figs/exemplos_janelas.png: uma janela representativa de cada classe."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

npz_path, out_path = sys.argv[1], sys.argv[2]
d = np.load(npz_path, allow_pickle=False)
X = d["X_test"] * d["std"] + d["mean"]          # desfaz a normalização -> unidades originais
y = d["y_test"]
names = ["WALKING", "W_UPSTAIRS", "W_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]

# Janela mais próxima da mediana da classe (orientação, movimento, rotação)
ta = X[:, :, 6:9].mean(1)
ba = np.linalg.norm(X[:, :, 0:3], axis=2).std(1)
bg = np.linalg.norm(X[:, :, 3:6], axis=2).mean(1)
F = np.c_[ta, ba, bg]
idx = []
for c in range(6):
    ii = np.where(y == c)[0]
    z = (F[ii] - np.median(F[ii], 0)) / F[ii].std(0)
    idx.append(ii[np.argmin((z ** 2).sum(1))])

t = np.arange(128) / 50.0
colors = {"x": "tab:blue", "y": "tab:orange", "z": "tab:green"}
fig, axes = plt.subplots(3, 6, figsize=(16, 7.4), sharex=True, sharey="row")
for c, i in enumerate(idx):
    for k, ax_name in enumerate("xyz"):
        axes[0, c].plot(t, X[i, :, 6 + k], color=colors[ax_name], lw=1.6, label=ax_name)
        axes[1, c].plot(t, X[i, :, k], color=colors[ax_name], lw=1.2, label=ax_name)
        axes[2, c].plot(t, X[i, :, 3 + k], color=colors[ax_name], lw=1.2, label=ax_name)
    axes[0, c].set_title(names[c], fontsize=11)
    axes[2, c].set_xlabel("Tempo (s)")
    for r in range(3):
        axes[r, c].grid(alpha=0.3)
axes[0, 0].set_ylabel("total_acc ($g$)\norientação")
axes[1, 0].set_ylabel("body_acc ($g$)\nmovimento")
axes[2, 0].set_ylabel("body_gyro (rad/s)\nrotação")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, [f"eixo {s}" for s in l], loc="upper center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(out_path, dpi=300)
print("salvo em", out_path, "| janelas:", idx)