"""
Visualisation du champ électrostatique créé par un fil sinusoïdal uniformément chargé.

Fil  C : y = A sin(x), x in [-2 pi, 2 pi], densité linéique lambda > 0 uniforme.
Unités arbitraires : 1 / (4 pi eps_0) = 1, lambda = 1.

Champ calculé par somme de Riemann (règle du point milieu) sur n segments de C :
    E(M) ~ sum_k lambda * dl_k * (M - P_k) / ||M - P_k||_2^3,
P_k milieu et dl_k longueur du k-ième segment.

Sorties (static/images/PWS/) :
    lignes_de_champ.png      lignes de champ, couleur = ||E||_2 (échelle log)
    composantes_Ex_Ey.png    cartes de E_x et E_y (échelle log symétrique)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm, SymLogNorm, LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "static" / "images" / "PWS"

# --- Style du site -----------------------------------------------------------
font_path = ROOT / "static" / "fonts" / "NewCM10-Regular.otf"
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams["mathtext.fontset"] = "cm"
BG, C_WIRE, INK = "#f9f9f9", "#c0392b", "#222222"
plt.rcParams.update({"axes.edgecolor": "#bbbbbb", "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.labelcolor": INK})

# Séquentielle (une teinte, clair -> foncé) pour la norme
CMAP_NORM = LinearSegmentedColormap.from_list("bleus", ["#b9d2f3", "#1e6bd6", "#0b2550"])
# Divergente (bleu <- gris neutre -> rouge) pour les composantes signées
CMAP_DIV = LinearSegmentedColormap.from_list("div", ["#123f8a", "#1e6bd6", "#9fc0ea", "#eeeeee",
                                                     "#efaba3", "#c0392b", "#7a1d14"])
CMAP_DIV.set_bad("#ffffff")

# --- Géométrie et champ ------------------------------------------------------
A, X0, X1 = 1.2, -2 * np.pi, 2 * np.pi
LAMBDA, K = 1.0, 1.0
XLIM, YLIM = (-7.0, 7.0), (-3.5, 3.5)
N_SEG = 4000

xs = np.linspace(X0, X1, N_SEG + 1)
ys = A * np.sin(xs)
Pk = np.stack([(xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2], axis=1)   # milieux
dl = np.hypot(np.diff(xs), np.diff(ys))                                    # longueurs

def field(X, Y, chunk=1500):
    """E_x, E_y et distance au fil, aux points (X, Y) (tableaux de même forme)."""
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    Ex = np.empty(len(pts)); Ey = np.empty(len(pts)); dmin = np.empty(len(pts))
    w = K * LAMBDA * dl
    for i in range(0, len(pts), chunk):
        d = pts[i:i + chunk, None, :] - Pk[None, :, :]          # (c, n, 2) = M - P_k
        r2 = (d ** 2).sum(-1)
        c = w / (r2 * np.sqrt(r2))
        Ex[i:i + chunk] = (c * d[..., 0]).sum(1)
        Ey[i:i + chunk] = (c * d[..., 1]).sum(1)
        dmin[i:i + chunk] = np.sqrt(r2.min(1))
    sh = X.shape
    return Ex.reshape(sh), Ey.reshape(sh), dmin.reshape(sh)

def draw_wire(ax, lw=2.2):
    xx = np.linspace(X0, X1, 1000)
    ax.plot(xx, A * np.sin(xx), color=C_WIRE, lw=lw, solid_capstyle="round", zorder=5)

def style_ax(ax):
    ax.set_facecolor(BG)
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect("equal")
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$", rotation=0, labelpad=10)
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)

# =============================================================================
# Figure A : lignes de champ
# =============================================================================
gx = np.linspace(*XLIM, 420); gy = np.linspace(*YLIM, 210)
GX, GY = np.meshgrid(gx, gy)
Ex, Ey, _ = field(GX, GY)
En = np.hypot(Ex, Ey)

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
fig.patch.set_facecolor(BG)
style_ax(ax)
# Lignes de champ espacées régulièrement (placement automatique de matplotlib) ;
# couleur = norme du champ, échelle log
norm = LogNorm(vmin=0.3, vmax=10)
strm = ax.streamplot(gx, gy, Ex, Ey, color=np.clip(En, norm.vmin, norm.vmax), cmap=CMAP_NORM,
                     norm=norm, density=(2.2, 1.3), linewidth=1.0, arrowsize=0.9,
                     minlength=0.15, zorder=3)
draw_wire(ax)
ax.text(X1 + 0.15, A * np.sin(X1) + 0.25, r"$\mathcal{C}$", color=C_WIRE, fontsize=16, zorder=6)
cb = fig.colorbar(strm.lines, ax=ax, fraction=0.025, pad=0.02)
cb.set_label(r"$\Vert \vec{E}(M) \Vert_2$", fontsize=13)
cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "lignes_de_champ.png", facecolor=BG)
plt.close(fig)
print("écrit : lignes_de_champ.png")

import sys
if "--only-a" in sys.argv: sys.exit()
# =============================================================================
# Figure B : composantes E_x et E_y
# =============================================================================
hx = np.linspace(*XLIM, 700); hy = np.linspace(*YLIM, 350)
HX, HY = np.meshgrid(hx, hy)
Hx, Hy, D = field(HX, HY)
mask = D < 0.06                                 # le champ diverge sur C : on masque son voisinage
Hx = np.ma.array(Hx, mask=mask); Hy = np.ma.array(Hy, mask=mask)

VMAX = 10.0
snorm = SymLogNorm(linthresh=0.1, linscale=0.6, vmin=-VMAX, vmax=VMAX, base=10)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), dpi=150, sharey=True)
fig.patch.set_facecolor(BG)
for ax, comp, name in zip(axes, (Hx, Hy), (r"$E_x(M)$", r"$E_y(M)$")):
    style_ax(ax)
    im = ax.pcolormesh(hx, hy, np.clip(comp, -VMAX, VMAX), cmap=CMAP_DIV, norm=snorm,
                       shading="auto", rasterized=True, zorder=1)
    draw_wire(ax, lw=1.4)
    ax.set_title(name, fontsize=15, pad=8)
axes[1].set_ylabel("")
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_ticks([-10, -1, -0.1, 0, 0.1, 1, 10])
cb.set_ticklabels([r"$-10$", r"$-1$", r"$-0.1$", r"$0$", r"$0.1$", r"$1$", r"$10$"])
cb.outline.set_visible(False)
fig.savefig(OUT_DIR / "composantes_Ex_Ey.png", facecolor=BG, bbox_inches="tight")
plt.close(fig)
print("écrit : composantes_Ex_Ey.png")
