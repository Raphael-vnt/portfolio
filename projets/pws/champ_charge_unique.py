"""
GIF : champ électrostatique créé par une charge ponctuelle q_1 > 0 placée en P,
évalué en un point M qui parcourt une spirale dans R^2.

Unités arbitraires : on pose q_1 / (4 pi eps_0) = 1, donc
    E(M) = PM / ||PM||_2^3,   ||E(M)||_2 = 1 / ||PM||_2^2.
La longueur de la flèche dessinée en M est proportionnelle à ||E(M)||_2.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "static" / "images" / "PWS" / "champ_charge_unique.gif"

# --- Police du site (New Computer Modern) ---------------------------------
font_path = ROOT / "static" / "fonts" / "NewCM10-Regular.otf"
if font_path.exists():
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
plt.rcParams["mathtext.fontset"] = "cm"

BG = "#f9f9f9"
C_CHARGE = "#c0392b"
C_FIELD = "#1e6bd6"
C_GREY = "#9a9a9a"

# --- Paramètres --------------------------------------------------------------
N_FRAMES = 300
FPS = 18
R_MIN, R_MAX = 0.9, 2.0      # rayon min / max de la spirale
N_TURNS = 3                  # nombre de tours sur une boucle complète
L_MAX = 1.0                  # longueur de flèche à r = R_MIN
K = L_MAX * R_MIN**2         # longueur = K / r^2  (proportionnelle à ||E||)
LIM = 2.7

def M_of(t):
    """Position de M au temps t in [0,1) : spirale qui s'élargit puis se resserre."""
    s = (1 - np.cos(2 * np.pi * t)) / 2           # 0 -> 1 -> 0
    r = R_MIN + (R_MAX - R_MIN) * s
    th = 2 * np.pi * N_TURNS * t
    return r * np.cos(th), r * np.sin(th)

# --- Figure ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6), dpi=100)
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM)
ax.set_aspect("equal")
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks([]); ax.set_yticks([])
ax.axhline(0, color="#cccccc", lw=0.8, zorder=0)
ax.axvline(0, color="#cccccc", lw=0.8, zorder=0)

# Champ de directions u en arrière-plan (normalisé)
g = np.linspace(-LIM + 0.25, LIM - 0.25, 13)
X, Y = np.meshgrid(g, g)
R = np.hypot(X, Y)
mask = R > 0.45
X, Y, R = X[mask], Y[mask], R[mask]
ax.quiver(X, Y, X / R, Y / R, color="#dde2ea", scale=34, width=0.003, zorder=1)

# Trajectoire complète de M
tt = np.linspace(0, 1, 800)
px, py = M_of(tt)
ax.plot(px, py, ls=(0, (2, 3)), color=C_GREY, lw=0.8, alpha=0.7, zorder=2)

# Charge q_1 en O
ax.scatter([0], [0], s=420, color=C_CHARGE, zorder=6, edgecolor="white", lw=1.5)
ax.text(0, 0, "+", color="white", ha="center", va="center",
        fontsize=17, fontweight="bold", zorder=7)
ax.text(-0.2, -0.38, r"$P$", fontsize=14, ha="right", zorder=7)
ax.text(-0.3, 0.3, r"$q_1$", ha="right", fontsize=15, color=C_CHARGE, zorder=7)

# Éléments animés
om_line, = ax.plot([], [], ls="--", color="#555555", lw=1.0, zorder=3)
E_arrow = ax.quiver([0], [0], [0], [0], color=C_FIELD, angles="xy",
                    scale_units="xy", scale=1, width=0.008,
                    headwidth=4, headlength=5, headaxislength=4.5, zorder=5)
# Légende : flèche bleue = E(M)
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyArrow
class HandlerArrow(HandlerPatch):
    def create_artists(self, legend, orig, xd, yd, w, h, fs, trans):
        a = FancyArrow(0, h / 2, w, 0, width=h * 0.18, head_width=h * 0.7,
                       head_length=h * 0.7, length_includes_head=True,
                       color=C_FIELD, transform=trans)
        return [a]
E_handle = FancyArrow(0, 0, 1, 0, color=C_FIELD)
ax.legend([E_handle], [r"$\vec{E}(M)$"], handler_map={FancyArrow: HandlerArrow()},
          loc="upper right", fontsize=13, frameon=True, facecolor="white",
          edgecolor="#dddddd", handlelength=2.2)
M_pt = ax.scatter([], [], s=40, color="#222222", zorder=6)
M_label = ax.text(0, 0, r"$M$", fontsize=14, zorder=6)

info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
               fontsize=12, color="#222222",
               bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#dddddd"))
ax.text(0.98, 0.02, r"unités arbitraires : $\dfrac{q_1}{4\pi\varepsilon_0} = 1$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color="#666666")

def update(i):
    t = i / N_FRAMES
    mx, my = M_of(t)
    r = np.hypot(mx, my)
    ux, uy = mx / r, my / r
    L = K / r**2

    om_line.set_data([0, mx], [0, my])
    E_arrow.set_offsets([[mx, my]])
    E_arrow.set_UVC([L * ux], [L * uy])
    ex, ey = mx + L * ux, my + L * uy
    M_pt.set_offsets([[mx, my]])
    M_label.set_position((mx - 0.28 * uy - 0.1, my + 0.28 * ux - 0.1))
    info.set_text(
        rf"$\Vert \overrightarrow{{PM}} \Vert_2 = {r:.2f}$" "\n"
        rf"$\Vert \vec{{E}}(M) \Vert_2 = {1 / r**2:.3f}$"
    )
    return om_line, E_arrow, M_pt, M_label, info

anim = FuncAnimation(fig, update, frames=N_FRAMES, blit=False)
plt.tight_layout(pad=0.3)
OUT.parent.mkdir(parents=True, exist_ok=True)
anim.save(OUT, writer=PillowWriter(fps=FPS))
print("GIF écrit :", OUT)
