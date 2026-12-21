"""Publication figure generation script (Fig1-Fig6) for JISA.

Combines high-contrast editorial styling (oxford navy, dark slate, steel teal,
focal terracotta, crisp bold typography, mathtext italics, numbered badge cards,
and solid precision bars/whiskers) with 100% exact coordinates computed directly
from CSV outputs. Exports true vector PDF and 600 DPI lossless PNG.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Publication color palette (high-contrast editorial publication palette)
INK = '#111827'         # Crisp near-black for titles, axes, labels
SUB_INK = '#334155'     # Secondary descriptive text
SLATE = '#4A5868'       # Solid neutral bars / baseline markers
LIGHT_SLATE = '#94A3B8' # Muted earliest-k baseline
GRID = '#E5E9F0'        # Clean subtle gridlines
STRIPE = '#F4F7FA'      # Whisper neutral alternating band
CARD_BG = '#F7F9FB'     # Subtle cool white card fill
CARD_EDGE = '#64748B'   # Crisp card border
BADGE_BG = '#DCE5F0'    # Step-badge circular fill
NAVY = '#1D3E8A'        # Primary oxford navy (focal bar / Upfront / GUIDE secondary)
STEEL = '#4F8CA3'       # Steel blue-teal (Forecast highlight bar)
TEAL = '#1B7A72'        # Deep emerald-teal (Forecast / GUIDE primary)
ACCENT = '#C44B23'      # Vivid terracotta (Cumulative quota / Staged / focal point)
OCHRE = '#B07026'       # Warm ochre (external NAD-CD boundary)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 8.8,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.85,
    'axes.edgecolor': '#334155',
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.labelsize': 9.0,
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.labelsize': 8.4,
    'ytick.labelsize': 8.5,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'axes.titleweight': 'bold',
    'axes.titlesize': 10.0,
    'axes.axisbelow': True,
    'legend.frameon': False,
    'legend.fontsize': 8.1,
})


def save(fig, n):
    Path('figures').mkdir(exist_ok=True)
    fig.savefig(f'figures/Fig{n}.pdf', bbox_inches='tight', pad_inches=0.07)
    fig.savefig(f'figures/Fig{n}.png', dpi=600, bbox_inches='tight', pad_inches=0.07)
    plt.close(fig)


def A(key):
    return pd.read_csv(f'results/A/{key}.csv')


def B(key):
    return pd.read_csv(f'results/B/{key}.csv')


def panel_hdr(ax, letter, title, y=1.05, dx=0.065):
    ax.text(0.0, y, letter, transform=ax.transAxes, fontsize=11.0, fontweight='bold',
            color=INK, va='bottom', ha='left')
    ax.text(dx, y, title, transform=ax.transAxes, fontsize=9.8, fontweight='bold',
            color=INK, va='bottom', ha='left')


def zero_grid(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, lw=0.65, ls='-')
    if axis == 'x':
        ax.axvline(0, color='#64748B', lw=1.0, ls='--', zorder=1)
    else:
        ax.axhline(0, color='#64748B', lw=1.0, ls='--', zorder=1)


def err_pt(ax, y, x, lo, hi, color, marker='o', ms=5.8, lw=1.7):
    ax.errorbar(
        x, y, xerr=[[x - lo], [hi - x]], fmt=marker, color=color,
        ecolor=color, elinewidth=lw, capsize=3.0, capthick=1.35,
        markersize=ms, markeredgecolor='white', markeredgewidth=0.65, zorder=4
    )


m = B('T_metrics')
p = B('T_pairs')
b = m.query('model=="early" and subset=="all"')
pm_all = B('post_metrics').set_index(['cohort', 'stage', 'policy'])

# Exact dynamic cohort counts from post_metrics.csv
N_TEST_B = int(pm_all.loc[('T', 'fixed', 'P'), 'orgs'])
N_HELDOUT = int(pm_all.loc[('V1', 'fixed', 'P'), 'orgs'])
N_TEST_A = int(pm_all.loc[('V2', 'fixed', 'P'), 'orgs'])


# ==============================================================================
# FIG 1: Numbered-badge pipeline + exact controlled pool shift & review schedule
# ==============================================================================
fig = plt.figure(figsize=(7.6, 5.05))
gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.05], width_ratios=[1.05, 1.0],
                      hspace=0.44, wspace=0.30)

ax_top = fig.add_subplot(gs[0, :])
ax_top.set_xlim(0, 100)
ax_top.set_ylim(0, 39)
ax_top.axis('off')
ax_top.text(0.0, 38.0, 'a', fontsize=11.0, fontweight='bold', color=INK, va='top', ha='left')
ax_top.text(2.6, 38.0, 'Budgeted onboarding acquisition pipeline (fixed downstream classifier)',
            fontsize=9.8, fontweight='bold', color=INK, va='top', ha='left')

stages = [
    (0.8,  21.8, '1', 'Tenant backlog',   'First-row snapshots\nUnlabeled metadata to $M$'),
    (26.2, 21.8, '2', 'Title allocation', 'Proportional quotas or\nrecurrence weights'),
    (51.6, 21.8, '3', 'Exemplar choice',  'Latest unselected cases\nwithin each alert title'),
    (77.0, 21.8, '4', 'Fixed grader',     'Reveal $k$ analyst grades\nScore future queries'),
]

for x, w, num, title_s, desc in stages:
    card = FancyBboxPatch((x, 11.8), w, 17.5, boxstyle='round,pad=0.35,rounding_size=1.6',
                          facecolor=CARD_BG, edgecolor=CARD_EDGE, linewidth=1.05, zorder=2)
    ax_top.add_patch(card)
    # True geometric circular numbered step badge perched cleanly on top border
    badge = Ellipse((x + w / 2, 29.65), width=3.15, height=4.7, facecolor=BADGE_BG,
                    edgecolor=CARD_EDGE, linewidth=1.0, zorder=4)
    ax_top.add_patch(badge)
    ax_top.text(x + w / 2, 29.65, num, ha='center', va='center', fontsize=8.6,
                fontweight='bold', color=INK, zorder=5)
    ax_top.text(x + w / 2, 24.1, title_s, ha='center', va='center', fontsize=8.5,
                fontweight='bold', color=INK, zorder=4)
    ax_top.text(x + w / 2, 16.8, desc, ha='center', va='center', fontsize=7.25,
                color=SUB_INK, linespacing=1.42, zorder=4)

for x_start, x_end in [(23.2, 25.6), (48.6, 51.0), (74.0, 76.4)]:
    arr = FancyArrowPatch((x_start, 20.5), (x_end, 20.5),
                          arrowstyle='-|>,head_length=4.6,head_width=2.8',
                          color=SLATE, linewidth=1.35, zorder=5)
    ax_top.add_patch(arr)

# True dashed feedback arc from Step 4 back to Step 2 + subtle pill bar below
fb = FancyArrowPatch((87.9, 11.2), (37.1, 11.2), connectionstyle='arc3,rad=-0.11',
                     arrowstyle='-|>,head_length=4.6,head_width=2.8',
                     color=ACCENT, linewidth=1.35, linestyle='--', zorder=5)
ax_top.add_patch(fb)
pill = FancyBboxPatch((21.5, 0.7), 72.0, 4.4, boxstyle='round,pad=0.25,rounding_size=1.0',
                      facecolor='#EEF2F6', edgecolor='#D5DEE8', linewidth=0.75, zorder=2)
ax_top.add_patch(pill)
ax_top.text(57.5, 2.9, r'Staged onboarding: credit prior per-title counts $s_j$ in subsequent rounds',
            ha='center', va='center', fontsize=7.9, color=INK, style='italic', zorder=3)

# Panel b: Exact controlled pool-position shift (3 parallel rows -> Same 30 at 101-130)
ax_b = fig.add_subplot(gs[1, 0])
ax_b.set_xlim(-1, 134)
ax_b.set_xticks([1, 20, 50, 80, 100, 130])
for y, (lbl, l, r) in enumerate([('Last 20', 80, 100), ('Spread 20', 0, 0), ('First 20', 0, 20)]):
    ax_b.barh(y, 100, height=0.46, color='#ECEFF3', edgecolor='none')
    if y == 1:
        ax_b.barh(y, np.ones(20) * 1.7, left=np.arange(2, 100, 5), height=0.46, color=TEAL)
    else:
        ax_b.barh(y, r - l, left=l, height=0.46, color=NAVY if y == 0 else SLATE)
    ax_b.barh(y, 30, left=100, height=0.46, color='#F7EAE4', edgecolor='#D7A995', lw=0.75)
    ax_b.text(115, y, 'Same 30', va='center', ha='center', fontsize=7.6,
              color='#8F3315', fontweight='bold')
ax_b.axvline(100, color=INK, lw=0.95, ls=':')
ax_b.set_yticks([0, 1, 2], ['Last 20', 'Spread 20', 'First 20'])
ax_b.set_ylim(-0.55, 2.55)
ax_b.set_xlabel('Incident rank in tenant backlog')
ax_b.spines['left'].set_visible(False)
ax_b.tick_params(axis='y', length=0)
panel_hdr(ax_b, 'b', r'Controlled pool shift ($M = 100$)', y=1.06, dx=0.075)

# Panel c: Exact review schedule with double-headed query span arrows & matching legend markers
ax_c = fig.add_subplot(gs[1, 1])
bounds = [50, 75, 100, 130]
ax_c.grid(axis='y', color=GRID, lw=0.65)
for x in bounds[:-1]:
    ax_c.axvline(x, color='#CBD5E1', lw=0.85, ls=':')
ax_c.plot([50, 130], [10, 10], color=NAVY, lw=2.2, label='Upfront (10 at 50)', zorder=3)
ax_c.step(bounds, [4, 7, 10, 10], where='post', color=ACCENT, lw=2.2, ls='--',
          label='Staged (4 + 3 + 3)', zorder=4)
ax_c.scatter([50], [10], marker='s', s=42, color=NAVY, edgecolor='white', lw=0.6, zorder=5)
ax_c.scatter(bounds[:3], [4, 7, 10], marker='o', s=42, color=ACCENT, edgecolor='white', lw=0.6, zorder=5)
for i, (x1, x2, y) in enumerate(zip(bounds, bounds[1:], [4, 7, 10])):
    z = b.query('scenario=="roll" and policy=="P" and M==@x1').iloc[0]
    ax_c.annotate('', xy=(x1 + 1.0, 11.4), xytext=(x2 - 1.0, 11.4),
                  arrowprops=dict(arrowstyle='<->', color='#64748B', lw=0.8))
    ax_c.text((x1 + x2) / 2, 12.15, f'{z.queries:,} q', ha='center', va='center',
              fontsize=7.5, color=SUB_INK)
    ax_c.text(x1 + 2.5, y - 0.55 if i < 2 else y - 1.35, '+4' if i == 0 else '+3',
              color=ACCENT, fontsize=8.2, fontweight='bold', va='top')
ax_c.set_xlim(43, 133)
ax_c.set_xticks([50, 75, 100, 130])
ax_c.set_yticks([4, 7, 10])
ax_c.set_ylim(2.0, 13.1)
ax_c.set_ylabel('Cumulative labels held')
ax_c.set_xlabel('Incident rank')
leg = ax_c.legend(
    handles=[
        Line2D([], [], color=NAVY, lw=2.2, marker='s', ms=5.5, label='Upfront (10 at 50)'),
        Line2D([], [], color=ACCENT, lw=2.2, ls='--', marker='o', ms=5.5, label='Staged (4 + 3 + 3)'),
    ],
    loc='lower right', fontsize=7.6, frameon=True, facecolor='white',
    edgecolor='#CBD5E1', framealpha=0.95
)
leg.get_frame().set_linewidth(0.75)
panel_hdr(ax_c, 'c', rf'Review schedule (Test B, $n = {N_TEST_B}$)', y=1.06, dx=0.075)
save(fig, 1)


# ==============================================================================
# FIG 2: Study A Recency Gain & Coverage Shift (High-Contrast Forest + Bars)
# ==============================================================================
a_df = A('paired').query('k==10 and model in ["main","signature"] and pair=="latest-earliest"').set_index(['cohort', 'M'])
h_df = A('posthoc_bridge').pivot(index=['cohort', 'M'], columns='selection', values='hit_pct')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.05), gridspec_kw={'width_ratios': [1.38, 1.0]})
fig.subplots_adjust(wspace=0.14)
ys = [9.2, 8.2, 7.2, 5.8, 4.8, 3.8, 2.4, 0.9, 0.0]
labs = []

for ax, lims, ticks in [
    (ax1, (-2.6, 13.4), [-2, 0, 2, 4, 6, 8, 10]),
    (ax2, (-3.4, 25.5), [0, 5, 10, 15, 20]),
]:
    zero_grid(ax, 'x')
    ax.set_ylim(-0.65, 9.85)
    ax.set_xlim(*lims)
    ax.set_xticks(ticks)
    ax.set_xlabel('Difference (pp)')
    ax.axhline(1.65, color='#CBD5E1', lw=0.95, ls='-')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)

ax2.set_yticks([])
ax1.text(13.0, 9.55, 'GUIDE (XDR)', ha='right', va='top', fontsize=7.8, color=SLATE, fontweight='bold')
ax1.text(13.0, 1.38, 'NAD-CD (NIDS)', ha='right', va='top', fontsize=7.8, color=OCHRE, fontweight='bold')

for (s, r), y in zip(h_df.index, ys):
    lab = {'V1': 'Held out', 'V2': 'Test A', 'V3': 'Small A', 'V4': 'Network A'}[s]
    labs.append(rf'{lab} ($M = {r}$)')
    z = a_df.loc[(s, r)]
    gap = h_df.loc[(s, r), 'late'] - h_df.loc[(s, r), 'early']
    c = OCHRE if s == 'V4' else NAVY if s == 'V2' else TEAL
    mk = 's' if s == 'V4' else 'o'
    err_pt(ax1, y, z.f1, z.f1_lo, z.f1_hi, c, marker=mk, ms=5.5, lw=1.65)
    ax1.text(z.f1_hi + 0.35, y, f'{z.f1:+.2f}', fontsize=7.8, color=c,
             ha='left', va='center', fontweight='bold')
    ax2.barh(y, gap, height=0.48, color=c, alpha=0.88, edgecolor='none', zorder=3)
    tx = gap + 0.6 if gap >= 0 else gap - 0.6
    ha = 'left' if gap >= 0 else 'right'
    ax2.text(tx, y, f'{gap:+.1f}', fontsize=7.8, color=c, va='center', ha=ha, fontweight='bold')

ax1.set_yticks(ys, labs)
panel_hdr(ax1, 'a', 'Macro-F1 gain (Last ten minus First ten)', y=1.04, dx=0.055)
panel_hdr(ax2, 'b', 'Query match coverage shift', y=1.04, dx=0.08)
save(fig, 2)


# ==============================================================================
# FIG 3: Authoritative Solid Bar Ranking + Grouped M x k Scaling (Exact Data!)
# ==============================================================================
tm_t = m.query('scenario=="fixed" and M==100 and k==10 and model=="early" and subset=="all"').set_index('policy')
pm_t = B('post_metrics').query('cohort=="T" and stage=="fixed"').set_index('policy')

board = [
    ('First ten',             tm_t.loc['earliest', 'f1'], SLATE),
    ('Farthest-first',        tm_t.loc['center', 'f1'],   SLATE),
    ('Greedy\ncoverage',      tm_t.loc['coverage', 'f1'], SLATE),
    ('Equally\nspaced',       tm_t.loc['spaced', 'f1'],   SLATE),
    ('Uniform\nrandom',       tm_t.loc['random', 'f1'],   SLATE),
    ('Systematic',            tm_t.loc['balanced', 'f1'], SLATE),
    ('Last ten',              tm_t.loc['latest', 'f1'],   SLATE),
    ('Title quota',           tm_t.loc['quota', 'f1'],    SLATE),
    ('Forecast',              tm_t.loc['P', 'f1'],        STEEL),
    ('Rule routing',          tm_t.loc['G', 'f1'],        SLATE),
    ('Frequency\nonly',       tm_t.loc['F', 'f1'],        SLATE),
    ('Recent /\nCum. quota',  pm_t.loc['C', 'f1'],        NAVY),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.7, 4.55), gridspec_kw={'width_ratios': [1.26, 1.0]})
fig.subplots_adjust(wspace=0.35)

ax1.grid(axis='x', color=GRID, lw=0.65)
y_idx = np.arange(len(board))
x_base = 75.0

for i, (name, val, col) in enumerate(board):
    ax1.barh(i, val - x_base, left=x_base, height=0.68, color=col, edgecolor='none', zorder=3)
    ax1.text(val + 0.25, i, f'{val:.2f}%', va='center', ha='left', fontsize=8.0,
             color=NAVY if col == NAVY else INK,
             fontweight='bold' if col in (NAVY, STEEL) else 'regular')

ax1.set_yticks(y_idx, [x[0] for x in board])
ax1.set_xlim(x_base, 90.4)
ax1.set_xticks([75, 78, 81, 84, 87])
ax1.set_ylim(-0.65, len(board) - 0.35)
ax1.set_xlabel('Pooled three-class macro-F1 (%)')
ax1.tick_params(axis='y', labelsize=8.1)
panel_hdr(ax1, 'a', r'Single-batch ranking ($M = 100, k = 10$)', y=1.04, dx=0.065)

# Panel b: Exact scaling across M and k
fixed = p.query('scenario=="fixed" and model=="early" and subset=="all"')
zero_grid(ax2, 'y')
offsets = {5: -0.22, 10: 0.0, 20: 0.22}
k_cols = {5: SLATE, 10: TEAL, 20: ACCENT}
k_marks = {5: '^', 10: 's', 20: 'o'}
m_list = [20, 50, 100]
m_labels = []
for mi, M in enumerate(m_list):
    z_m = fixed.query('M==@M and pair=="P-quota"')
    m_labels.append(rf'$M = {M}$' + '\n' + rf'($n = {int(z_m.episodes.iloc[0])}$)')
    for k_val in [5, 10, 20]:
        row = z_m.query('k==@k_val').iloc[0]
        x_p = mi + offsets[k_val]
        ax2.errorbar(
            x_p, row.f1, yerr=[[row.f1 - row.f1_lo], [row.f1_hi - row.f1]],
            fmt=k_marks[k_val], color=k_cols[k_val], ecolor=k_cols[k_val],
            elinewidth=1.65, capsize=3.0, capthick=1.3, markersize=6.0,
            markeredgecolor='white', markeredgewidth=0.6,
            label=rf'$k = {k_val}$' if mi == 0 else None, zorder=4
        )
ax2.set_xticks(range(3), m_labels)
ax2.set_xlim(-0.55, 2.55)
ax2.set_ylim(-1.2, 3.65)
ax2.set_yticks([-1, 0, 1, 2, 3])
ax2.set_ylabel('Forecast minus Title quota (pp, 95% CI)')
leg3 = ax2.legend(
    handles=[
        Line2D([], [], color=SLATE, marker='^', ls='none', ms=6.2, label=r'$k = 5$'),
        Line2D([], [], color=TEAL, marker='s', ls='none', ms=5.8, label=r'$k = 10$'),
        Line2D([], [], color=ACCENT, marker='o', ls='none', ms=6.0, label=r'$k = 20$'),
    ],
    loc='upper center', ncol=3, fontsize=8.0, columnspacing=0.9, handletextpad=0.25,
    frameon=True, facecolor='white', edgecolor='#CBD5E1', framealpha=0.95
)
leg3.get_frame().set_linewidth(0.75)
panel_hdr(ax2, 'b', r'Gain scaling across $M$ and $k$', y=1.04, dx=0.085)
save(fig, 3)


# ==============================================================================
# FIG 4: Causal Decomposition (One-Batch vs Staged 4+3+3, Crisp Bold Forest)
# ==============================================================================
z = fixed.query('M==100 and k==10').set_index('pair')
w = B('post_pairs').query('cohort=="T" and stage=="fixed"').set_index('pair')
s = B('post_pairs').query('cohort=="T" and stage=="all"').set_index('pair')
t_p = p.query('scenario=="all_stages"').set_index('pair')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.15))
fig.subplots_adjust(wspace=0.14)

row_labels = [
    'Title quota',
    'Last ten',
    'Uniform\nrandom',
    'Frequency\nonly',
    'Stateless\nrecent quota',
    'Cumulative\nquota',
]
ops = ['quota', 'latest', 'random', 'F', 'Q', 'C']

for k_i, ax in enumerate((ax1, ax2)):
    zero_grid(ax, 'x')
    ax.set_xlim(-1.65, 5.75)
    ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    ax.set_ylim(-0.6, 5.65)
    ax.set_yticks(range(5, -1, -1), row_labels if k_i == 0 else [''] * 6)
    ax.set_xlabel('Forecast minus comparator\n(pp, 95% CI)')
    for row_y in [0, 2, 4]:
        ax.axhspan(row_y - 0.48, row_y + 0.48, color=STRIPE, zorder=0)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    for i, op in enumerate(ops):
        if op in ('latest', 'random'):
            if k_i and op == 'random':
                r = B('extra').set_index('pair').loc['roll_P-roll_random']
            else:
                r = t_p.loc['roll_P-roll_latest'] if k_i else z.loc['P-' + op]
        else:
            r = (s if k_i else w).loc['P-' + op]
        c = TEAL if op == 'quota' else ACCENT if op == 'C' else '#204A6E'
        mk = 'D' if op == 'C' else 'o'
        lo = r.get('lo', r.get('f1_lo'))
        hi = r.get('hi', r.get('f1_hi'))
        err_pt(ax, 5 - i, r.f1, lo, hi, c, marker=mk, ms=6.0, lw=1.75)
        ax.text(hi + 0.16, 5 - i, f'{r.f1:+.2f}', ha='left', va='center',
                color=c, fontsize=8.2, fontweight='bold' if op == 'C' else 'regular')

panel_hdr(ax1, 'a', 'Single batch (8,760 queries)', y=1.04, dx=0.068)
panel_hdr(ax2, 'b', 'Staged 4+3+3 (23,365 queries)', y=1.04, dx=0.068)
save(fig, 4)


# ==============================================================================
# FIG 5: Schedule Trajectory & Cross-Cohort Staged Replication (100% True Data!)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.85), gridspec_kw={'width_ratios': [1.0, 1.15]})
fig.subplots_adjust(wspace=0.40, top=0.82)

ax1.grid(axis='y', color=GRID, lw=0.65)
ax1.set_xticks(range(3), ['51 to 75', '76 to 100', '101 to 130'])
ax1.set_xlim(-0.28, 2.30)
ax1.set_ylim(82.45, 88.05)
ax1.set_yticks([83, 84, 85, 86, 87, 88])
ax1.set_ylabel('Pooled macro-F1 (%)')
ax1.set_xlabel('Nominal query rank interval')

z_front = b.query('scenario=="front" and policy=="P"').sort_values('M').f1.values
z_roll = b.query('scenario=="roll" and policy=="P"').sort_values('M').f1.values

# Upfront = solid oxford navy squares; Staged = dashed terracotta circles (exact CSV values!)
ax1.plot(range(3), z_front, color=NAVY, ls='-', marker='s', lw=2.1, ms=6.0,
         markeredgecolor='white', markeredgewidth=0.6, label='Upfront (10 at 50)', zorder=3)
ax1.plot(range(3), z_roll, color=ACCENT, ls='--', marker='o', lw=2.1, ms=6.2,
         markeredgecolor='white', markeredgewidth=0.6, label='Staged (4 + 3 + 3)', zorder=4)

# Crisp non-overlapping direct value annotations at all 3 intervals
ax1.text(0.0, z_front[0] + 0.28, f'{z_front[0]:.2f}', ha='center', va='bottom', fontsize=8.0, color=NAVY, fontweight='bold')
ax1.text(1.0, z_front[1] - 0.30, f'{z_front[1]:.2f}', ha='center', va='top',    fontsize=8.0, color=NAVY)
ax1.text(2.0, z_front[2] - 0.30, f'{z_front[2]:.2f}', ha='center', va='top',    fontsize=8.0, color=NAVY, fontweight='bold')

ax1.text(0.0, z_roll[0] - 0.32,  f'{z_roll[0]:.2f}',  ha='center', va='top',    fontsize=8.0, color=ACCENT, fontweight='bold')
ax1.text(1.0, z_roll[1] + 0.28,  f'{z_roll[1]:.2f}',  ha='center', va='bottom', fontsize=8.0, color=ACCENT)
ax1.text(2.0, z_roll[2] + 0.28,  f'{z_roll[2]:.2f}',  ha='center', va='bottom', fontsize=8.0, color=ACCENT, fontweight='bold')

ax1.legend(loc='lower left', bbox_to_anchor=(-0.03, 1.02), ncol=2,
           fontsize=7.6, columnspacing=0.8, handletextpad=0.35)
panel_hdr(ax1, 'a', 'Schedule trajectory (Test B)', y=1.15, dx=0.08)

zero_grid(ax2, 'x')
ax2.set_yticks([2, 1, 0], [
    f'Test B\n($n = {N_TEST_B}$)',
    f'Held out\n($n = {N_HELDOUT}$)',
    f'Test A\n($n = {N_TEST_A}$)',
])
ax2.set_ylim(-0.55, 2.65)
ax2.set_xticks([-1, 0, 1, 2, 3, 4])
ax2.set_xlim(-1.05, 5.15)
ax2.set_xlabel('Forecast minus comparator (pp, 95% CI)')
ax2.spines['left'].set_visible(False)
ax2.tick_params(axis='y', length=0)

for row_y in [0, 2]:
    ax2.axhspan(row_y - 0.45, row_y + 0.45, color=STRIPE, zorder=0)

for t0, y in zip(['T', 'V1', 'V2'], [2, 1, 0]):
    sub = B('post_pairs').query('cohort==@t0 and stage=="all"').set_index('pair')
    for pol, off, c, mk in [('quota', 0.17, TEAL, 'o'), ('C', -0.17, ACCENT, 'D')]:
        q = sub.loc['P-' + pol]
        err_pt(ax2, y + off, q.f1, q.lo, q.hi, c, marker=mk, ms=5.8, lw=1.7)
        ax2.text(q.hi + 0.16, y + off, f'{q.f1:+.2f}', va='center', ha='left',
                 fontsize=8.0, color=c, fontweight='bold' if pol == 'C' else 'regular')

ax2.legend(handles=[
    Line2D([], [], color=TEAL, marker='o', ls='none', ms=6.0, label='vs. Stateless Title quota'),
    Line2D([], [], color=ACCENT, marker='D', ls='none', ms=5.8, label='vs. Cumulative quota'),
], ncol=2, fontsize=7.6, loc='lower left', bbox_to_anchor=(-0.03, 1.02),
   columnspacing=0.9, handletextpad=0.30)
panel_hdr(ax2, 'b', 'Staged replication across cohorts', y=1.15, dx=0.075)
save(fig, 5)


# ==============================================================================
# FIG 6: Operational Error Trade-Off & Expected Loss (100% True Data!)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.65, 3.85), gridspec_kw={'width_ratios': [1.06, 1.06]})
fig.subplots_adjust(wspace=0.28)

ax1.grid(color=GRID, lw=0.65)

# Subtle dotted frontier line connecting lower-left Pareto points
front_x = [pm_t.loc['C', 'miss'], tm_t.loc['P', 'miss'], tm_t.loc['F', 'miss']]
front_y = [pm_t.loc['C', 'false'], tm_t.loc['P', 'false'], tm_t.loc['F', 'false']]
ord_f = np.argsort(front_x)
ax1.plot([front_x[i] for i in ord_f], [front_y[i] for i in ord_f],
         color=ACCENT, ls=':', lw=1.1, alpha=0.6, zorder=2)

pts = [
    ('First ten',            tm_t.loc['earliest', 'miss'], tm_t.loc['earliest', 'false'], LIGHT_SLATE, 'D', (-42, -13), False),
    ('Farthest-first',       tm_t.loc['center', 'miss'],   tm_t.loc['center', 'false'],   SLATE,       '^', (-28, 9),   False),
    ('Greedy coverage',      tm_t.loc['coverage', 'miss'], tm_t.loc['coverage', 'false'], TEAL,        '^', (7, -11),   False),
    ('Uniform random',       tm_t.loc['random', 'miss'],   tm_t.loc['random', 'false'],   STEEL,       'o', (8, 2),     False),
    ('Title quota',          tm_t.loc['quota', 'miss'],    tm_t.loc['quota', 'false'],    NAVY,        's', (-12, -15), False),
    ('Last ten',             tm_t.loc['latest', 'miss'],   tm_t.loc['latest', 'false'],   '#2B7BBA',   'o', (7, 7),     False),
    ('Frequency only',       tm_t.loc['F', 'miss'],        tm_t.loc['F', 'false'],        TEAL,        's', (-8, 66),   True),
    ('Forecast',             tm_t.loc['P', 'miss'],        tm_t.loc['P', 'false'],        '#E07A22',   'D', (-8, 40),   True),
    ('Recent / Cum. quota',  pm_t.loc['C', 'miss'],        pm_t.loc['C', 'false'],        ACCENT,      'o', (12, -16),  True),
]
for name, mx, fy, c, mk, (dx, dy), leader in pts:
    sz = 68 if name == 'Recent / Cum. quota' else 54
    ax1.scatter(mx, fy, color=c, marker=mk, s=sz, edgecolors='white', linewidths=0.7, zorder=5)
    kw = dict(arrowprops=dict(arrowstyle='-', color='#94A3B8', lw=0.85, shrinkA=1, shrinkB=4)) if leader else {}
    ax1.annotate(name, (mx, fy), xytext=(dx, dy), textcoords='offset points', fontsize=7.9,
                 color=ACCENT if name == 'Recent / Cum. quota' else INK,
                 fontweight='bold' if name == 'Recent / Cum. quota' else 'regular', **kw)

ax1.set_xlabel('Missed true positives per 1,000 queries')
ax1.set_ylabel('False escalations per 1,000 queries')
ax1.set_xlim(39.5, 84.0)
ax1.set_ylim(21.2, 48.5)
panel_hdr(ax1, 'a', 'Operational error trade-off (Test B)', y=1.04, dx=0.07)

# Panel b: Exact linear expected operational loss L(c) = c * Miss + FalseEsc
cs = np.linspace(1, 10, 100)
ax2.grid(axis='y', color=GRID, lw=0.65)
ax2.axvline(5, color='#94A3B8', lw=0.95, ls=':', zorder=1)
ax2.text(5.22, 815, r'$c = 5$', fontsize=8.1, color=SUB_INK, va='top')

curves = [
    ('First ten',      tm_t.loc['earliest', 'miss'], tm_t.loc['earliest', 'false'], LIGHT_SLATE, ':',  0),
    ('Uniform random', tm_t.loc['random', 'miss'],   tm_t.loc['random', 'false'],   SLATE,       '-.', 0),
    ('Title quota',    tm_t.loc['quota', 'miss'],    tm_t.loc['quota', 'false'],    NAVY,        '--', 18),
    ('Last ten',       tm_t.loc['latest', 'miss'],   tm_t.loc['latest', 'false'],   '#2B7BBA',   ':',  -18),
    ('Forecast',       tm_t.loc['P', 'miss'],        tm_t.loc['P', 'false'],        TEAL,        '-',  18),
    ('Recent / Cum.',  pm_t.loc['C', 'miss'],        pm_t.loc['C', 'false'],        ACCENT,      '-',  -18),
]
for name, mx, fy, c, ls, yoff in curves:
    lw = 2.2 if c in (TEAL, ACCENT) else 1.55
    ax2.plot(cs, cs * mx + fy, color=c, ls=ls, lw=lw)
    y_end = 10 * mx + fy + yoff
    ax2.text(10.18, y_end, name, va='center', ha='left', fontsize=7.8,
             color=c if c in (ACCENT, TEAL) else INK,
             fontweight='bold' if c == ACCENT else 'regular')

ax2.set_xlabel(r'Miss-to-false-escalation cost ratio $c$')
ax2.set_ylabel(r'Expected loss $L(c)$ per 1,000 queries')
ax2.set_xlim(1, 14.3)
ax2.set_xticks([1, 3, 5, 7, 10])
ax2.set_ylim(40, 865)
panel_hdr(ax2, 'b', r'Expected operational loss vs. $c$', y=1.04, dx=0.07)
save(fig, 6)

# ==============================================================================
# FIG 7: Cross-Model Generalization Heatmap & Low-Budget AL Uncertainty Collapse
# ==============================================================================
rev_m = pd.read_csv('results/cross_model_al/rev_metrics.csv')
rev_fix = rev_m.query('scenario=="fixed"')
rev_piv = rev_fix.pivot(index='policy', columns='model', values='f1')
rev_ep = rev_fix.query('model=="EpiTA_LGBM"').set_index('policy')

pol_order = ['C', 'P', 'quota', 'latest', 'random', 'coverage', 'center', 'earliest', 'least_conf', 'margin', 'entropy']
pol_names = [
    'Recent / Cum.', 'Forecast', 'Title quota', 'Last ten', 'Uniform random',
    'Greedy coverage', 'Farthest-first', 'First ten', 'Least-conf. (AL)', 'Margin (AL)', 'Entropy (AL)'
]
mod_order = ['EpiTA_LGBM', 'XGBoost', 'CatBoost', 'LogReg', 'HierarchicalVote']
mod_names = ['EpiTA\n(LGBM)', 'XGBoost', 'CatBoost', 'LogReg', 'Majority\nvote']

mat = rev_piv.loc[pol_order, mod_order].to_numpy(float)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.75, 4.15), gridspec_kw={'width_ratios': [1.32, 1.0]})
fig.subplots_adjust(wspace=0.34)

im = ax1.imshow(mat, aspect='auto', cmap='YlGnBu', vmin=72.5, vmax=88.5)
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        txt_col = 'white' if val >= 82.0 else INK
        ax1.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=7.2,
                 color=txt_col, fontweight='bold' if i == 0 else 'regular')

# Subtle white horizontal separators between policy tiers
ax1.axhline(1.5, color='white', lw=1.8)
ax1.axhline(7.5, color='white', lw=1.8)
ax1.set_xticks(range(len(mod_names)), mod_names, fontsize=7.8)
ax1.set_yticks(range(len(pol_names)), pol_names, fontsize=7.9)
ax1.tick_params(length=0)
for sp in ax1.spines.values():
    sp.set_visible(False)
cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03, shrink=0.82)
cbar.ax.tick_params(labelsize=7.2, length=2)
cbar.outline.set_linewidth(0.5)
cbar.set_label('Macro-F1 (%)', fontsize=7.8)
panel_hdr(ax1, 'a', r'Cross-model matrix (Test B, $M=100, k=10$)', y=1.04, dx=0.06)

# Panel b: Query title match coverage vs macro-F1 (why uncertainty sampling crashes)
ax2.grid(color=GRID, lw=0.65)
pts7 = [
    ('Entropy (AL)',     'entropy',    ACCENT,      'X', (8, -12)),
    ('Margin (AL)',      'margin',     ACCENT,      's', (8, 3)),
    ('Least-conf. (AL)', 'least_conf', ACCENT,      '^', (8, 10)),
    ('First ten',        'earliest',   LIGHT_SLATE, 'D', (-10, -14)),
    ('Farthest-first',   'center',     SLATE,       'v', (-36, -13)),
    ('Greedy cov.',      'coverage',   SLATE,       'o', (-26, -14)),
    ('Uniform rand.',    'random',     STEEL,       'o', (-62, -10)),
    ('Last ten',         'latest',     '#2B7BBA',   'o', (-48, 4)),
    ('Title quota',      'quota',      NAVY,        's', (-42, -12)),
    ('Forecast',         'P',          TEAL,        'D', (-48, 2)),
    ('Recent / Cum.',    'C',          NAVY,        '*', (-56, 12)),
]
for label, key, c, mk, (dx, dy) in pts7:
    x_v = rev_ep.loc[key, 'hit']
    y_v = rev_ep.loc[key, 'f1']
    sz = 95 if mk == '*' else 46
    ax2.scatter(x_v, y_v, color=c, marker=mk, s=sz, edgecolors='white', linewidths=0.6, zorder=5)
    ax2.annotate(label, (x_v, y_v), xytext=(dx, dy), textcoords='offset points',
                 fontsize=7.2, color=ACCENT if '(AL)' in label else NAVY if key == 'C' else INK,
                 fontweight='bold' if key in ('C', 'entropy') else 'regular')

# Quiet shaded vertical band marking low-coverage uncertainty collapse zone
ax2.axvspan(21.5, 34.5, color='#FDECE6', alpha=0.55, zorder=0)
ax2.text(28.0, 86.2, 'Low-budget\ncollapse\nzone', ha='center', va='center',
         fontsize=7.1, color=ACCENT, style='italic')
ax2.set_xlabel('Query alert-title match coverage (%)')
ax2.set_ylabel('Pooled macro-F1 (%, EpiTA grader)')
ax2.set_xlim(21.5, 82.0)
ax2.set_ylim(73.2, 89.0)
panel_hdr(ax2, 'b', 'Why uncertainty sampling fails', y=1.04, dx=0.075)
save(fig, 7)

print(f'Generated Fig1..Fig7 successfully! Dynamic n: Test B={N_TEST_B}, Held out={N_HELDOUT}, Test A={N_TEST_A}')
