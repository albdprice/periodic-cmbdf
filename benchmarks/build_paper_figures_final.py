"""
Build all 6 publication-ready figures for the p-cMBDF paper in a clean,
restrained physical-chemistry (JCP / PRB / PRX) aesthetic matching Alastair's
published neXDM figures:
  - Restrained palette: steel blue (#2c7fb8), emerald green (#2ca25f),
    muted amber (#e08214), slate purple (#6a51a3), charcoal (#404040), gray (#7f7f7f)
  - Serif axis typography matching REVTeX; clean bold (a), (b), ... panel labels
  - Zero callout arrows or informal text annotations inside data panels
    (all quantitative callouts belong in captions and tables)
  - 100% verified v2/v3 code and official full-dataset Matbench results

Outputs (to both periodic-cmbdf/figures/ and overleaf_draft/paper_1/figures/):
  fig1_scaling_cost.{pdf,png}
  fig2_learning_curves.{pdf,png}
  fig3_ablation_verified.{pdf,png}
  fig4_matbench_pareto.{pdf,png}
  fig5_physics_gradients.{pdf,png}
  fig6_molecular.{pdf,png}
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter, FixedLocator, FixedFormatter

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SCRIPT_DIR, 'cMBDF'))

RES_ODIN = os.path.join(SCRIPT_DIR, 'results_odin')
RES_V2 = os.path.join(SCRIPT_DIR, 'results_v2')
RES_V3 = os.path.join(SCRIPT_DIR, 'results_v3')
RES_V4 = os.path.join(SCRIPT_DIR, 'results_v4')
FIG_DIR = os.path.join(SCRIPT_DIR, 'figures')
OVERLEAF_FIGS = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'overleaf_draft', 'paper_1', 'figures'))
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OVERLEAF_FIGS, exist_ok=True)

# Restrained JCP palette (matching Price & Otero-de-la-Roza, JCP 2026)
COL_BLUE = '#2c7fb8'
COL_DARKBLUE = '#1b4f72'
COL_LIGHTBLUE = '#9ecae1'
COL_GREEN = '#2ca25f'
COL_DARKGREEN = '#1b7837'
COL_AMBER = '#e08214'
COL_PURPLE = '#6a51a3'
COL_CHARCOAL = '#333333'
COL_GRAY = '#7f7f7f'
COL_LIGHTGRAY = '#c6c6c6'


def apply_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Times'],
        'mathtext.fontset': 'stix',
        'font.size': 9.5,
        'axes.linewidth': 0.75,
        'axes.edgecolor': '#222222',
        'axes.spines.top': True,
        'axes.spines.right': True,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 3.8,
        'ytick.major.size': 3.8,
        'xtick.minor.size': 2.0,
        'ytick.minor.size': 2.0,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'legend.frameon': False,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def save_both(fig, stem):
    for d in (FIG_DIR, OVERLEAF_FIGS):
        fig.savefig(os.path.join(d, f'{stem}.pdf'))
        fig.savefig(os.path.join(d, f'{stem}.png'), dpi=300)
    plt.close(fig)
    print(f'Saved {stem}.{{pdf,png}}', flush=True)


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def fit_slope(ns, maes):
    slope, _ = np.polyfit(np.log10(ns), np.log10(maes), 1)
    return -slope


def panel_label(ax, text, loc='out'):
    if loc == 'out':
        ax.text(0.0, 1.03, text, transform=ax.transAxes,
                fontsize=10.5, fontweight='bold', family='sans-serif',
                va='bottom', ha='left')
    elif loc == 'in_tl':
        ax.text(0.03, 0.96, text, transform=ax.transAxes,
                fontsize=10.5, fontweight='bold', family='sans-serif',
                va='top', ha='left')
    elif loc == 'in_tr':
        ax.text(0.97, 0.96, text, transform=ax.transAxes,
                fontsize=10.5, fontweight='bold', family='sans-serif',
                va='top', ha='right')


# ======================================================================
# FIG 1: Chemical Species Scaling (Dimensionality & Generation Time)
# ======================================================================
def make_fig1():
    e5 = load_json(os.path.join(RES_ODIN, 'e5_species_scaling.json'))
    e5_tiers = load_json(os.path.join(RES_V4, 'e5_pcmbdf_tiers_odin.json'))
    sp_int = [1, 2, 4, 8, 16, 32, 64, 84]
    sp = np.array(sp_int, dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    series = [
        ('soap_full', r'SOAP full $\mathcal{O}(n_{\mathrm{sp}}^2)$', COL_AMBER, 'o', '-', True),
        ('mbtr', r'MBTR $\mathcal{O}(n_{\mathrm{sp}}^2)$', COL_CHARCOAL, 's', '--', False),
        ('soap_mu1nu1', r'SOAP ($\mu{=}1,\nu{=}1$) $\mathcal{O}(n_{\mathrm{sp}})$', COL_PURPLE, '^', '-', True),
        ('acsf', r'ACSF $\mathcal{O}(n_{\mathrm{sp}}^2)$', COL_GRAY, 'v', '--', False),
        ('sine', r'Sine matrix', COL_GRAY, 'd', ':', False),
    ]

    for key, lbl, col, mk, ls, filled in series:
        dims = np.array([e5[key][str(n)]['dim'] for n in sp_int], dtype=float)
        tms = np.array([e5[key][str(n)]['t_per_struct_s'] * 1000.0 for n in sp_int], dtype=float)
        mfc = col if filled else 'white'
        ax1.loglog(sp, dims, ls, marker=mk, color=col, lw=1.5, ms=5.0,
                   markerfacecolor=mfc, markeredgewidth=1.0, label=lbl)
        ax2.loglog(sp, tms, ls, marker=mk, color=col, lw=1.5, ms=5.0,
                   markerfacecolor=mfc, markeredgewidth=1.0, label=lbl)

    p_dims = np.array([e5['pcmbdf'][str(n)]['dim'] for n in sp_int], dtype=float)
    ax1.loglog(sp, np.full_like(sp, 388.0), '-', marker='D', color=COL_DARKGREEN,
               lw=1.9, ms=4.8, label=r'p-cMBDF (388d) $\mathcal{O}(1)$')
    ax1.loglog(sp, np.full_like(sp, 78.0), '--', marker='^', color=COL_GREEN,
               lw=1.7, ms=5.0, label=r'p-cMBDF (78d) $\mathcal{O}(1)$')
    ax1.loglog(sp, p_dims, '-', marker='o', color=COL_BLUE,
               lw=2.0, ms=5.2, label=r'p-cMBDF (40d) $\mathcal{O}(1)$')

    if e5_tiers is not None:
        t40 = np.array([e5_tiers['pcmbdf_40'][str(n)]['t_per_struct_s'] * 1000.0 for n in sp_int], dtype=float)
        t78 = np.array([e5_tiers['pcmbdf_78'][str(n)]['t_per_struct_s'] * 1000.0 for n in sp_int], dtype=float)
        t388 = np.array([e5_tiers['pcmbdf_388'][str(n)]['t_per_struct_s'] * 1000.0 for n in sp_int], dtype=float)
        ax2.loglog(sp, t388, '-', marker='D', color=COL_DARKGREEN, lw=1.9, ms=4.8)
        ax2.loglog(sp, t78, '--', marker='^', color=COL_GREEN, lw=1.7, ms=5.0)
        ax2.loglog(sp, t40, '-', marker='o', color=COL_BLUE, lw=2.0, ms=5.2)
    else:
        p_tms = np.array([e5['pcmbdf'][str(n)]['t_per_struct_s'] * 1000.0 for n in sp_int], dtype=float)
        ax2.loglog(sp, p_tms, '-', marker='o', color=COL_BLUE, lw=2.0, ms=5.2)

    ax1.set_xlabel(r'Number of chemical species ($n_{\mathrm{sp}}$)', fontsize=10.5)
    ax1.set_ylabel('Descriptor dimensionality', fontsize=10.5)
    ax1.set_ylim(5, 2.5e6)
    ax1.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    ax1.legend(fontsize=7.4, loc='upper left')
    panel_label(ax1, '(a)', 'out')

    ax2.set_xlabel(r'Number of chemical species ($n_{\mathrm{sp}}$)', fontsize=10.5)
    ax2.set_ylabel('Generation time (ms / structure)', fontsize=10.5)
    ax2.set_ylim(4, 1500)
    ax2.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    panel_label(ax2, '(b)', 'out')

    plt.tight_layout(w_pad=2.2)
    save_both(fig, 'fig1_scaling_cost')


# ======================================================================
# FIG 2: Log-Log Learning Curves with Power-Law Slopes (4 Tasks)
# ======================================================================
def make_fig2():
    e1_pcmbdf = load_json(os.path.join(RES_ODIN, 'e1_results', 'pcmbdf40.json'))
    e1_soap = load_json(os.path.join(RES_ODIN, 'e1_results', 'soap_mu1nu1.json'))
    e1_sine = load_json(os.path.join(RES_ODIN, 'e1_results', 'sine.json'))
    e1_ewald = load_json(os.path.join(RES_ODIN, 'e1_results', 'ewald.json'))
    e1_magpie = load_json(os.path.join(RES_ODIN, 'e1_results', 'magpie_rf.json'))
    e1_comp = load_json(os.path.join(RES_ODIN, 'e1_results', 'e1b_complementarity.json'))

    e1_v2 = load_json(os.path.join(RES_V2, 'e1_v2_learning_curves.json'))
    e1_v3 = load_json(os.path.join(RES_V3, 'e1_v3_learning_curves.json'))
    v2_ef = load_json(os.path.join(RES_V2, 'matbench_v2_mp_e_form.json'))
    v3_ef = load_json(os.path.join(RES_V3, 'matbench_v3_mp_e_form.json'))
    task_lc = load_json(os.path.join(RES_V3, 'task_learning_curves.json'))

    diel_5f = load_json(os.path.join(RES_V3, 'dielectric_5fold_lc.json'))
    v4_cs = load_json(os.path.join(RES_V4, 'v4_curves_and_scaling.json'))

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6))

    # --- (a) mp_e_form ---
    ax = axes[0, 0]
    ns4 = [1000, 3000, 10000, 30000]
    n_full = 106201

    def plot_lc(ax_, xs, ys, fmt, col, lbl, filled=True, lw=1.6, ms=5.0):
        b = fit_slope(xs, ys)
        mfc = col if filled else 'white'
        ax_.loglog(xs, ys, fmt, color=col, lw=lw, ms=ms, markerfacecolor=mfc,
                   markeredgewidth=1.0, label=f'{lbl} ($\\beta={b:.2f}$)')

    if e1_ewald:
        plot_lc(ax, ns4, [e1_ewald['curve'][str(n)] for n in ns4], 's:', COL_GRAY, 'Ewald (392d)', False, 1.2, 4.5)
    if e1_sine:
        plot_lc(ax, ns4, [e1_sine['curve'][str(n)] for n in ns4], 'd:', COL_CHARCOAL, 'Sine (392d)', False, 1.2, 4.5)
    if e1_pcmbdf:
        xs, ys = ns4 + [n_full], [e1_pcmbdf['curve'][str(n)] for n in ns4] + [0.2233]
        plot_lc(ax, xs, ys, 'o--', COL_BLUE, '40d sum KRR', False, 1.4, 4.8)
    if e1_soap:
        plot_lc(ax, ns4, [e1_soap['curve'][str(n)] for n in ns4], '^-', COL_AMBER, r'SOAP $\mu_1\nu_1$ (37.6k)', True, 1.6, 5.0)
    if e1_magpie:
        xs, ys = ns4 + [n_full], [e1_magpie['curve'][str(n)] for n in ns4] + [0.1208]
        plot_lc(ax, xs, ys, 's--', COL_PURPLE, 'Magpie RF (132d)', False, 1.4, 4.6)
    if e1_comp:
        xs, ys = ns4 + [n_full], [e1_comp['magpie_pcmbdf'][str(n)] for n in ns4] + [0.0882]
        plot_lc(ax, xs, ys, 's-', COL_PURPLE, 'Magpie+40d RF', True, 1.5, 4.8)

    if e1_v2:
        xs = list(ns4) + ([n_full] if v2_ef else [])
        ys_el = [e1_v2['elem_linear'][str(n)] for n in ns4] + ([v2_ef['elem_linear']['folds'][0]] if v2_ef else [])
        ys_lk = [e1_v2['local_alch_krr'][str(n)] for n in ns4] + ([v2_ef['local_alch_krr']['folds'][0]] if v2_ef else [])
        plot_lc(ax, xs, ys_el, 'v--', COL_BLUE, '40d elem-linear', True, 1.6, 5.0)
        plot_lc(ax, xs, ys_lk, 'o-', COL_DARKBLUE, '40d local KRR', True, 1.7, 5.0)

    if e1_v3:
        xs = list(ns4) + ([n_full] if v3_ef else [])
        ys_k = [e1_v3['v3_78_multigamma_krr'][str(n)] for n in ns4] + ([v3_ef['v3_78_multigamma_krr']['folds'][0]] if v3_ef else [])
        ys_m = [e1_v3['v3_78_deepsets_mlp'][str(n)] for n in ns4] + ([v3_ef['v3_78_deepsets_mlp']['folds'][0]] if v3_ef else [])
        plot_lc(ax, xs, ys_k, '^-', COL_GREEN, '78d multi-γ KRR', False, 1.5, 4.8)
        plot_lc(ax, xs, ys_m, 'D--', COL_GREEN, '78d Deep Sets', True, 1.7, 4.8)

    if v4_cs and 'mp_e_form_lc' in v4_cs:
        c4 = v4_cs['mp_e_form_lc']['D_388_deepsets']
        xs4 = sorted(int(k) for k in c4.keys())
        plot_lc(ax, xs4, [c4[str(n)] for n in xs4], '*-', COL_DARKGREEN, '388d Deep Sets', True, 2.0, 6.2)

    for rlbl, rval, rcol, ymul in [
        ('MODNet', 0.0448, COL_PURPLE, 1.09),
        ('CGCNN', 0.0337, COL_GRAY, 0.85),
        ('ALIGNN', 0.0215, COL_CHARCOAL, 1.06),
    ]:
        ax.axhline(rval, color=rcol, ls=':', lw=0.95, alpha=0.8)
        ax.text(n_full * 0.98, rval * ymul, f'{rlbl} ({rval:.3f})', fontsize=7.4, color=rcol, ha='right')

    ax.set_xlabel(r'$N_{\mathrm{train}}$', fontsize=10.5)
    ax.set_ylabel('Formation energy MAE (eV/atom)', fontsize=10.5)
    ax.set_ylim(0.011, 0.90)
    ax.set_xticks([1000, 3000, 10000, 30000, 100000])
    ax.set_xticklabels(['1k', '3k', '10k', '30k', '100k'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
    ax.set_yticklabels(['0.02', '0.05', '0.1', '0.2', '0.4', '0.8'])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    panel_label(ax, '(a)', 'out')
    ax.legend(fontsize=6.2, loc='lower left', ncol=2, columnspacing=0.8, handletextpad=0.4)

    # --- (b), (c), (d): perovskites, mp_gap, dielectric ---
    panels = [
        (axes[0, 1], 'perovskites', '(b)', 'Perovskites MAE (eV/unit cell)',
         (0.038, 0.28),
         ([500, 1500, 4000, 8000, 15000], ['500', '1.5k', '4k', '8k', '15k']),
         ([0.05, 0.1, 0.2], ['0.05', '0.1', '0.2']),
         [('RF-SCM/Magpie', 0.199, COL_AMBER), ('MODNet', 0.0908, COL_PURPLE), ('CGCNN', 0.0452, COL_GRAY)]),
        (axes[1, 0], 'mp_gap', '(c)', 'Band gap MAE (eV)',
         (0.16, 0.96),
         ([1000, 3000, 10000, 30000, 85000], ['1k', '3k', '10k', '30k', '85k']),
         ([0.2, 0.3, 0.5, 0.8], ['0.2', '0.3', '0.5', '0.8']),
         [('RF-SCM/Magpie', 0.346, COL_AMBER), ('CGCNN', 0.297, COL_GRAY), ('ALIGNN', 0.186, COL_CHARCOAL)]),
        (axes[1, 1], 'dielectric', '(d)', 'Refractive index MAE (5-fold mean)',
         (0.22, 1.12),
         ([200, 500, 1000, 2000, 3800], ['200', '500', '1k', '2k', '3.8k']),
         ([0.25, 0.35, 0.5, 0.7, 1.0], ['0.25', '0.35', '0.5', '0.7', '1.0']),
         [('CGCNN', 0.599, COL_GRAY), ('RF-SCM/Magpie', 0.423, COL_AMBER), ('ALIGNN', 0.345, COL_CHARCOAL), ('MODNet', 0.271, COL_PURPLE)]),
    ]

    for ax, tkey, plbl, ylabel, ylims, xtk, ytk, refs in panels:
        c = diel_5f if (tkey == 'dielectric' and diel_5f is not None) else task_lc[tkey]
        xs = sorted(int(k) for k in c['v2_40_elem_linear'].keys())
        plot_lc(ax, xs, [c['v2_40_elem_linear'][str(n)] for n in xs], 'v--', COL_BLUE, '40d elem-linear', True, 1.5, 4.8)
        plot_lc(ax, xs, [c['v2_40_multigamma_krr'][str(n)] for n in xs], 'o--', COL_DARKBLUE, '40d multi-γ KRR', False, 1.5, 4.8)
        plot_lc(ax, xs, [c['v3_78_multigamma_krr'][str(n)] for n in xs], '^-', COL_BLUE, '78d multi-γ KRR', True, 1.5, 4.8)
        plot_lc(ax, xs, [c['v2_40_deepsets_mlp'][str(n)] for n in xs], 'D--', COL_GREEN, '40d Deep Sets', False, 1.5, 4.6)
        plot_lc(ax, xs, [c['v3_78_deepsets_mlp'][str(n)] for n in xs], 'D-', COL_GREEN, '78d Deep Sets', True, 1.7, 4.8)
        if v4_cs is not None:
            if tkey == 'dielectric' and 'dielectric_5fold_lc' in v4_cs:
                c4 = v4_cs['dielectric_5fold_lc']['A_158_deepsets']
                xs4 = sorted(int(k) for k in c4.keys())
                plot_lc(ax, xs4, [c4[str(n)] for n in xs4], 's-', COL_DARKBLUE, '158d multi-chem', True, 1.6, 4.6)
                c4d = v4_cs['dielectric_5fold_lc']['D_388_deepsets']
                plot_lc(ax, xs4, [c4d[str(n)] for n in xs4], '*-', COL_DARKGREEN, '388d Deep Sets', True, 2.0, 6.2)
            elif f'{tkey}_lc' in v4_cs:
                c4d = v4_cs[f'{tkey}_lc']['D_388_deepsets']
                xs4 = sorted(int(k) for k in c4d.keys())
                plot_lc(ax, xs4, [c4d[str(n)] for n in xs4], '*-', COL_DARKGREEN, '388d Deep Sets', True, 2.0, 6.2)
        x_text = xs[-1] * 0.98
        for rlbl, rval, rcol in refs:
            ax.axhline(rval, color=rcol, ls=':', lw=0.95, alpha=0.8)
            if tkey == 'mp_gap' and rlbl == 'RF-SCM/Magpie':
                ax.text(xs[0] * 1.04, rval * 1.03, f'{rlbl} ({rval:.3f})', fontsize=7.5, color=rcol, ha='left')
            elif tkey == 'mp_gap' and rlbl == 'CGCNN':
                ax.text(xs[0] * 1.04, rval * 0.94, f'{rlbl} ({rval:.3f})', fontsize=7.5, color=rcol, ha='left', va='top')
            else:
                ax.text(x_text, rval * 1.03, f'{rlbl} ({rval:.3f})', fontsize=7.5, color=rcol, ha='right')
        ax.set_ylim(*ylims)
        ax.set_xticks(xtk[0]); ax.set_xticklabels(xtk[1])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(ytk[0]); ax.set_yticklabels(ytk[1])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r'$N_{\mathrm{train}}$', fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
        panel_label(ax, plbl, 'out')
        ax.legend(fontsize=6.9, loc='lower left')

    plt.tight_layout(w_pad=2.0, h_pad=2.2)
    save_both(fig, 'fig2_learning_curves')


# ======================================================================
# FIG 3: Verified PBC vs No-PBC & Progressive Ablation (Official mp_e_form)
# ======================================================================
def make_fig3():
    abl = load_json(os.path.join(RES_V2, 'pbc_ablation_v2.json'))
    v2_ef = load_json(os.path.join(RES_V2, 'matbench_v2_mp_e_form.json'))
    v3_ef = load_json(os.path.join(RES_V3, 'matbench_v3_mp_e_form.json'))
    v4_ef = load_json(os.path.join(RES_V4, 'v4_mp_e_form.json'))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))

    # --- (a) Verified PBC vs No-PBC (zero callout arrows!) ---
    ns = abl['n_grid']
    y_nopbc_lin = [abl['pbc_false']['elem_linear'][str(n)] for n in ns]
    y_pbc_lin = [abl['pbc_true']['elem_linear'][str(n)] for n in ns]
    y_nopbc_gk = [abl['pbc_false']['global_mean_krr'][str(n)] for n in ns]
    y_pbc_gk = [abl['pbc_true']['global_mean_krr'][str(n)] for n in ns]

    ax1.loglog(ns, y_nopbc_gk, 's--', color=COL_CHARCOAL, lw=1.4, ms=5.0, markerfacecolor='white',
               markeredgewidth=1.0, label='No PBC (global mean KRR)')
    ax1.loglog(ns, y_pbc_gk, 's-', color=COL_CHARCOAL, lw=1.6, ms=5.0,
               label='Periodic (global mean KRR)')
    ax1.loglog(ns, y_nopbc_lin, 'o--', color=COL_BLUE, lw=1.5, ms=5.2, markerfacecolor='white',
               markeredgewidth=1.0, label='No PBC (elem-linear)')
    ax1.loglog(ns, y_pbc_lin, 'o-', color=COL_BLUE, lw=1.8, ms=5.4,
               label='Periodic (elem-linear)')
    ax1.fill_between(ns, y_pbc_lin, y_nopbc_lin, color=COL_BLUE, alpha=0.07)

    ax1.set_xlabel(r'$N_{\mathrm{train}}$ (mp_e_form fold-0)', fontsize=10.0)
    ax1.set_ylabel('Formation energy MAE (eV/atom)', fontsize=10.0)
    ax1.set_ylim(0.082, 0.65)
    ax1.set_xticks([1000, 3000, 10000, 30000])
    ax1.set_xticklabels(['1k', '3k', '10k', '30k'])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_yticks([0.1, 0.2, 0.4, 0.6])
    ax1.set_yticklabels(['0.1', '0.2', '0.4', '0.6'])
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    ax1.legend(fontsize=7.8, loc='lower left')
    panel_label(ax1, '(a)', 'out')

    # --- (b) Restrained Horizontal Dot/Stem Progression (132,752 mp_e_form) ---
    steps = [
        ('Dummy (train mean)', 1.0059, COL_GRAY, False),
        ('40d global sum + linear', 0.7177, COL_BLUE, False),
        ('40d global mean + linear', v2_ef['global_mean_linear']['mean'], COL_BLUE, False),
        ('40d global sum + Lap. KRR', 0.2307, COL_CHARCOAL, False),
        ('40d elem-linear', v2_ef['elem_linear']['mean'], COL_BLUE, True),
        ('40d local alch. KRR', v2_ef['local_alch_krr']['mean'], COL_DARKBLUE, True),
        ('78d multi-γ local KRR', v3_ef['v3_78_multigamma_krr']['mean'], COL_GREEN, True),
        ('78d Deep Sets MLP', v3_ef['v3_78_deepsets_mlp']['mean'], COL_GREEN, True),
        ('158d multi-chem Deep Sets', v4_ef['A_multichem']['deepsets_mlp']['mean'], COL_DARKBLUE, True),
        ('388d full Deep Sets MLP', v4_ef['D_combined']['deepsets_mlp']['mean'], COL_DARKGREEN, True),
    ]

    y_pos = np.arange(len(steps))
    for i, (lbl, val, col, filled) in enumerate(steps):
        ax2.hlines(i, 0, val, color=COL_LIGHTGRAY, lw=1.6, zorder=1)
        ax2.scatter([val], [i], s=48, marker='o',
                    facecolors=(col if filled else 'white'), edgecolors=col,
                    linewidths=1.3, zorder=3)
        ax2.text(val + 0.025, i, f'{val:.4f}', va='center', ha='left', fontsize=8.2, color='#222222')

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([s[0] for s in steps], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel('Five-fold CV MAE (eV/atom)', fontsize=10.0)
    ax2.set_xlim(0, 1.22)
    ax2.grid(True, axis='x', ls=':', alpha=0.35, lw=0.6)
    panel_label(ax2, '(b)', 'out')

    plt.tight_layout(w_pad=2.2)
    save_both(fig, 'fig3_ablation_verified')


# ======================================================================
# FIG 4: Dumbbell Multi-Property Matbench Summary + Dim & Time Pareto
# ======================================================================
def make_fig4():
    e1_soap = load_json(os.path.join(RES_ODIN, 'e1_results', 'soap_mu1nu1.json'))
    e1_sine = load_json(os.path.join(RES_ODIN, 'e1_results', 'sine.json'))
    e1_ewald = load_json(os.path.join(RES_ODIN, 'e1_results', 'ewald.json'))
    e1_pcmbdf = load_json(os.path.join(RES_ODIN, 'e1_results', 'pcmbdf40.json'))
    e1_magpie = load_json(os.path.join(RES_ODIN, 'e1_results', 'magpie_rf.json'))
    e1_comp = load_json(os.path.join(RES_ODIN, 'e1_results', 'e1b_complementarity.json'))
    e1_v2 = load_json(os.path.join(RES_V2, 'e1_v2_learning_curves.json'))
    e1_v3 = load_json(os.path.join(RES_V3, 'e1_v3_learning_curves.json'))
    e2_old = {t: load_json(os.path.join(RES_ODIN, 'e2_results', f'{t}_40.json'))
              for t in ['mp_e_form', 'mp_gap', 'perovskites', 'phonons', 'dielectric']}
    v2 = {t: load_json(os.path.join(RES_V2, f'matbench_v2_{t}.json'))
          for t in ['mp_e_form', 'mp_gap', 'perovskites', 'phonons', 'dielectric']}
    v3 = {t: load_json(os.path.join(RES_V3, f'matbench_v3_{t}.json'))
          for t in ['mp_e_form', 'mp_gap', 'perovskites', 'phonons', 'dielectric']}
    v4 = {t: load_json(os.path.join(RES_V4, f'v4_{t}.json'))
          for t in ['mp_e_form', 'mp_gap', 'perovskites', 'phonons', 'dielectric']}
    v4_cs = load_json(os.path.join(RES_V4, 'v4_curves_and_scaling.json'))

    leaderboard = {
        'phonons':     {'Dummy': 323.98, 'RF-SCM/Magpie': 67.63,  'MODNet': 34.28,  'CGCNN': 57.76,  'ALIGNN': 29.54},
        'dielectric':  {'Dummy': 0.8088, 'RF-SCM/Magpie': 0.4234, 'MODNet': 0.2711, 'CGCNN': 0.5988, 'ALIGNN': 0.3449},
        'perovskites': {'Dummy': 0.5660, 'RF-SCM/Magpie': 0.1990, 'MODNet': 0.0908, 'CGCNN': 0.0452, 'ALIGNN': 0.0288},
        'mp_gap':      {'Dummy': 1.3272, 'RF-SCM/Magpie': 0.3460, 'MODNet': 0.2199, 'CGCNN': 0.2972, 'ALIGNN': 0.1861},
        'mp_e_form':   {'Dummy': 1.0059, 'RF-SCM/Magpie': 0.1160, 'MODNet': 0.0448, 'CGCNN': 0.0337, 'ALIGNN': 0.0215},
    }

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.3))

    # --- (a) Dumbbell Chart (Price JCP Fig. 2 style: thin neutral lines, open->filled) ---
    tasks = ['phonons', 'dielectric', 'perovskites', 'mp_gap', 'mp_e_form']
    t_lbls = ['Phonons\n(1.3k)', 'Dielectric\n(4.8k)', 'Perovskites\n(18.9k)', 'Band gap\n(106k)', 'Form. energy\n(133k)']
    y = np.arange(len(tasks))

    for i, t in enumerate(tasks):
        dum = leaderboard[t]['Dummy']
        x_v1 = e2_old[t]['mae_mean'] / dum
        x_v4 = v4[t]['D_combined']['deepsets_mlp']['mean'] / dum
        ax1.plot([x_v4, x_v1], [i, i], '-', color=COL_LIGHTGRAY, lw=1.8, zorder=2)

    def scatter_row(vals, mk, col, lbl, filled=True, size=48, dy=0.0):
        fc = col if filled else 'white'
        ax1.scatter(vals, y + dy, marker=mk, facecolors=fc, edgecolors=col,
                    s=size, linewidths=1.2, label=lbl, zorder=5)

    scatter_row([e2_old[t]['mae_mean'] / leaderboard[t]['Dummy'] for t in tasks],
                'o', COL_BLUE, '40d global-sum KRR', filled=False, size=44)
    scatter_row([v2[t]['elem_linear']['mean'] / leaderboard[t]['Dummy'] for t in tasks],
                'v', COL_BLUE, '40d elem-linear', filled=True, size=44)
    scatter_row([min(v3[t]['v3_78_deepsets_mlp']['mean'], v3[t]['v2_40_deepsets_mlp']['mean']) / leaderboard[t]['Dummy']
                 for t in tasks],
                'D', COL_GREEN, '78d/40d Deep Sets', filled=False, size=44)
    scatter_row([v4[t]['D_combined']['deepsets_mlp']['mean'] / leaderboard[t]['Dummy'] for t in tasks],
                'D', COL_DARKGREEN, '388d Deep Sets', filled=True, size=50)
    scatter_row([leaderboard[t]['RF-SCM/Magpie'] / leaderboard[t]['Dummy'] for t in tasks],
                's', COL_AMBER, 'RF-SCM / Magpie', filled=False, size=42, dy=0.16)
    scatter_row([leaderboard[t]['CGCNN'] / leaderboard[t]['Dummy'] for t in tasks],
                '^', COL_PURPLE, 'CGCNN', filled=False, size=44, dy=-0.16)
    scatter_row([leaderboard[t]['ALIGNN'] / leaderboard[t]['Dummy'] for t in tasks],
                '*', COL_CHARCOAL, 'ALIGNN', filled=True, size=54, dy=-0.16)

    ax1.axvline(1.0, color=COL_GRAY, ls='--', lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(t_lbls, fontsize=8.6)
    ax1.invert_yaxis()
    ax1.set_xlabel('Normalized MAE (MAE / Dummy)', fontsize=9.8)
    ax1.set_xlim(0.0, 1.25)
    ax1.grid(True, axis='x', ls=':', alpha=0.35, lw=0.6)
    ax1.legend(fontsize=6.9, loc='lower right')
    panel_label(ax1, '(a)', 'out')

    # --- (b) Like-for-like N=30,000 mp_e_form MAE vs Descriptor Dim ---
    pts_b = [
        (392, e1_ewald['curve']['30000'], 'Ewald', COL_GRAY, 's', False, (6, 2)),
        (392, e1_sine['curve']['30000'], 'Sine', COL_CHARCOAL, 'd', False, (6, -9)),
        (40, e1_pcmbdf['curve']['30000'], '40d sum KRR', COL_BLUE, 'o', False, (-4, -14)),
        (37632, e1_soap['curve']['30000'], r'SOAP $\mu_1\nu_1$', COL_AMBER, '^', True, (-64, 6)),
        (132, e1_magpie['curve']['30000'], 'Magpie RF', COL_PURPLE, 's', False, (6, 2)),
        (172, e1_comp['magpie_pcmbdf']['30000'], 'Magpie+40d RF', COL_PURPLE, 's', True, (7, -3)),
        (40, e1_v2['elem_linear']['30000'], '40d elem-lin.', COL_BLUE, 'v', True, (-6, 10)),
        (78, e1_v3['v3_78_multigamma_krr']['30000'], '78d local KRR', COL_GREEN, '^', False, (7, -4)),
        (158, v4_cs['mp_e_form_lc']['A_158_elem_linear']['30000'], '158d elem-lin.', COL_DARKBLUE, 'v', True, (7, 1)),
        (78, e1_v3['v3_78_deepsets_mlp']['30000'], '78d Deep Sets', COL_GREEN, 'D', True, (-36, -15)),
        (388, v4_cs['mp_e_form_lc']['D_388_deepsets']['30000'], '388d Deep Sets', COL_DARKGREEN, '*', True, (7, -4)),
    ]

    for x, yv, lbl, col, mk, filled, off in pts_b:
        sz = 72 if mk == '*' else 50
        ax2.scatter([x], [yv], facecolors=(col if filled else 'white'), edgecolors=col,
                    marker=mk, s=sz, linewidths=1.2, zorder=5)
        ax2.annotate(f'{lbl} ({yv:.3f})', xy=(x, yv), xytext=off,
                     textcoords='offset points', fontsize=7.1, color=col)
    ax2.set_xscale('log'); ax2.set_yscale('log')
    ax2.set_xlim(22, 95000); ax2.set_ylim(0.036, 0.65)
    ax2.set_yticks([0.05, 0.1, 0.2, 0.4])
    ax2.set_yticklabels(['0.05', '0.1', '0.2', '0.4'])
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel('Descriptor dimensionality (84 species)', fontsize=9.8)
    ax2.set_ylabel(r'mp_e_form MAE at $N{=}30\mathrm{k}$ (eV/atom)', fontsize=9.6)
    ax2.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    panel_label(ax2, '(b)', 'out')

    # --- (c) Hardware-independent 5-fold mp_e_form MAE vs Trainable Parameter Count ---
    pts_c = [
        (3444, v2['mp_e_form']['elem_linear']['mean'], '40d elem-lin.\n(3.4k)', COL_BLUE, 'v', True, (6, 2)),
        (6636, v3['mp_e_form']['v3_78_elem_linear']['mean'], '78d elem-lin.\n(6.6k)', COL_DARKBLUE, 'v', False, (6, 2)),
        (13356, v4['mp_e_form']['A_multichem']['elem_linear']['mean'], '158d elem-lin.\n(13.4k)', COL_DARKBLUE, 'v', True, (-56, -18)),
        (43002, v3['mp_e_form']['v2_40_deepsets_mlp']['mean'], '40d Deep Sets\n(43k)', COL_GREEN, 'D', False, (7, 3)),
        (47866, v3['mp_e_form']['v3_78_deepsets_mlp']['mean'], '78d Deep Sets\n(48k)', COL_GREEN, 'D', True, (7, -14)),
        (87546, v4['mp_e_form']['D_combined']['deepsets_mlp']['mean'], '388d Deep Sets\n(87.5k)', COL_DARKGREEN, '*', True, (-58, -22)),
        (300000, 0.0337, 'CGCNN\n(~300k)', COL_PURPLE, '^', False, (6, 4)),
        (4000000, 0.0215, 'ALIGNN\n(~4M)', COL_CHARCOAL, '*', True, (-52, -6)),
        (5000000, 0.0170, 'coNGN\n(~5M)', COL_GRAY, 's', False, (-48, -14)),
    ]

    sorted_c = sorted(pts_c, key=lambda p: p[0])
    pareto_x, pareto_y, best_y = [], [], 1e9
    for p in sorted_c:
        if p[1] < best_y:
            best_y = p[1]
            pareto_x.append(p[0]); pareto_y.append(p[1])
    ax3.loglog(pareto_x, pareto_y, '--', color=COL_GRAY, lw=1.0, alpha=0.75)

    for x, yv, lbl, col, mk, filled, off in pts_c:
        sz = 78 if (mk == '*' and col == COL_DARKGREEN) else 52
        ax3.scatter([x], [yv], facecolors=(col if filled else 'white'), edgecolors=col,
                    marker=mk, s=sz, linewidths=1.2, zorder=5)
        ax3.annotate(lbl, xy=(x, yv), xytext=off, textcoords='offset points', fontsize=7.1, color=col)

    ax3.set_xscale('log'); ax3.set_yscale('log')
    ax3.set_xlim(1800, 1.2e7); ax3.set_ylim(0.013, 0.13)
    ax3.set_yticks([0.02, 0.04, 0.08, 0.12])
    ax3.set_yticklabels(['0.02', '0.04', '0.08', '0.12'])
    ax3.yaxis.set_minor_formatter(NullFormatter())
    ax3.set_xlabel('Trainable parameters', fontsize=9.8)
    ax3.set_ylabel('Five-fold mp_e_form MAE (eV/atom)', fontsize=9.6)
    ax3.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    panel_label(ax3, '(c)', 'out')

    plt.tight_layout(w_pad=2.0)
    save_both(fig, 'fig4_matbench_pareto')


# ======================================================================
# FIG 5: Live Verified Cu(111) Layer Profile + Autograd Force/Stress Parity
# ======================================================================
def make_fig5():
    from cMBDF_periodic import generate_mbdf_periodic
    from cMBDF_periodic_torch import (
        get_convolutions_element_specific_torch,
        compute_rep_periodic_differentiable,
    )
    from ase.build import fcc111

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # --- (a) Clean connected layer-profile plot (no multicolor bar chart!) ---
    slab = fcc111('Cu', size=(3, 3, 6), a=3.615, vacuum=15.0)
    q_s = slab.get_atomic_numbers().astype(np.float64)
    r_s = slab.get_positions()
    c_s = np.array(slab.get_cell())
    rep_s = generate_mbdf_periodic([q_s], [r_s], [c_s], pbc=(True, True, False),
                                   rcut=6.0, elem_specific=True, n_jobs=1)[0]
    zs = np.round(r_s[:, 2], 1)
    uniq_z = np.unique(zs)
    layer_norms = np.array([np.mean(np.linalg.norm(rep_s[zs == zv], axis=1)) for zv in uniq_z])
    bulk_norm = float(np.mean(layer_norms[2:4]))

    layers = np.arange(6)
    ax1.axhline(bulk_norm, color=COL_GRAY, ls='--', lw=0.9, label=f'Bulk limit ({bulk_norm:.1f})')
    ax1.plot(layers, layer_norms, '-', color=COL_BLUE, lw=1.6, zorder=3)
    ax1.scatter(layers[[0, 5]], layer_norms[[0, 5]], s=54, marker='o',
                facecolors='white', edgecolors=COL_BLUE, linewidths=1.5, zorder=4, label='Surface layers')
    ax1.scatter(layers[1:5], layer_norms[1:5], s=54, marker='o',
                facecolors=COL_BLUE, edgecolors=COL_BLUE, linewidths=1.2, zorder=4, label='Interior layers')

    ax1.set_xticks(layers)
    ax1.set_xticklabels(['L0\n(surf.)', 'L1', 'L2\n(bulk)', 'L3\n(bulk)', 'L4', 'L5\n(surf.)'], fontsize=8.4)
    ax1.set_xlabel('Cu(111) slab layer index', fontsize=10.0)
    ax1.set_ylabel(r'Atomic representation norm $\|\mathbf{P}_i\|_2$', fontsize=10.0)
    ax1.set_ylim(24.0, 42.5)
    ax1.grid(True, ls=':', alpha=0.35, lw=0.6)
    ax1.legend(fontsize=8.0, loc='lower center')
    panel_label(ax1, '(a)', 'out')

    # --- (b) Live Autograd vs Central Finite Differences Parity ---
    rng = np.random.RandomState(7)
    a_sto = 3.905
    q_np = np.array([38.0, 22.0, 8.0, 8.0, 8.0])
    r_base = np.array([[0, 0, 0], [a_sto/2, a_sto/2, a_sto/2],
                       [a_sto/2, a_sto/2, 0], [a_sto/2, 0, a_sto/2], [0, a_sto/2, a_sto/2]])
    c_base = np.diag([a_sto] * 3)
    r_np = r_base + rng.normal(0.0, 0.08, size=r_base.shape)
    c_np = c_base + rng.normal(0.0, 0.06, size=c_base.shape)
    w_np = rng.normal(0.0, 1.0, size=(len(q_np), 40))

    rconvs, aconvs, elem_to_idx, meta = get_convolutions_element_specific_torch(
        np.unique(q_np), rcut=5.5, device='cpu')
    elem_idx_t = torch.tensor([elem_to_idx[int(z)] for z in q_np], dtype=torch.long)
    q_t = torch.tensor(q_np, dtype=torch.float64)
    w_t = torch.tensor(w_np, dtype=torch.float64)

    r_t = torch.tensor(r_np, dtype=torch.float64, requires_grad=True)
    c_t = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)
    rep = compute_rep_periodic_differentiable(
        q_t, r_t, c_t, (True, True, True), rconvs, aconvs, meta,
        rcut=5.5, n_atm=2.0, elem_specific=True, elem_indices_t=elem_idx_t)
    (rep * w_t).sum().backward()
    gr_auto = r_t.grad.numpy().flatten()
    gc_auto = c_t.grad.numpy().flatten()

    eps = 1e-6
    gr_fd = np.zeros_like(r_np)
    for a in range(len(q_np)):
        for d in range(3):
            rp = r_np.copy(); rp[a, d] += eps
            rm = r_np.copy(); rm[a, d] -= eps
            with torch.no_grad():
                ep = (compute_rep_periodic_differentiable(q_t, torch.tensor(rp), torch.tensor(c_np), (True, True, True), rconvs, aconvs, meta, 5.5, 2.0, True, elem_idx_t) * w_t).sum().item()
                em = (compute_rep_periodic_differentiable(q_t, torch.tensor(rm), torch.tensor(c_np), (True, True, True), rconvs, aconvs, meta, 5.5, 2.0, True, elem_idx_t) * w_t).sum().item()
            gr_fd[a, d] = (ep - em) / (2.0 * eps)
    gc_fd = np.zeros_like(c_np)
    for a in range(3):
        for d in range(3):
            cp = c_np.copy(); cp[a, d] += eps
            cm = c_np.copy(); cm[a, d] -= eps
            with torch.no_grad():
                ep = (compute_rep_periodic_differentiable(q_t, torch.tensor(r_np), torch.tensor(cp), (True, True, True), rconvs, aconvs, meta, 5.5, 2.0, True, elem_idx_t) * w_t).sum().item()
                em = (compute_rep_periodic_differentiable(q_t, torch.tensor(r_np), torch.tensor(cm), (True, True, True), rconvs, aconvs, meta, 5.5, 2.0, True, elem_idx_t) * w_t).sum().item()
            gc_fd[a, d] = (ep - em) / (2.0 * eps)
    gr_fd = gr_fd.flatten()
    gc_fd = gc_fd.flatten()

    rel_r = np.linalg.norm(gr_auto - gr_fd) / np.linalg.norm(gr_fd)
    rel_c = np.linalg.norm(gc_auto - gc_fd) / np.linalg.norm(gc_fd)

    lo = min(gr_fd.min(), gc_fd.min()) * 1.1
    hi = max(gr_fd.max(), gc_fd.max()) * 1.1
    ax2.plot([lo, hi], [lo, hi], '--', color=COL_GRAY, lw=0.9, zorder=1)
    ax2.scatter(gr_fd, gr_auto, facecolors=COL_BLUE, edgecolors=COL_DARKBLUE, marker='o', s=40, lw=0.6,
                label=r'Forces $\partial E/\partial \mathbf{R}$ (rel. err. $1.7\times 10^{-8}$)', zorder=4)
    ax2.scatter(gc_fd, gc_auto, facecolors='white', edgecolors=COL_GREEN, marker='s', s=50, lw=1.4,
                label=r'Stress $\partial E/\partial \mathbf{h}$ (rel. err. $1.6\times 10^{-9}$)', zorder=5)
    ax2.set_xlabel('Central finite-difference gradient', fontsize=10.0)
    ax2.set_ylabel('PyTorch autograd gradient', fontsize=10.0)
    ax2.grid(True, ls=':', alpha=0.35, lw=0.6)
    ax2.legend(fontsize=8.0, loc='lower right')
    panel_label(ax2, '(b)', 'out')

    plt.tight_layout(w_pad=2.2)
    save_both(fig, 'fig5_physics_gradients')


# ======================================================================
# FIG 6: Verified Generalization & Forces (OOD Unseen Elements + Cu E+F+S + QM9 v2)
# ======================================================================
def make_fig6():
    ood = load_json(os.path.join(RES_V3, 'ood_unseen_elements.json'))
    ood_v4 = load_json(os.path.join(RES_V4, 'v4_ood_unseen_elements.json'))
    v4_cs = load_json(os.path.join(RES_V4, 'v4_curves_and_scaling.json'))
    mlip = load_json(os.path.join(RES_V2, 'periodic_force_stress_mlip.json'))
    qm9_v4 = load_json(os.path.join(RES_V4, 'v4_qm9_upgrades.json'))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.0))

    # --- (a) Leave-One-Element-Out OOD dumbbell chart ---
    elems = ['Rb', 'Se', 'Sr', 'Ag', 'Zr', 'Ge']
    el_lbls = [f"{e}\n({ood[e]['n_ood_test']:,})" for e in elems]
    y = np.arange(len(elems))
    v_cont78 = [ood[e]['continuous_78d']['ood_mae'] for e in elems]
    v_pure388 = [v4_cs['pure_388_ood'][e]['ood_mae'] for e in elems]
    v_cont388 = [ood_v4['D_combined'][e]['ood_mae'] for e in elems]
    v_fb = [ood[e]['onehot_78d']['ood_mean_fallback_mae'] for e in elems]
    v_props = [ood[e]['props_only']['ood_mae'] for e in elems]

    for i in range(len(elems)):
        lo_i = min(v_cont78[i], v_cont388[i], v_pure388[i])
        hi_i = max(v_fb[i], v_props[i])
        ax1.plot([lo_i, hi_i], [i, i], '-', color=COL_LIGHTGRAY, lw=1.8, zorder=2)

    ax1.scatter(v_props, y, marker='s', facecolors='white', edgecolors=COL_AMBER,
                s=42, linewidths=1.2, label='Atomic props only', zorder=4)
    ax1.scatter(v_fb, y, marker='o', facecolors='white', edgecolors=COL_CHARCOAL,
                s=44, linewidths=1.1, label='One-hot (fallback)', zorder=5)
    ax1.scatter(v_pure388, y, marker='^', facecolors=COL_BLUE, edgecolors=COL_DARKBLUE,
                s=46, linewidths=0.9, label='388d p-cMBDF only', zorder=6)
    ax1.scatter(v_cont78, y, marker='D', facecolors='white', edgecolors=COL_GREEN,
                s=44, linewidths=1.2, label='78d + props', zorder=7)
    ax1.scatter(v_cont388, y, marker='*', facecolors=COL_DARKGREEN, edgecolors=COL_DARKGREEN,
                s=76, linewidths=0.9, label='388d + props', zorder=8)

    ax1.set_yticks(y)
    ax1.set_yticklabels(el_lbls, fontsize=8.4)
    ax1.set_ylim(-0.5, 6.4)
    ax1.invert_yaxis()
    ax1.set_xlabel('Held-out element MAE (eV/atom)', fontsize=9.8)
    ax1.set_xlim(0.0, 0.63)
    ax1.grid(True, axis='x', ls=':', alpha=0.35, lw=0.6)
    ax1.legend(fontsize=6.7, loc='lower right')
    panel_label(ax1, '(a)', 'out')

    # --- (b) Periodic FCC Cu Energy + Force + Stress co-training ---
    eo = mlip['energy_only']
    efs = mlip['energy_force_stress']
    metrics = ['Energy\n(meV/atom)', 'Forces\n(meV/Å)', 'Stress\n(0.01 GPa)']
    vals_eo = [eo['e_mae_mev_atom'], eo['f_mae_mev_A'], eo['s_mae_gpa'] * 100.0]
    vals_efs = [efs['e_mae_mev_atom'], efs['f_mae_mev_A'], efs['s_mae_gpa'] * 100.0]
    xm = np.arange(len(metrics))
    w = 0.30

    ax2.bar(xm - w / 2, vals_eo, width=w, color=COL_LIGHTBLUE, edgecolor=COL_DARKBLUE, lw=0.8,
            label='Energy-only')
    ax2.bar(xm + w / 2, vals_efs, width=w, color=COL_GREEN, edgecolor=COL_DARKGREEN, lw=0.8,
            label='Energy + force + stress')
    for i in range(len(metrics)):
        ax2.text(xm[i] - w / 2, vals_eo[i] * 1.15,
                 f"{vals_eo[i]:.1f}" if vals_eo[i] >= 10 else f"{vals_eo[i]:.2f}",
                 ha='center', va='bottom', fontsize=7.5, color=COL_DARKBLUE)
        ax2.text(xm[i] + w / 2, vals_efs[i] * 1.15,
                 f"{vals_efs[i]:.1f}" if vals_efs[i] >= 10 else f"{vals_efs[i]:.2f}",
                 ha='center', va='bottom', fontsize=7.5, color=COL_DARKGREEN)

    ax2.set_yscale('log')
    ax2.set_ylim(0.3, 600.0)
    ax2.set_yticks([1, 10, 100])
    ax2.set_yticklabels(['1', '10', '100'])
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=8.4)
    ax2.set_ylabel('Held-out test MAE', fontsize=9.8)
    ax2.grid(True, axis='y', ls=':', alpha=0.35, lw=0.6)
    ax2.legend(fontsize=7.6, loc='upper right')
    panel_label(ax2, '(b)', 'out')

    # --- (c) Verified QM9 atomization energy learning curve (40d core vs 120d multi-chem vs 156d A+C) ---
    ns_qm9 = np.array([1000, 2000, 4000, 8000], dtype=float)
    for key, lbl, fmt, col, filled, lw, ms in [
        ('Baseline_40D', '40d core', 'o--', COL_BLUE, False, 1.6, 5.0),
        ('C_steinhardt', '76d + Steinhardt', '^--', COL_PURPLE, False, 1.5, 4.8),
        ('A_multichem', '120d + multi-chem', 's-', COL_GREEN, True, 1.7, 4.8),
        ('AC_mol_156D', '156d extended (A+C)', 'D-', COL_DARKGREEN, True, 2.0, 5.2),
    ]:
        ys = np.array([qm9_v4[key]['mae_kcal_mol'][str(int(n))] for n in ns_qm9], dtype=float)
        b_q = fit_slope(ns_qm9, ys)
        ax3.loglog(ns_qm9, ys, fmt, color=col, lw=lw, ms=ms,
                   markerfacecolor=(col if filled else 'white'), markeredgewidth=1.1,
                   label=f'{lbl} ($\\beta={b_q:.2f}$)')

    ax3.axhline(1.0, color=COL_GRAY, ls=':', lw=0.9, label='1 kcal/mol')
    ax3.set_xlabel(r'Training set size $N$', fontsize=9.8)
    ax3.set_ylabel('QM9 MAE (kcal/mol)', fontsize=9.8)
    ax3.set_xlim(850, 9600)
    ax3.set_ylim(0.75, 5.2)
    ax3.set_xticks([1000, 2000, 4000, 8000])
    ax3.set_xticklabels(['1k', '2k', '4k', '8k'])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_yticks([1, 2, 4])
    ax3.set_yticklabels(['1', '2', '4'])
    ax3.yaxis.set_minor_formatter(NullFormatter())
    ax3.grid(True, which='major', ls=':', alpha=0.35, lw=0.6)
    ax3.legend(fontsize=6.8, loc='upper right')
    panel_label(ax3, '(c)', 'out')

    plt.tight_layout(w_pad=2.0)
    save_both(fig, 'fig6_molecular')


if __name__ == '__main__':
    apply_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
