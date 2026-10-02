import numpy as np
import matplotlib.pyplot as plt
from getdist import plots
from getdist.types import empty_dict
from matplotlib.ticker import MaxNLocator

from cosmo_toolbox.inference.chain import Chain


def plot_triangle(chains, bestfits='argmax', bestfits2=None, params=None, truths=None, colors=None, labels=None, title=None, param_limits=empty_dict, save_fn=None, return_g=False):
    if not isinstance(chains, list):
        chains = [chains]

    if not isinstance(truths, list):
        truths = [truths for chain in chains]

    if (not isinstance(bestfits, str)) and (not isinstance(bestfits, list)):
        bestfits = [bestfits for chain in chains]

    if (not isinstance(bestfits2, str)) and (not isinstance(bestfits2, list)):
            bestfits2 = [bestfits2 for chain in chains]

    params = chains[0].names if params is None else params

    chains_getdist = []
    for chain in chains:
        if isinstance(chain, Chain):
            chains_getdist.append(Chain.to_getdist(chain, params=params))
        else:
            chains_getdist.append(chain)

    if labels is None:
        labels = [None for chain in chains]

    if colors is None:
        colors = ['#808080', '#e03423', '#2377e1']

    width_inch = max(min(len(params), 10), 4.8)
    g = plots.get_single_plotter(width_inch=width_inch, scaling=False, ratio=1)
    g.settings.axis_marker_lw = 1.0
    g.settings.axis_marker_ls = "--"
    g.settings.title_limit_labels = False
    g.settings.axis_marker_color = "k"
    g.settings.legend_colored_text = True
    g.settings.figure_legend_frame = False
    g.settings.figure_legend_ncol = 1
    g.settings.linewidth_contour = 1.0
    g.settings.alpha_filled_add = 0.7
    g.settings.alpha_factor_contour_lines = 1
    g.settings.alpha_factor_contour_lines = 1
    g.settings.axis_tick_x_rotation = 45
    g.settings.axis_tick_max_labels
    #g.settings.solid_colors = colors
    #g.settings.line_styles = g.settings.solid_colors
    g.triangle_plot(chains_getdist, params, legend_labels=labels, legend_loc='upper right', filled=True, colors=colors, contour_colors=colors, param_limits=param_limits)

    for k, chain in enumerate(chains):
        finished = []
        ax_idx = 0
        if isinstance(bestfits, str):
            bestfit = chain.get_bestfit(stat=bestfits, names=params)
        elif isinstance(bestfits, list):
            bestfit = bestfits[k]
        if isinstance(bestfits2, str):
            bestfit2 = chain.get_bestfit(stat=bestfits2, names=params)
        elif isinstance(bestfits2, list):
            bestfit2 = bestfits2[k]
        print('bestfit', bestfit)
        if bestfit is not None:
            for i, param1 in enumerate(params):
                for j, param2 in enumerate(params[::-1]):
                    if param2 in finished: continue
                    if param1 != param2:
                        g.fig.axes[ax_idx].plot(bestfit[param1], bestfit[param2],
                                                marker='*', color=colors[k], ms=6, mew=0.9, mfc='white', alpha=0.7)
                        if bestfit2 is not None:
                            g.fig.axes[ax_idx].plot(bestfit2[param1], bestfit2[param2],
                                                    marker='v', color=colors[k], ms=6, mew=0.9, mfc='white', alpha=0.7)
                    if truths[k] is not None:
                        if param1 in list(truths[k].keys()):
                                g.fig.axes[ax_idx].axvline(truths[k][param1], color=colors[k], lw=0.7, ls='--')
                        if (param1 != param2) and (param2 in list(truths[k].keys())):
                            g.fig.axes[ax_idx].axhline(truths[k][param2], color=colors[k], lw=0.7, ls='--')
                    #g.fig.axes[ax_idx].xaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))
                    #g.fig.axes[ax_idx].yaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))
                    ax_idx += 1
                finished.append(param1)
    plt.gcf().align_labels()
    plt.suptitle(title, fontsize=14)
    if save_fn is not None:
        plt.savefig(save_fn, bbox_inches='tight', dpi=300)
    if return_g:
        return plt.gcf(), plt.gca(), g
    return plt.gcf(), plt.gca()


def plot_bestfit(s, xiell, std=None, model=None, labels=None, ells=(0, 2, 4), color='C0', axes=None, note=None, save_fn=None):
    nells = len(ells)

    if std is None:
        std = [np.nan for ell in ells]

    if labels is None:
        labels = [None, None]

    if axes is None:
        fig, axes = plt.subplots(2, 3, figsize=(3*nells, 3.5), sharey=False, sharex=True, gridspec_kw={'height_ratios': (3, 1)})
    else:
        fig = plt.gcf()

    for ill, ell in enumerate(ells):
        axes[0][ill].errorbar(s, s**2*xiell[ill], s**2*std[ill], c=color, marker="o", ls='', ms=3, elinewidth=0.9, markeredgewidth=0.9, mfc='white', label=labels[0])
        if model is not None:
            axes[0][ill].plot(s, s**2*model[ill], c=color, ls='-', label=labels[1])
            axes[1][ill].plot(s, (model[ill] - xiell[ill])/std[ill], c=color)
        s_pad = np.geomspace(0.9*min(s), 1.1*max(s), 10)
        axes[1][ill].fill_between(s_pad, -1, 1, facecolor='lightgrey', edgecolor=None, alpha=0.5)
        axes[0][ill].set_xscale('log')
        axes[1][ill].set_xlabel(r'$s \, [h^{-1} \mathrm{Mpc}]$')
        axes[1][ill].set_ylim((-2, 2))
        axes[0][ill].set_title(r'$\ell = {}$'.format(ell))
        axes[0][ill].set_xmargin(0)
        axes[1][ill].set_xmargin(0)
    if note is not None:
        axes[0][0].annotate(note, (0.4, 0.1), xycoords='axes fraction', fontsize=12)
    axes[0][0].set_ylabel(r'$s^2 \xi_{\ell}(s) \, [h^{-2} \mathrm{Mpc}^2]$')
    axes[1][0].set_ylabel(r'$\Delta \xi_{\ell} / \sigma$')
    axes[0][0].legend()
    fig.align_ylabels()
    plt.tight_layout()
    plt.subplots_adjust(wspace=0.15, hspace=0.1)
    if save_fn is not None:
        plt.savefig(save_fn, dpi=300)
    return fig, axes