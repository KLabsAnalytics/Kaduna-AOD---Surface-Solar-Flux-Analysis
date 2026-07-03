"""Shared plotting utilities."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PLT_STYLE = {
    'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.grid':True,'grid.alpha':0.35,'grid.linestyle':'--',
    'axes.labelsize':11,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'figure.dpi':150,
    'figure.autolayout': True, 'figure.constrained_layout.use': True,
}
plt.rcParams.update(PLT_STYLE)

C_AOD, C_SSRD, C_ARE = '#E05A2B', '#2166AC', '#762A83'
SEASON_PAL = {'DJF':'#91BFDB','MAM':'#FC8D59','JJA':'#1A9850','SON':'#D9BF0D'}
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

def shade_monsoon(ax, df):
    for yr in df['date'].dt.year.unique():
        ax.axvspan(
            __import__('pandas').Timestamp(f'{yr}-06-01'),
            __import__('pandas').Timestamp(f'{yr}-09-01'),
            color='#4575B4', alpha=0.07, lw=0
        )

def save_fig(fig, path, dpi=150):
    try:
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    except Exception:
        fig.subplots_adjust(top=0.90, left=0.07, right=0.98, bottom=0.08,
                            hspace=0.35, wspace=0.25)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
