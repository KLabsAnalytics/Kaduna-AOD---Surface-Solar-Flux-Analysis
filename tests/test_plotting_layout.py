import matplotlib
matplotlib.use('Agg')

from src.utils import plotting


def test_plotting_layout_is_enabled():
    assert plotting.plt.rcParams['figure.autolayout'] is True
    assert plotting.plt.rcParams['figure.constrained_layout.use'] is True
