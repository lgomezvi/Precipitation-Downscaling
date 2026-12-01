"""Standard figures (CLAUDE.md sections 8). Owner: T1, extended by later tickets."""


def plot_panels(era5, preds: dict, truth, times, out_path=None):
    """ERA5 / model(s) / PARDIG side by side for a few hours."""
    raise NotImplementedError


def plot_members(members, truth, out_path=None):
    """Several ensemble members next to the truth."""
    raise NotImplementedError


def plot_spectra(metrics_list, out_path=None):
    """Power spectra from metrics JSONs."""
    raise NotImplementedError
