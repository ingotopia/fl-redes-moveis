"""Shared scientific plotting style (British English labels, accessible colours, vector output).

Colour
------
Categorical colours come from the Okabe-Ito palette (Okabe & Ito, 2008), in a
fixed slot order that passed an adjacent-pair colour-vision check (deutan,
protan and tritan separation above the 8 OKLab threshold). Yellow is not used
because of its low contrast on white, and black is reserved for observed data
and reference lines. Orange, sky blue and reddish purple stay below a 3:1
contrast ratio against white, so **every series is also identified by its
line style and marker**, lines are at least 1.5 pt wide, a legend is always
present for two or more series, and every figure is exported with a CSV table
of the plotted values. Following Crameri, Shephard & Heron (2020), no rainbow
maps are used and colour never encodes order or rank: each model, scenario and
policy keeps the same style in every figure.

Typography
----------
Serif STIX fonts and STIX mathtext match LaTeX documents set in Times-like
faces; text is embedded as TrueType (``pdf.fonttype = 42``) so it stays
selectable. ``use_style(usetex=True)`` switches to a local LaTeX installation.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib as mpl
import matplotlib.pyplot as plt

#: Okabe-Ito colours (hex) by name.
OKABE_ITO: Mapping[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

#: Validated categorical slot order (yellow excluded, black reserved).
CATEGORICAL_ORDER: tuple[str, ...] = (
    OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["bluish_green"],
    OKABE_ITO["vermillion"], OKABE_ITO["sky_blue"], OKABE_ITO["reddish_purple"],
)
LINE_STYLES: tuple = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)))
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")

OBSERVED_STYLE = {"color": OKABE_ITO["black"], "linestyle": "-", "linewidth": 0.9, "label": "Observed arrivals"}
REFERENCE_LINE = {"color": "#555555", "linestyle": (0, (1, 2)), "linewidth": 0.9}


def _style(slot: int, label: str, *, linestyle=None, marker=None, filled: bool = True) -> dict:
    colour = CATEGORICAL_ORDER[slot]
    return {
        "color": colour,
        "linestyle": LINE_STYLES[slot] if linestyle is None else linestyle,
        "marker": MARKERS[slot] if marker is None else marker,
        "markerfacecolor": colour if filled else "white",
        "markeredgecolor": colour,
        "label": label,
    }


#: One fixed style per forecasting model; frozen variants are dashed with hollow markers.
MODEL_STYLES: Mapping[str, dict] = {
    "mlp_fedavg_updated": _style(0, "MLP FedAvg (updated)", linestyle="-"),
    "mlp_fedavg_frozen": _style(0, "MLP FedAvg (frozen)", linestyle="--", filled=False),
    "ridge_fedavg_updated": _style(1, "Ridge FedAvg (updated)", linestyle="-"),
    "ridge_fedavg_frozen": _style(1, "Ridge FedAvg (frozen)", linestyle="--", filled=False),
    "ingarch_linear_frozen": _style(2, "INGARCH linear (training fit)"),
    "persistence": _style(3, "Persistence"),
    "historical_mean": _style(4, "Historical mean"),
    "ingarch_nonlinear_frozen": _style(5, "INGARCH nonlinear (training fit)"),
}

#: Aliases used by historical tables (notebooks 06-16).
MODEL_ALIASES: Mapping[str, str] = {
    "mlp": "mlp_fedavg_frozen", "ridge": "ridge_fedavg_frozen",
    "MLP": "mlp_fedavg_frozen", "Ridge": "ridge_fedavg_frozen", "RIDGE": "ridge_fedavg_frozen",
}

POLICY_STYLES: Mapping[str, dict] = {
    "fixed_priority": _style(0, "Fixed priority"),
    "round_robin": _style(1, "Round-robin"),
    "longest_queue_first": _style(2, "Longest queue first"),
    "static_equal_share": _style(3, "Static equal share"),
}

SCENARIO_STYLES: Mapping[str, dict] = {
    "stationary": _style(0, "Stationary (γ = 0)"),
    "gradual": _style(1, "Gradual drift"),
    "abrupt": _style(3, "Abrupt change"),
}

#: Arrival sources of the buffer simulation (notebook 18). The project traffic keeps the
#: colours of its scenarios; validated as a set (all pairs) with the dataviz palette checker.
ARRIVAL_SOURCE_STYLES: Mapping[str, dict] = {
    "constant": _style(2, "Constant rate"),
    "poisson": _style(4, "Poisson"),
    "project_stationary": _style(0, "Project traffic, stationary"),
    "project_abrupt": _style(3, "Project traffic, abrupt change"),
}

USER_STYLES: Mapping[int, dict] = {
    1: _style(0, "User 1"), 2: _style(1, "User 2"), 3: _style(2, "User 3"),
}

#: Figure widths in inches (IEEE-style single and double columns).
WIDTHS = {"single": 3.5, "double": 7.16}


def style_rc(*, usetex: bool = False, base_size: float = 8.0) -> dict:
    """rcParams for publication figures."""

    rc = {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#111111",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.grid": True,
        "grid.color": "#B0B0B0",
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2.5,
        # Colour and line style cycle together; markers are added explicitly through the
        # style registries so that dense time series are not cluttered.
        "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL_ORDER), linestyle=list(LINE_STYLES)),
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    }
    if usetex:
        rc.update({"text.usetex": True, "font.serif": ["Times"],
                   "text.latex.preamble": r"\usepackage{amsmath}\usepackage{newtxtext,newtxmath}"})
    return rc


def use_style(*, usetex: bool = False, base_size: float = 8.0) -> None:
    """Apply the project style globally (call once at the top of a notebook)."""

    mpl.rcParams.update(style_rc(usetex=usetex, base_size=base_size))


@contextmanager
def styled(*, usetex: bool = False, base_size: float = 8.0):
    with mpl.rc_context(style_rc(usetex=usetex, base_size=base_size)):
        yield


def figure(width: str | float = "single", aspect: float = 0.62, nrows: int = 1, ncols: int = 1, **kwargs):
    """Create a figure of a standard width; ``aspect`` is height / width for the whole figure."""

    inches = WIDTHS[width] if isinstance(width, str) else float(width)
    return plt.subplots(nrows, ncols, figsize=(inches, inches * aspect), constrained_layout=True, **kwargs)


def model_style(name: str, **overrides) -> dict:
    key = MODEL_ALIASES.get(name, name)
    if key not in MODEL_STYLES:
        raise KeyError(f"No registered style for model {name!r}")
    return {**MODEL_STYLES[key], **overrides}


def policy_style(name: str, **overrides) -> dict:
    return {**POLICY_STYLES[name], **overrides}


def save_figure(fig, stem: Path | str, *, formats: Iterable[str] = ("pdf", "png"), dpi: int = 300,
                data=None) -> list[Path]:
    """Save ``fig`` as vector PDF (and optional high-resolution PNG); optionally a CSV of the data.

    ``data`` may be a pandas DataFrame holding the plotted values; it is
    written beside the figure as ``<stem>.csv`` (the table view of the figure).
    """

    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        # No creation date in PDFs, so that an unchanged figure gives identical bytes on re-execution.
        metadata = {"Creator": "fl_downlink.plotting", "CreationDate": None} if fmt == "pdf" else None
        fig.savefig(path, dpi=dpi if fmt != "pdf" else None, metadata=metadata)
        written.append(path)
    if data is not None:
        csv_path = stem.with_suffix(".csv")
        data.to_csv(csv_path, index=False)
        written.append(csv_path)
    return written


def legend_below(fig, ncol: int = 3, **kwargs):
    """Single legend band below all axes (constrained layout reserves the space)."""

    handles, labels = [], []
    for ax in fig.axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels and not label.startswith("_"):
                handles.append(handle)
                labels.append(label)
    return fig.legend(handles, labels, loc="outside lower center", ncol=ncol, **kwargs)
