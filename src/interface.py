"""Look of the local examination app: theme, evidence scale, and result summary."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from .forensic_report import likelihood_ratio

CSS_PATH = Path(__file__).with_name("interface.css")
# The page is designed as a printed laboratory sheet, so it stays light whatever the system theme.
FORCE_LIGHT = "() => document.body.classList.remove('dark')"
SCALE_LIMIT = 6  # The evidence scale runs from 1:10^6 to 10^6:1; stronger values sit at its ends.
TICKS = ((-6, "1,000,000×"), (-3, "1,000×"), (0, "Even"), (3, "1,000×"), (6, "1,000,000×"))
MARK = (
    '<svg class="mark" viewBox="0 0 28 28" aria-hidden="true"><path d="M3 11v6M7.4 7v14M11.8 3v22M16.2 9v10M20.6 5.5v17M25 11.5v5"'
    ' fill="none" stroke="currentColor" stroke-width="2.4"/></svg>'
)


def build_theme() -> gr.themes.Base:
    """Return black and white Gradio colors with soft grey panels and no shadows."""
    values = {
        "body_background_fill": "#ffffff", "body_text_color": "#0a0a0a", "body_text_color_subdued": "#5c6066",
        "block_background_fill": "#f5f5f7", "block_border_color": "#dfe3e8", "block_border_width": "1px",
        "block_shadow": "none", "block_label_background_fill": "#f5f5f7", "block_label_text_color": "#3d4147",
        "block_label_border_width": "0px", "block_title_text_color": "#0a0a0a", "border_color_primary": "#dfe3e8",
        "background_fill_primary": "#ffffff", "background_fill_secondary": "#f7f8fa",
        "button_primary_background_fill": "#141414", "button_primary_background_fill_hover": "#33373d",
        "button_primary_text_color": "#ffffff", "button_primary_border_color": "#141414",
        "button_secondary_background_fill": "#ffffff", "button_secondary_text_color": "#0a0a0a",
        "checkbox_background_color": "#ffffff", "checkbox_background_color_selected": "#141414",
        "checkbox_border_color": "#80868e", "checkbox_border_color_selected": "#141414",
        "checkbox_label_background_fill": "#ffffff", "color_accent": "#1d5fbf", "color_accent_soft": "#edf2fa",
        "input_background_fill": "#ffffff", "table_even_background_fill": "#ffffff",
        "table_odd_background_fill": "#ffffff", "table_border_color": "#eceff2", "table_text_color": "#0a0a0a",
    }
    theme = gr.themes.Base(
        primary_hue="blue", neutral_hue="gray", radius_size="sm",
        font=[gr.themes.GoogleFont("Geist", weights=(400, 500, 600, 700)), "Segoe UI", "system-ui", "sans-serif"],
    )
    known = set(dir(theme))
    values.update({f"{name}_dark": value for name, value in values.items() if f"{name}_dark" in known})
    return theme.set(**values)


def header(training_data: str) -> str:
    """Name the product, its job, and the data behind its detectors."""
    return (
        f'<header class="masthead">{MARK}<div><h1>Forensic Audio Comparison</h1>'
        f"<p>Checks one voice recording for signs of synthetic speech. Training data: {escape(training_data)}</p>"
        "</div></header>"
    )


def _position(log10_lr: float) -> float:
    limited = max(-SCALE_LIMIT, min(SCALE_LIMIT, log10_lr))
    return 50 + 50 * limited / SCALE_LIMIT


def _strength(log10_lr: float) -> str:
    """Describe a likelihood ratio by its size and the side it supports."""
    side = "spoof" if log10_lr >= 0 else "genuine"
    size = abs(log10_lr)
    if size > SCALE_LIMIT:
        return f"over 1,000,000× toward {side}"
    ratio = 10**size
    return f"{ratio:,.0f}× toward {side}" if ratio >= 10 else f"{ratio:.1f}× toward {side}"


def evidence_panel(
    names: Mapping[str, str],
    calibration: Mapping[str, Any],
    scores: Sequence[float] | None = None,
    simulated: bool = False,
) -> str:
    """Draw every detector on one calibrated scale, with its own decision threshold."""
    rows, flagged = [], 0
    for index, (key, name) in enumerate(names.items()):
        settings = calibration[key]
        cut = likelihood_ratio(settings["threshold"], settings["lr_calibration"])[1] / math.log(10)
        marker, reading = "", '<span class="reading">Not analyzed</span>'
        if scores is not None:
            score = scores[index]
            log10_lr = likelihood_ratio(score, settings["lr_calibration"])[1] / math.log(10)
            is_flagged = score >= settings["threshold"]
            flagged += is_flagged
            left, right = sorted((_position(cut), _position(log10_lr)))
            state = "flag" if is_flagged else "clear"
            marker = (
                f'<i class="span {state}" style="left:{left:.2f}%;width:{right - left:.2f}%"></i>'
                f'<i class="dot {state}" style="left:{_position(log10_lr):.2f}%"></i>'
            )
            verdict = "Spoof flagged" if is_flagged else "No spoof flag"
            reading = f'<span class="reading"><b class="{state}">{verdict}</b><span>{_strength(log10_lr)}</span></span>'
        rows.append(
            f'<li><span class="name">{escape(name)}</span><span class="track" aria-hidden="true">{marker}'
            f'<i class="cut" style="left:{_position(cut):.2f}%"></i></span>{reading}</li>'
        )
    if scores is None:
        title, note = "No recording analyzed yet", "Add a recording, then select Analyze recording."
    else:
        total = len(names)
        title = (f"No detector flags this recording ({total} checked)" if not flagged
                 else f"{flagged} of {total} detectors flag this recording as spoofed")
        note = "Analyzed through a simulated telephone channel." if simulated else "Analyzed as recorded."
        if 0 < flagged < total:
            note += " The detectors disagree, so treat the result with extra care."
    ticks = "".join(f'<span style="left:{_position(value):.2f}%">{label}</span>' for value, label in TICKS)
    return (
        f'<section class="evidence" role="status"><h2>{title}</h2><p class="note">{note}</p>'
        '<div class="axis" aria-hidden="true"><span class="ends"><span>Favors genuine</span><span>Favors spoof</span></span>'
        f'<span class="ticks">{ticks}</span></div><ul>{"".join(rows)}</ul>'
        '<p class="key"><i class="key-dot"></i>Weight of evidence (calibrated likelihood ratio)'
        '<i class="key-cut"></i>Decision threshold</p></section>'
    )
