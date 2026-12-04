"""Visual system and reusable Streamlit UI primitives for the app."""

from __future__ import annotations

import html
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import plotly.graph_objects as go
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
STYLES_PATH = ASSETS_DIR / "styles.css"
LOGO_PATH = ASSETS_DIR / "logo.svg"
MARK_PATH = ASSETS_DIR / "mark.svg"

# Core design tokens. The palette follows the persisted UI/UX Pro Max design
# system, with IBM Plex Sans/Mono selected from its "Financial Trust" pairing.
NAVY = "#0F172A"
NAVY_SOFT = "#16233A"
BLUE = "#1E3A8A"
BLUE_BRIGHT = "#2563EB"
TEAL = "#0F766E"
TEAL_BRIGHT = "#14B8A6"
AMBER = "#D97706"
GOLD = "#F59E0B"
SLATE = "#475569"
MUTED = "#64748B"
BACKGROUND = "#F6F8FB"
CARD = "#FFFFFF"
GRID = "#E7EDF5"
LINE = "#DDE5EF"

ACCENT_COLORS = ["#1E3A8A", "#0F766E", "#D97706", "#6D28D9", "#0369A1", "#64748B"]
SUBSCRIPTION_COLORS = {"No": "#94A3B8", "Yes": TEAL}
CLUSTER_COLORS = ["#1E3A8A", "#0F766E", "#D97706", "#6D28D9"]

_TONE_STYLES = {
    "teal": ("#0F766E", "#F0FDFA"),
    "blue": ("#1E3A8A", "#EFF6FF"),
    "amber": ("#B45309", "#FEF3C7"),
    "violet": ("#6D28D9", "#F5F3FF"),
    "slate": ("#475569", "#F1F5F9"),
    "red": ("#B91C1C", "#FEF2F2"),
}

_ICON_PATHS = {
    "users": (
        '<path d="M16 20v-1.7a4 4 0 0 0-4-4H6.7a4 4 0 0 0-4 4V20"/>'
        '<circle cx="9.3" cy="7.3" r="3.4"/>'
        '<path d="M21.3 20v-1.5a3.7 3.7 0 0 0-2.8-3.6"/>'
        '<path d="M16.2 4.1a3.4 3.4 0 0 1 0 6.5"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="4.7"/>'
        '<circle cx="12" cy="12" r="1.1" fill="currentColor" stroke="none"/>'
    ),
    "check-circle": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="m8.2 12.1 2.5 2.5 5.2-5.4"/>'
    ),
    "percent": (
        '<path d="M19 5 5 19"/>'
        '<circle cx="7.3" cy="7.3" r="2.3"/>'
        '<circle cx="16.7" cy="16.7" r="2.3"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5.5" rx="8" ry="3.2"/>'
        '<path d="M4 5.5v6c0 1.8 3.6 3.2 8 3.2s8-1.4 8-3.2v-6"/>'
        '<path d="M4 11.5v6c0 1.8 3.6 3.2 8 3.2s8-1.4 8-3.2v-6"/>'
    ),
    "cpu": (
        '<rect x="7" y="7" width="10" height="10" rx="2"/>'
        '<path d="M9 1.8v3M15 1.8v3M9 19.2v3M15 19.2v3M1.8 9h3M1.8 15h3M19.2 9h3M19.2 15h3"/>'
        '<rect x="10" y="10" width="4" height="4" rx="0.7"/>'
    ),
    "layers": (
        '<path d="m12 3 8.3 4.2L12 11.4 3.7 7.2 12 3Z"/>'
        '<path d="m3.7 12 8.3 4.2 8.3-4.2"/>'
        '<path d="m3.7 16.8 8.3 4.2 8.3-4.2"/>'
    ),
    "chart": (
        '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>'
    ),
    "activity": (
        '<path d="M3 12h4l2.3-6 4.2 12 2.2-6H21"/>'
    ),
    "shield": (
        '<path d="M12 2.8 20 6v5.7c0 5-3.3 8-8 9.5-4.7-1.5-8-4.5-8-9.5V6l8-3.2Z"/>'
        '<path d="m8.5 12 2.3 2.3 4.8-5"/>'
    ),
    "upload": (
        '<path d="M12 16V3.5M7.5 8 12 3.5 16.5 8"/>'
        '<path d="M4 15v3.5A2.5 2.5 0 0 0 6.5 21h11a2.5 2.5 0 0 0 2.5-2.5V15"/>'
    ),
    "download": (
        '<path d="M12 3.5V16M7.5 11.5 12 16l4.5-4.5"/>'
        '<path d="M4 15v3.5A2.5 2.5 0 0 0 6.5 21h11a2.5 2.5 0 0 0 2.5-2.5V15"/>'
    ),
    "filter": (
        '<path d="M3 4h18l-7 8.2V20l-4 1v-8.8L3 4Z"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 10.5V17M12 7.2v.1"/>'
    ),
    "warning": (
        '<path d="M12 3 22 20H2L12 3Z"/>'
        '<path d="M12 9v5M12 17.3v.1"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 7v5.2l3.5 2"/>'
    ),
    "bank": (
        '<path d="m3 9 9-5 9 5"/>'
        '<path d="M5 10v8M9.5 10v8M14.5 10v8M19 10v8M3 21h18"/>'
    ),
    "spark": (
        '<path d="m12 3 1.5 5.2L19 10l-5.5 1.8L12 17l-1.5-5.2L5 10l5.5-1.8L12 3Z"/>'
        '<path d="m19 16 .7 2.3L22 19l-2.3.7L19 22l-.7-2.3L16 19l2.3-.7L19 16Z"/>'
    ),
    "arrow-right": (
        '<path d="M4 12h16M14 6l6 6-6 6"/>'
    ),
    "search": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<path d="m15.3 15.3 5 5"/>'
    ),
    "map": (
        '<path d="m3 6 6-2.5 6 2.5 6-2.5v15l-6 2.5-6-2.5L3 21V6Z"/>'
        '<path d="M9 3.5v15M15 6v15"/>'
    ),
    "user-check": (
        '<circle cx="9" cy="7.5" r="3.5"/>'
        '<path d="M2.8 20v-1.7a4.2 4.2 0 0 1 4.2-4.2h4a4.2 4.2 0 0 1 4.2 4.2V20"/>'
        '<path d="m16 11 2 2 3.5-3.7"/>'
    ),
    "sliders": (
        '<path d="M4 6h16M4 12h16M4 18h16"/>'
        '<circle cx="9" cy="6" r="1.5" fill="currentColor" stroke="none"/>'
        '<circle cx="15" cy="12" r="1.5" fill="currentColor" stroke="none"/>'
        '<circle cx="8" cy="18" r="1.5" fill="currentColor" stroke="none"/>'
    ),
}


def icon_svg(name: str, size: int = 16) -> str:
    """Return a CSS-masked icon element that survives Streamlit HTML sanitising."""
    safe_name = name if name in _ICON_PATHS else "info"
    return (
        f'<span class="app-icon icon-{safe_name}" '
        f'style="width:{size}px;height:{size}px" aria-hidden="true"></span>'
    )


@lru_cache(maxsize=1)
def _icon_css() -> str:
    """Build mask-image rules for every icon from the shared path dictionary."""
    rules = [
        ".app-icon{display:inline-block;flex:0 0 auto;background-color:currentColor;"
        "-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;"
        "-webkit-mask-position:center;mask-position:center;"
        "-webkit-mask-size:contain;mask-size:contain;}"
    ]
    for name, paths in _ICON_PATHS.items():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
            'fill="none" stroke="#000000" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round">{paths}</svg>'
        ).replace('fill="currentColor"', 'fill="#000000"')
        data = "data:image/svg+xml," + quote(svg, safe="")
        rules.append(
            f'.icon-{name}{{-webkit-mask-image:url("{data}");'
            f'mask-image:url("{data}");}}'
        )
    return "\n".join(rules)


def configure_page(title: str, icon: str | None = None) -> None:
    """Set Streamlit page configuration with a consistent branded icon."""
    del icon  # Kept for backward compatibility with earlier page calls.
    page_icon: str = str(MARK_PATH) if MARK_PATH.exists() else "B"
    st.set_page_config(
        page_title=f"{title} | Bank Marketing Intelligence",
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="auto",
    )


def apply_theme() -> None:
    """Inject the central stylesheet and render the sidebar wordmark."""
    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(
        f"<style>{css}\n{_icon_css()}</style>", unsafe_allow_html=True
    )
    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large", icon_image=str(MARK_PATH))


def page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    hero: bool = False,
    meta: list[str] | None = None,
) -> None:
    """Render a consistent page heading with optional compact status chips."""
    meta = meta or []
    meta_html = "".join(
        f'<span class="meta-chip{" accent" if index == 0 else ""}">'
        f"{html.escape(str(item))}</span>"
        for index, item in enumerate(meta)
    )
    if hero:
        hero_meta = (
            f'<div class="hero-meta">{meta_html}</div>' if meta_html else ""
        )
        st.html(
            f"""
            <section class="app-hero">
                <div class="eyebrow">{html.escape(eyebrow)}</div>
                <div class="hero-title">{html.escape(title)}</div>
                <div class="hero-subtitle">{html.escape(subtitle)}</div>
                {hero_meta}
            </section>
            """
        )
        return

    meta_block = (
        f'<div class="page-meta">{meta_html}</div>' if meta_html else ""
    )
    st.html(
        f"""
        <header class="page-header">
            <div class="page-header-main">
                <div class="page-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="page-title">{html.escape(title)}</h1>
                <p class="page-subtitle">{html.escape(subtitle)}</p>
            </div>
            {meta_block}
        </header>
        """
    )


def section_header(
    title: str,
    subtitle: str | None = None,
    kicker: str | None = None,
) -> None:
    """Render a section heading with optional metadata and explanatory copy."""
    kicker_html = (
        f'<span class="section-kicker">{html.escape(kicker)}</span>'
        if kicker
        else ""
    )
    subtitle_html = (
        f'<div class="section-subtitle">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    st.html(
        f'<div class="section-heading"><span class="section-title">'
        f"{html.escape(title)}</span>{kicker_html}</div>{subtitle_html}"
    )


def kpi_row(items: list[dict[str, Any]]) -> None:
    """Render a responsive KPI grid from actual page values.

    Each item supports ``label``, ``value``, ``note``, ``icon``, and ``tone``.
    """
    if not items:
        return

    cards = []
    for item in items:
        label = html.escape(str(item.get("label", "")))
        value = html.escape(str(item.get("value", "")))
        note = html.escape(str(item.get("note", "")))
        tone = item.get("tone", "teal")
        accent, soft = _TONE_STYLES.get(tone, _TONE_STYLES["teal"])
        item_icon = icon_svg(str(item.get("icon", "activity")), size=16)
        cards.append(
            f"""
            <article class="kpi-card" style="--kpi-accent:{accent};--kpi-soft:{soft};">
                <div class="kpi-head">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-icon">{item_icon}</div>
                </div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </article>
            """
        )
    st.html(f'<div class="kpi-grid">{"".join(cards)}</div>')


def status_grid(items: list[dict[str, Any]]) -> None:
    """Render verified artifact/system statuses with explicit success states."""
    if not items:
        return
    cards = []
    for item in items:
        name = html.escape(str(item.get("name", "")))
        status = html.escape(str(item.get("status", "Ready")))
        tone = "ok" if str(item.get("tone", "ok")) == "ok" else "info"
        text = html.escape(str(item.get("text", "")))
        cards.append(
            f"""
            <article class="status-card">
                <div class="status-top">
                    <span class="status-name">{name}</span>
                    <span class="status-pill {tone}">{status}</span>
                </div>
                <div class="status-text">{text}</div>
            </article>
            """
        )
    st.html(f'<div class="status-grid">{"".join(cards)}</div>')


def segment_grid(items: list[dict[str, Any]]) -> None:
    """Render actual cluster profiles as colour-keyed, responsive cards."""
    if not items:
        return
    cards = []
    for item in items:
        stats = "".join(
            f'<div><div class="segment-stat-label">{html.escape(str(label))}</div>'
            f'<div class="segment-stat-value">{html.escape(str(value))}</div></div>'
            for label, value in item.get("stats", [])
        )
        cards.append(
            f"""
            <article class="segment-card" style="--segment-color:{item.get('color', TEAL)};">
                <div class="segment-head">
                    <div>
                        <div class="segment-name">{html.escape(str(item.get('name', '')))}</div>
                        <div class="segment-subtitle">{html.escape(str(item.get('subtitle', '')))}</div>
                    </div>
                    <div class="segment-rate">{html.escape(str(item.get('rate', '')))}</div>
                </div>
                <div class="segment-stats">{stats}</div>
                <div class="segment-note">{html.escape(str(item.get('note', '')))}</div>
            </article>
            """
        )
    st.html(f'<div class="segment-grid">{"".join(cards)}</div>')


def insight_card(
    title: str,
    text: str,
    tone: str = "info",
    icon: str | None = None,
) -> None:
    """Render a compact evidence, interpretation, or caveat callout."""
    tone_class = tone if tone in {"warning", "caution"} else ""
    icon_name = icon or ("warning" if tone in {"warning", "caution"} else "info")
    st.html(
        f"""
        <aside class="insight-card {tone_class}">
            <div class="insight-icon">{icon_svg(icon_name, 15)}</div>
            <div>
                <div class="insight-title">{html.escape(title)}</div>
                <div class="insight-text">{html.escape(text)}</div>
            </div>
        </aside>
        """
    )


@contextmanager
def chart_panel(
    title: str | None = None,
    subtitle: str | None = None,
    kicker: str | None = None,
) -> Iterator[None]:
    """Wrap a Plotly chart in a consistent bordered analytics card."""
    with st.container(border=True):
        if title:
            section_header(title, subtitle, kicker)
        yield


def style_figure(
    figure: go.Figure,
    title: str | None = None,
    height: int = 380,
    showlegend: bool = True,
) -> go.Figure:
    """Apply the shared Plotly theme and accessible layout defaults."""
    if title:
        figure.update_layout(title=title)
    else:
        figure.update_layout(title_text="")
    figure.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": "IBM Plex Sans, Segoe UI, sans-serif",
            "color": "#334155",
            "size": 12,
        },
        title_font={
            "size": 14,
            "color": NAVY,
            "family": "IBM Plex Sans, Segoe UI, sans-serif",
        },
        margin={"l": 12, "r": 18, "t": 50, "b": 24},
        showlegend=showlegend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 10, "color": SLATE},
        },
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "font_size": 12,
            "font_family": "IBM Plex Sans, Segoe UI, sans-serif",
            "bordercolor": LINE,
        },
        transition={"duration": 0},
    )
    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=GRID,
        tickfont={"size": 10, "color": MUTED},
        title_font={"size": 11, "color": MUTED},
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor=GRID,
        zeroline=False,
        linecolor=GRID,
        tickfont={"size": 10, "color": MUTED},
        title_font={"size": 11, "color": MUTED},
    )
    return figure


def render_plot(figure: go.Figure, height: int = 380) -> None:
    """Render a responsive Plotly chart without an obstructive toolbar."""
    del height  # Plotly's own height is set by the chart builder.
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displayModeBar": False, "responsive": True, "displaylogo": False},
    )


def render_footer() -> None:
    """Render provenance and interpretation guardrails at the page bottom."""
    st.html(
        '<footer class="app-footer">'
        "Data source: UCI Bank Marketing dataset "
        "(<code>data/raw/bank-full.csv</code>). "
        "Classifier: selected Phase 4 Random Forest artifact. "
        "Segmentation: Phase 3 K-Means artifact. "
        "Observed rates are descriptive and are not causal estimates."
        "</footer>"
    )
