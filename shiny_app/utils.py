"""Helpers for the Shiny app: data loading, plot styling, small HTML pieces, GitHub access."""
import functools
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import ui

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
REPO = "mehreengillani/Capstone"
REPO_URL = f"https://github.com/{REPO}"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/main/"

# ---------------------------------------------------------------- colours (validated categorical slots 1 to 3)
ENGINES = ["perplexity", "claude", "openai"]
ENG_LABEL = {"perplexity": "Perplexity", "claude": "Claude", "openai": "OpenAI"}
ENG_COLOR = {"perplexity": "#257de0", "claude": "#f47230", "openai": "#00b894"}
INK = "#1f2937"          # primary text
INK2 = "#5b6575"         # secondary text
GRID = "#e5e9f0"
NAVY = "#14213d"
RETR = "#1b2a49"         # retrieval (dark neutral)
CITE = "#9fb0cc"         # citation (light neutral)
GOLD = "#e9a23b"


@functools.lru_cache(maxsize=None)
def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / f"{name}.parquet")


def build_info() -> dict:
    try:
        return json.load(open(DATA_DIR / "build_info.json"))
    except Exception:
        return {}


# ---------------------------------------------------------------- plotly styling
def style(fig: go.Figure, height: int = 360, legend: bool = True, margin=None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=56, r=18, t=18, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", size=13, color=INK),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=12), title=None),
        showlegend=legend,
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(size=12, color=INK)),
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=False, linecolor="#c9d1de", ticks="outside", tickcolor="#c9d1de", title_font=dict(size=12, color=INK2), tickfont=dict(color=INK2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="rgba(0,0,0,0)", title_font=dict(size=12, color=INK2), tickfont=dict(color=INK2))
    return fig


def empty_fig(msg: str, height: int = 240) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=INK2))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, height, legend=False)


# ---------------------------------------------------------------- html pieces
def card(title, *body, note=None, subtitle=None, cls=""):
    return ui.div(
        ui.div(ui.span(title, class_="vcard-title"), ui.span(subtitle, class_="vcard-sub") if subtitle else None, class_="vcard-h"),
        ui.div(*body, class_="vcard-b"),
        ui.div(note, class_="vcard-note") if note else None,
        class_=f"vcard {cls}".strip(),
    )


def kpi(value, label, sub=None, accent=False):
    return ui.div(ui.div(value, class_="kpi-v"), ui.div(label, class_="kpi-l"), ui.div(sub, class_="kpi-s") if sub else None, class_="kpi" + (" kpi-accent" if accent else ""))


def callout(*body, kind="info", title=None):
    return ui.div(ui.div(title, class_="callout-t") if title else None, ui.div(*body), class_=f"callout callout-{kind}")


def read_me(text):
    return ui.div(ui.span("How to read this", class_="rm-t"), ui.span(text, class_="rm-x"), class_="readme")


def section(title, lead=None):
    return ui.div(ui.h2(title), ui.p(lead, class_="lead") if lead else None, class_="sec-head")


def html_table(df: pd.DataFrame, num_fmt=None, classes="tbl", na="n/a") -> ui.Tag:
    d = df.copy()
    for c in d.columns:
        if num_fmt and c in num_fmt:
            f = num_fmt[c]
            d[c] = d[c].map(lambda v: na if pd.isna(v) else (f.format(v) if not isinstance(v, str) else v))
    return ui.HTML(d.to_html(index=False, escape=True, classes=classes, border=0, na_rep=na))


def grid(*cols, n=None):
    return ui.div(*cols, class_=f"grid grid-{n or len(cols)}")


def fmt_p(p):
    if pd.isna(p):
        return ""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- GitHub (live, with a safe fallback)
_CACHE: dict = {}


def _get(url: str, timeout: float = 6.0):
    req = urllib.request.Request(url, headers={"User-Agent": "capstone-shiny-app", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def gh_cached(key: str, fn, ttl: float = 900.0):
    hit = _CACHE.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    try:
        val = fn()
    except Exception:
        val = None
    _CACHE[key] = (time.time(), val)
    return val


def latest_commit():
    def f():
        d = json.loads(_get(f"https://api.github.com/repos/{REPO}/commits?per_page=1"))[0]
        return dict(sha=d["sha"][:7], message=d["commit"]["message"].split("\n")[0][:90], date=d["commit"]["author"]["date"][:10], url=d["html_url"])
    return gh_cached("commit", f)


def repo_file(path: str):
    return gh_cached("raw:" + path, lambda: _get(RAW_URL + path, timeout=10.0), ttl=1800.0)
