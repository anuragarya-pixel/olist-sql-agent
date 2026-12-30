"""Pick a chart for the final SQL table without querying the model or the database."""

import math
import re

import plotly.graph_objects as go

TEAL = "#0F887E"
BLUE = "#4079C9"
TIME = re.compile(r"\b(date|day|month|week|quarter|year|period|ym|yr|time)\b")
DISTRIBUTION = re.compile(r"\b(distribution|histogram|spread|bins?)\b", re.I)


def _name(column):
    return str(column).replace("_", " ").strip().lower()


def _measure(column):
    name = _name(column)
    if name == "aov":
        return "Average order value (R$)"
    if re.search(r"\b(pct|percent|percentage)\b", name):
        return re.sub(r"\b(pct|percent|percentage)\b", "", name).strip().capitalize() + " (%)"
    if re.search(r"\b(revenue|price|sales|payment value|order value|amount|freight value)\b", name):
        return name.capitalize() + " (R$)"
    return name.capitalize()


def _numeric(values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _finish(trace, title, x_label, y_label, height=345):
    fig = go.Figure(trace)
    fig.update_layout(
        title=dict(text=title, font_size=17, x=0), height=height,
        xaxis_title=x_label, yaxis_title=y_label, showlegend=False,
        margin=dict(t=55, b=45, l=15, r=18), bargap=0.25,
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True, separatethousands=True)
    return fig


def make_chart(question: str, result: dict) -> go.Figure | None:
    """Skip ambiguous tables, incomplete series, IDs, free text and single totals."""
    rows = result.get("rows") or []
    names = [_name(c) for c in result.get("columns", [])]
    if (len(rows) < 2 or len(names) not in (1, 2) or result.get("truncated")
            or len(set(names)) != len(names) or any(len(r) != len(names) for r in rows)
            or any(v is None for r in rows for v in r)):
        return None
    cols = list(zip(*rows))
    if any(re.search(r"\b(id|uuid|zip|comment|message)\b", n) for n in names):
        return None

    # Raw numeric observations are different from rows already counted in SQL.
    if len(names) == 1:
        if (DISTRIBUTION.search(question) and _numeric(cols[0])
                and not re.search(r"\b(limit|count)\b", result.get("sql", ""), re.I)):
            label = _measure(names[0])
            return _finish(go.Histogram(x=cols[0], marker_color=TEAL),
                           f"Distribution of {label[0].lower() + label[1:]}", label, "Frequency")
        return None

    if set(names) == {"bin start", "order count"}:
        if re.search(r"\blimit\b", result.get("sql", ""), re.I):
            return None
        starts, counts = cols[names.index("bin start")], cols[names.index("order count")]
        if not (_numeric(starts) and _numeric(counts)) or len(set(starts)) != len(starts):
            return None
        if any(x % 100 or x < 0 for x in starts) or any(y < 0 for y in counts):
            return None
        # Center each bar on the midpoint. Empty bins stay empty on the numeric axis.
        trace = go.Bar(x=[x + 50 for x in starts], y=counts, width=99, marker_color=TEAL,
                       customdata=[f"R$ {x:,.0f} to < R$ {x + 100:,.0f}" for x in starts],
                       hovertemplate="%{customdata}<br>%{y:,} orders<extra></extra>")
        return _finish(trace, "Order value distribution", "Order value (R$)", "Orders")

    time_cols = [i for i, n in enumerate(names) if TIME.search(n)]
    if len(time_cols) == 1:
        dim = time_cols[0]
    else:
        labels = [i for i, col in enumerate(cols) if not _numeric(col)]
        if len(labels) != 1:
            return None
        dim = labels[0]
    keys, values = cols[dim], cols[1-dim]
    if not _numeric(values) or len(set(keys)) != len(keys):
        return None
    category, measure = names[dim].capitalize(), _measure(names[1-dim])
    title = f"{measure} by {category.lower()}"
    if time_cols or all(re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", str(k)) for k in keys):
        def time_key(pair):
            return [int(n) if n.isdigit() else n for n in re.split(r"(\d+)", str(pair[0]))]
        pairs = sorted(zip(keys, values), key=time_key)
        trace = go.Scatter(x=[str(k) for k, _ in pairs], y=[v for _, v in pairs],
                           mode="lines+markers" if len(keys) < 40 else "lines",
                           line=dict(color=TEAL, width=3))
        fig = _finish(trace, title, category, measure)
        fig.update_xaxes(type="category", nticks=12)
        return fig

    if len(keys) > 30 or any(len(str(k)) > 60 for k in keys):
        return None
    horizontal = (re.search(r"\b(top|bottom|ranked|highest|lowest)\b", question, re.I)
                  or "categor" in names[dim] or max(map(len, map(str, keys))) > 18)
    if horizontal:
        fig = _finish(go.Bar(x=values, y=keys, orientation="h", marker_color=TEAL),
                      title, measure, category, max(330, 100 + len(keys) * 28))
        fig.update_yaxes(autorange="reversed", type="category")
        return fig
    fig = _finish(go.Bar(x=keys, y=values, orientation="v", marker_color=BLUE),
                  title, category, measure)
    fig.update_xaxes(type="category")
    return fig


def answer_chart(question: str, steps: list[dict]) -> go.Figure | None:
    """Use only the last SQL result, even if an earlier intermediate table was chartable."""
    for step in reversed(steps):
        if step.get("name") == "run_sql" and step.get("type") == "tool_result":
            return make_chart(question, step.get("artifact") or {})
    return None
