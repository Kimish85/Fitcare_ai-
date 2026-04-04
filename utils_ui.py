"""
Shared Streamlit UI helpers (charts, etc.).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _build_last_14_days_progress_figure(df: pd.DataFrame) -> go.Figure:
    """Steps, calories, water (L), and energy over time — for dashboard only."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["steps"],
            mode="lines+markers",
            name="Steps",
            line=dict(width=3, color="#4FC3F7"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Steps: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["calories"],
            mode="lines+markers",
            name="Calories",
            line=dict(width=3, color="#FF8A65"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Calories: %{y}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["water"],
            mode="lines+markers",
            name="Water (L)",
            line=dict(width=3, color="#81C784"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Water: %{y} L<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["energy"],
            mode="lines+markers",
            name="Energy",
            line=dict(width=3, color="#BA68C8"),
            marker=dict(size=7),
            hovertemplate="Date: %{x}<br>Energy: %{y}/10<extra></extra>",
        )
    )

    fig.update_traces(line=dict(width=3))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=12, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(
            title="Date",
            tickformat="%b %d",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
        ),
        yaxis=dict(
            title="Values",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.08)",
        ),
        height=380,
    )
    return fig


def render_progress_chart(daily_df: pd.DataFrame) -> None:
    """
    Renders the Last 14 Days wellness chart (steps, calories, water, energy).
    Intended for the Dashboard only.
    """
    if daily_df is None or daily_df.empty:
        st.info("No daily history yet — save stats on the Dashboard to build your chart.")
        return

    required = {"date", "steps", "calories", "water", "energy"}
    if not required.issubset(set(daily_df.columns)):
        st.warning("Daily data is missing required columns for the progress chart.")
        return

    fig = _build_last_14_days_progress_figure(daily_df)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
