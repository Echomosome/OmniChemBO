"""Shared visual theme, palette, and Plotly layout utilities for OmniChemBO."""

from __future__ import annotations

from typing import Any

PALETTE = {
    "navy": "#1B365D",
    "teal": "#0F766E",
    "cyan": "#0284C7",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "purple": "#6D28D9",
    "slate": "#64748B",
    "emerald": "#059669",
    "rose": "#E11D48",
    "bg": "#F8FAFC",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
}

COLOR_CYCLE = [
    PALETTE["navy"],
    PALETTE["teal"],
    PALETTE["amber"],
    PALETTE["crimson"],
    PALETTE["purple"],
    PALETTE["cyan"],
    PALETTE["emerald"],
    PALETTE["slate"],
]

STRATEGY_COLORS = {
    "keep": PALETTE["crimson"],
    "keep_raw": PALETTE["crimson"],
    "keep_gp": PALETTE["rose"],
    "keep_once": PALETTE["cyan"],
    "defer": PALETTE["amber"],
    "delay_one_week": PALETTE["amber"],
    "exclude": PALETTE["teal"],
    "exclude_flagged": PALETTE["teal"],
    "discard_raw_at_end": PALETTE["teal"],
    "discard_gp_at_end": PALETTE["emerald"],
    "freeze_before_gp": PALETTE["purple"],
    "downweight_flagged": PALETTE["purple"],
    "constant": PALETTE["slate"],
    "half_mlp": PALETTE["teal"],
    "half_mlp_prior": PALETTE["teal"],
    "full_mlp": PALETTE["amber"],
    "mlp_prior": PALETTE["amber"],
    "fit_first10": PALETTE["cyan"],
    "fit_each_week": PALETTE["navy"],
    "ridge_prior": PALETTE["purple"],
    "shuffled_mlp_prior": PALETTE["crimson"],
    "ordinary": PALETTE["navy"],
    "ordinary_gp": PALETTE["navy"],
    "role_mix": PALETTE["teal"],
    "role_mix_gp": PALETTE["teal"],
    "signed": PALETTE["purple"],
    "joint_time": PALETTE["cyan"],
    "random_feature_mlp": PALETTE["amber"],
    "trained_hidden_mlp": PALETTE["crimson"],
    "random": PALETTE["slate"],
    "EI": PALETTE["navy"],
    "ei": PALETTE["navy"],
    "EI_posterior_incumbent": PALETTE["cyan"],
    "posterior_ei": PALETTE["cyan"],
    "qnei": PALETTE["teal"],
    "qlognei": PALETTE["purple"],
    "ucb": PALETTE["emerald"],
    "mean": PALETTE["amber"],
    "variance": PALETTE["crimson"],
}

LABEL_MAP = {
    "keep": "Retain (keep)",
    "keep_once": "Use once, then exclude",
    "defer": "Defer 1 round",
    "delay_one_week": "Defer 1 round",
    "exclude": "Exclude immediately",
    "exclude_flagged": "Exclude immediately",
    "downweight_flagged": "Downweight flagged",
    "keep_raw": "Retain · Raw argmax",
    "keep_gp": "Retain · GP posterior mean",
    "discard_raw_at_end": "Drop flagged at end · Raw",
    "discard_gp_at_end": "Drop flagged at end · GP mean",
    "freeze_before_gp": "Freeze pre-flag GP mean",
    "constant": "Constant GP Prior (baseline)",
    "half_mlp": "0.5× Pretrained MLP Prior",
    "half_mlp_prior": "0.5× Pretrained MLP Prior",
    "full_mlp": "1.0× Pretrained MLP Prior",
    "mlp_prior": "1.0× Pretrained MLP Prior",
    "fit_first10": "Adaptive α (fit on first 10)",
    "fit_each_week": "Adaptive α (refit each round)",
    "ridge_prior": "Pretrained Ridge Prior",
    "shuffled_mlp_prior": "Shuffled MLP Control",
    "ordinary": "Ordinary Matérn 5/2 GP",
    "ordinary_gp": "Ordinary Matérn 5/2 GP",
    "role_mix": "Role-Mix Component GP",
    "role_mix_gp": "Role-Mix Component GP",
    "signed": "Signed-Correlation GP",
    "joint_time": "Joint Condition–Time GP",
    "random_feature_mlp": "Direct MLP (Fixed Hidden)",
    "trained_hidden_mlp": "Direct MLP (Refit Hidden)",
    "random": "Random Baseline",
    "EI": "EI + Kriging Believer",
    "ei": "EI + Kriging Believer",
    "EI_posterior_incumbent": "Post-Mean-Incumbent EI",
    "posterior_ei": "Post-Mean-Incumbent EI",
    "qnei": "qNEI",
    "qlognei": "qLogNEI",
    "ucb": "UCB",
    "mean": "Pure Posterior Mean",
    "variance": "Pure Posterior Variance",
    "aryl_amination": "Aryl Amination (Buchwald–Hartwig)",
    "suzuki": "Suzuki–Miyaura Coupling",
    "direct_arylation": "Direct C–H Arylation",
    "all": "All 28 EDBO Tasks",
    "overall": "Overall (All Tasks)",
    "task_holdout": "Leave-One-Task-Out",
    "substrate_holdout": "Strict Disjoint-Substrate Holdout",
}


def pretty_label(key: str) -> str:
    return LABEL_MAP.get(str(key), str(key).replace("_", " ").title())


def color_for(key: str, idx: int = 0) -> str:
    return STRATEGY_COLORS.get(str(key), COLOR_CYCLE[idx % len(COLOR_CYCLE)])


def inject_css(st: Any) -> None:
    """Inject crisp scientific dashboard CSS."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
        }}
        h1, h2, h3, h4 {{
            color: {PALETTE["navy"]};
            letter-spacing: -0.015em;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #EEF2F6;
            border-right: 1px solid {PALETTE["border"]};
        }}
        div[data-testid="stMetric"] {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["teal"]};
            border-radius: 6px;
            padding: 12px 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }}
        div[data-testid="stMetric"] label {{
            color: {PALETTE["muted"]};
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .omni-eyebrow {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {PALETTE["teal"]};
            margin-bottom: 0.25rem;
        }}
        .omni-hero {{
            background: linear-gradient(135deg, #1B365D 0%, #0F766E 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.75rem;
            border-radius: 10px;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(27, 54, 93, 0.14);
        }}
        .omni-hero h1 {{
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
        }}
        .omni-hero p {{
            color: rgba(255, 255, 255, 0.90);
            margin: 0;
            font-size: 0.97rem;
            line-height: 1.5;
        }}
        .omni-card {{
            background: {PALETTE["surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .omni-pill {{
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: #E6F4F1;
            color: {PALETTE["teal"]};
            border: 1px solid #B7E4DA;
            margin-right: 0.35rem;
        }}
        .omni-pill-warn {{
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
            margin-right: 0.35rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: Any, title: str | None = None, height: int = 420) -> Any:
    """Apply consistent publication-grade layout to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["navy"])) if title else None,
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color=PALETTE["text"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        margin=dict(l=55, r=25, t=60 if title else 35, b=50),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#EDF2F7", zeroline=False, linecolor="#CBD5E1")
    fig.update_yaxes(showgrid=True, gridcolor="#EDF2F7", zeroline=False, linecolor="#CBD5E1")
    return fig
