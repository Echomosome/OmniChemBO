"""OmniChemBO — Unified Application-Layer Visualization Platform.

Launch from repository root:
    streamlit run app.py
"""

from __future__ import annotations

import traceback

import streamlit as st

from omnichembo_ui import __version__
from omnichembo_ui.data_loaders import env_capabilities, load_edbo_catalog
from omnichembo_ui.pages import (
    campaign_studio,
    curve_studio,
    live_playground,
    overview,
    robustness_explorer,
    surrogates_transfer,
)
from omnichembo_ui.theme import inject_css

PAGES = {
    "Overview & Model Registry": overview.render,
    "Live BO & Noise Playground": live_playground.render,
    "Benchmarks: Noise & Remediation (01–05)": robustness_explorer.render,
    "Benchmarks: Surrogates & Transfer (06–10)": surrogates_transfer.render,
    "Fixed-Substrate SMBO Studio (v6)": campaign_studio.render,
    "Whole-Curve Multi-Obj Studio (v12)": curve_studio.render,
}


def main() -> None:
    st.set_page_config(
        page_title="OmniChemBO · Unified Chemical BO Platform",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css(st)

    st.sidebar.markdown("## 🧪 OmniChemBO")
    st.sidebar.caption(f"Unified Visual Platform · v{__version__}")

    selected_page = st.sidebar.radio(
        "Workspace",
        list(PAGES.keys()),
        index=0,
        key="omnichembo_nav",
    )

    st.sidebar.divider()
    caps = env_capabilities()
    bo_ok = bool(caps["torch"] and caps["gpytorch"] and caps["botorch"])
    n_tasks = len(load_edbo_catalog())
    st.sidebar.markdown("**Platform Scope**")
    st.sidebar.caption(
        f"• {n_tasks} public EDBO reaction tasks\n"
        "• 418 external amide HTE pairs\n"
        "• 10 curated benchmark suites\n"
        "• 7 surrogates · 7 acquisitions\n"
        f"• Engine: {'BoTorch + Core SciPy' if bo_ok else 'Core Pure-Python SciPy'}"
    )
    st.sidebar.divider()
    st.sidebar.caption("Public datasets & benchmarks only. Opening a page never starts background jobs.")

    try:
        PAGES[selected_page](st)
    except Exception as exc:
        st.error(f"Page encountered an error: {type(exc).__name__}: {exc}")
        with st.expander("Technical Traceback"):
            st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
