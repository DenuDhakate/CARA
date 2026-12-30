import streamlit as st
import time

from cara_backend import (
    cara_route,
    save_query_to_memory,
    update_query_outcome
)

from model_manager import generate_response


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CARA | Adaptive AI Routing",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #050914;
        color: #eef5ff;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }

    header {
        background: transparent !important;
    }

    section[data-testid="stSidebar"] {
        background: #050a16;
        border-right: 1px solid #142542;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #f1f6ff;
    }

    h1 {
        color: #f5f8ff !important;
        font-weight: 800 !important;
    }

    h2 {
        color: #e8f1ff !important;
        font-weight: 750 !important;
    }

    h3 {
        color: #dce9ff !important;
    }

    p {
        color: #8d9db8;
    }

    textarea {
        background-color: #071122 !important;
        color: #f4f8ff !important;
        border: 1px solid #24456f !important;
        border-radius: 12px !important;
        font-size: 16px !important;
    }

    textarea:focus {
        border-color: #218cff !important;
        box-shadow: 0 0 0 1px #218cff !important;
    }

    .stButton > button {
        background: #087ff5 !important;
        color: white !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.2rem !important;
    }

    .stButton > button:hover {
        background: #1491ff !important;
    }

    div[data-testid="stMetric"] {
        background: #071224;
        border: 1px solid #162d4d;
        border-radius: 12px;
        padding: 16px;
    }

    div[data-testid="stMetricLabel"] {
        color: #7185a5 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #f4f8ff !important;
    }

    div[data-testid="stExpander"] {
        background: #071224;
        border: 1px solid #172f50;
        border-radius: 10px;
    }

    div[data-testid="stExpander"] summary {
        color: #dceaff !important;
    }

    div[data-testid="stAlert"] {
        border-radius: 10px;
    }

    hr {
        border-color: #14243b !important;
    }

    .stCaption {
        color: #667993 !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "# 🧠 CARA"
    )

    st.caption(
        "Adaptive Multi-LLM Routing"
    )

    st.divider()

    st.subheader(
        "System Components"
    )

    st.markdown(
        "🟢 **Semantic Embeddings**"
    )

    st.markdown(
        "🔵 **Historical Evidence**"
    )

    st.markdown(
        "🟣 **Local Reliability**"
    )

    st.markdown(
        "🟡 **Confidence Estimation**"
    )

    st.markdown(
        "🔴 **Adaptive Routing**"
    )

    st.divider()

    st.subheader(
        "Available Models"
    )

    st.info(
        "**SMALL MODEL**\n\n"
        "Qwen2.5-0.5B-Instruct"
    )

    st.info(
        "**MEDIUM MODEL**\n\n"
        "Qwen2.5-1.5B-Instruct"
    )

    st.divider()

    st.caption(
        "CARA v1.0\n"
        "Confidence-Aware Adaptive Routing"
    )


# ============================================================
# HERO
# ============================================================

hero_left, hero_right = st.columns(
    [4, 1]
)


with hero_left:

    st.markdown(
        "# 🧠 CARA"
    )

    st.markdown(
        "### Local Calibration-Aware Adaptive Routing"
    )

    st.caption(
        "Confidence-aware model selection "
        "for multi-LLM systems."
    )


with hero_right:

    st.markdown(
        "### 🟢"
    )

    st.caption(
        "SYSTEM ONLINE"
    )


st.divider()


# ============================================================
# QUERY INPUT
# ============================================================

st.markdown(
    "## 💬 Query Intelligence"
)

st.caption(
    "CARA compares your query against "
    "historical routing evidence before "
    "selecting the appropriate model."
)


query = st.text_area(
    "Enter your query",
    placeholder=(
        "Example: Explain how backpropagation "
        "works in a neural network."
    ),
    height=120
)


analyze = st.button(
    "🚀 Analyze & Route Query",
    use_container_width=False
)


# ============================================================
# MAIN ANALYSIS
# ============================================================

if analyze:
    if not query.strip():
        st.warning("Please enter a query first.")
    else:
        st.session_state.pop("cara_result", None)
        with st.spinner("CARA is analyzing the query..."):
            decision = cara_route(query)
        route = decision["route"]
        with st.spinner(f"Generating response using the {route} model..."):
            start_time = time.time()
            answer = generate_response(query, route)
            response_time = time.time() - start_time
        save_query_to_memory(decision)
        st.session_state["cara_result"] = (decision, answer, response_time)

if "cara_result" in st.session_state:
    decision, answer, response_time = st.session_state["cara_result"]
    st.success(
        "CARA analysis completed successfully."
    )


    # ----------------------------------------------------
    # INTELLIGENCE ANALYSIS
    # ----------------------------------------------------

    st.divider()

    st.markdown(
        "## 📊 Intelligence Analysis"
    )


    col1, col2, col3, col4 = (
        st.columns(4)
    )


    with col1:

        st.metric(
            "LOCAL RELIABILITY",
            f"{decision['local_reliability']:.3f}"
        )


    with col2:

        st.metric(
            "EVIDENCE STRENGTH",
            f"{decision['evidence_strength']:.3f}"
        )


    with col3:

        st.metric(
            "FAMILIARITY",
            f"{decision['familiarity']:.3f}"
        )


    with col4:

        st.metric(
            "CARA CONFIDENCE",
            f"{decision['cara_confidence']:.3f}"
        )


    # ----------------------------------------------------
    # ROUTING
    # ----------------------------------------------------

    st.divider()

    st.markdown(
        "## 🎯 Adaptive Routing Decision"
    )


    route = decision[
        "route"
    ]


    if route == "SMALL":

        st.success(
            "🟢 SMALL MODEL SELECTED\n\n"
            "Qwen2.5-0.5B-Instruct"
        )

    else:

        st.info(
            "🔵 MEDIUM MODEL SELECTED\n\n"
            "Qwen2.5-1.5B-Instruct"
        )


    # ----------------------------------------------------
    # DECISION STATUS
    # ----------------------------------------------------

    st.markdown(
        f"### {decision['confidence_status']}"
    )


    st.write(
        decision[
            "decision_reason"
        ]
    )

    st.caption(f"Fired routing rule: {decision.get('fired_rule', 'not recorded')}")


    # ----------------------------------------------------
    # DISTRIBUTION SHIFT
    # ----------------------------------------------------

    st.caption(
        f"Distribution-shift penalty: "
        f"{decision['shift_penalty']:.3f}"
    )


    # ----------------------------------------------------
    # HISTORICAL EVIDENCE
    # ----------------------------------------------------

    st.divider()

    st.markdown(
        "## 🔍 Local Historical Evidence"
    )

    st.caption(
        "Evidence shown below is retrieved "
        "ONLY from evaluated_routing_data.csv."
    )


    evidence = decision[
        "evidence"
    ]


    if not evidence:

        st.warning(
            "No sufficiently similar historical "
            "query was found. See the routing decision "
            "above for the selected model."
        )


    for i, item in enumerate(
        evidence,
        1
    ):

        if (
            item[
                "small_sufficient"
            ]
            == 1
        ):

            outcome = (
                "Small model was sufficient"
            )

        else:

            outcome = (
                "Small model was insufficient"
            )


        with st.expander(
            f"Evidence {i} • "
            f"Similarity "
            f"{item['similarity']:.3f}"
        ):

            st.write(
                "**Historical Query**"
            )

            st.write(
                item["query"]
            )

            st.write(
                f"**Similarity:** "
                f"{item['similarity']:.3f}"
            )

            st.write(
                f"**Historical Outcome:** "
                f"{outcome}"
            )


    # ----------------------------------------------------
    # GENERATED RESPONSE
    # ----------------------------------------------------

    st.divider()

    st.markdown(
        "## 🤖 Generated Response"
    )


    st.write(
        answer
    )


    st.caption(
        f"Response generated in "
        f"{response_time:.2f} seconds "
        f"using the {route} model."
    )


    # ----------------------------------------------------
    # FEEDBACK
    # ----------------------------------------------------

    st.divider()

    st.markdown(
        "## 🧠 Routing Feedback"
    )

    st.caption(
        "Only label Small sufficiency if you have assessed the Small answer. "
        "Feedback is stored in CARA memory "
        "for future learning. It is not used "
        "as historical evidence."
    )


    feedback_col1, feedback_col2 = (
        st.columns(2)
    )


    with feedback_col1:

        if st.button(
            "✅ Small model was sufficient"
        ):

            update_query_outcome(
                decision["query"],
                1
            )

            st.success(
                "Feedback update requested. Check the memory CSV to verify."
            )


    with feedback_col2:

        if st.button(
            "❌ Medium model was required"
        ):

            update_query_outcome(
                decision["query"],
                0
            )

            st.success(
                "Feedback update requested. Check the memory CSV to verify."
            )