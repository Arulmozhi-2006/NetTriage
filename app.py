
import streamlit as st

from app.services.triage import create_triage_service


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Network Operations Alert Triage",
    page_icon=":material/security:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Load model once and reuse it
# --------------------------------------------------

@st.cache_resource
def load_triage_service():
    return create_triage_service()


st.sidebar.title(":material/security: NetOps AI")
st.sidebar.caption("Network Operations Alert Triage")
st.sidebar.divider()

try:
    triage_service = load_triage_service()
    model_ready = triage_service.is_loaded()
    training_count = len(triage_service.training)

except Exception as error:
    model_ready = False
    training_count = 0
    st.error(f"Unable to load the triage model: {error}")


# --------------------------------------------------
# Main dashboard
# --------------------------------------------------

st.title("Network Operations Alert Triage")

st.markdown(
    """
    An AI-assisted network operations tool that helps analysts
    classify alerts, identify similar incidents, and find
    relevant troubleshooting runbooks.
    """
)

st.divider()

st.subheader("System Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Model Status",
        value="Ready" if model_ready else "Unavailable",
    )

with col2:
    st.metric(
        label="Training Records",
        value=training_count,
    )

with col3:
    st.metric(
        label="Prediction Classes",
        value=3,
    )

st.divider()

st.subheader("Alert Queues")

queue1, queue2, queue3 = st.columns(3)

with queue1:
    st.info("### Routine\nNormal network activity.")

with queue2:
    st.warning("### Demand Spike\nUnusual increase in network demand.")

with queue3:
    st.error("### Repeated Failure\nRecurring network failures requiring attention.")

st.divider()

st.subheader("Application Modules")

st.markdown(
    """
    Use the navigation menu in the sidebar to access:

    - **Alert Triage:** Submit network alerts and obtain predictions.
    - **Runbook Assistant:** Find relevant troubleshooting guidance.
    - **Alert History:** Review previously analyzed alerts.
    - **Model Health:** Inspect model information and evaluation results.
    """
)

st.divider()

if model_ready:
    st.success("Triage engine initialized successfully.")
else:
    st.error("Triage engine is not ready. Check the model artifacts and data files.")

st.caption("Network Operations Alert Triage | Project 04")
