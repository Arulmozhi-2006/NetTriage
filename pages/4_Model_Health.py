
from pathlib import Path

import streamlit as st

from app.services.triage import create_triage_service, pipeline


st.set_page_config(
    page_title="Model Health",
    page_icon=":material/monitor_heart:",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = {
    "Training Windows": ROOT / "Output" / "d8_windows.csv",
    "Data Splits": ROOT / "Output" / "d9_split_ids.csv",
    "Neural Model": ROOT / "Output" / "d11_model" / "queue_neural_model.npz",
    "Model Settings": ROOT / "Output" / "d11_model" / "queue_neural_settings.json",
}


@st.cache_resource(show_spinner="Loading model health information...")
def load_health_service():
    return create_triage_service()


st.title(":material/monitor_heart: Model Health")
st.write("Monitor model availability, configuration, and inference readiness.")
st.divider()


# Artifact availability
st.subheader("Model Artifacts")

artifact_columns = st.columns(4)

for column, (name, path) in zip(artifact_columns, ARTIFACTS.items()):
    with column:
        if path.is_file():
            size_kb = path.stat().st_size / 1024
            st.success(f"{name}: Available")
            st.caption(f"{size_kb:.2f} KB")
        else:
            st.error(f"{name}: Missing")
            st.caption(str(path.relative_to(ROOT)))


st.divider()


# Load the actual inference service
st.subheader("Inference Service")

try:
    service = load_health_service()

    if not service.is_loaded():
        st.error("Model or training data could not be loaded.")
        st.stop()

    settings = service.settings
    training = service.training
    parameters = service.parameters

    st.success("Inference service loaded successfully.")

except Exception as exc:
    st.error("Unable to load the inference service.")
    st.exception(exc)
    st.stop()


# Runtime overview
st.subheader("Model Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("**Model**")
    st.write(settings["model_name"])
col2.metric("Architecture", settings["architecture"])
col3.metric("Training Records", len(training))
col4.metric(
    "Development Macro-F1",
    f"{settings['development_macro_f1']:.4f}",
)


st.divider()


# Training information
st.subheader("Training Configuration")

col1, col2, col3 = st.columns(3)

col1.metric("Development Records", settings["development_records"])
col2.metric("Training Epochs", settings["epochs"])
col3.metric("Learning Rate", settings["learning_rate"])

st.write(f"**Optimizer:** {settings['optimizer']}")
st.write(f"**Loss Function:** {settings['loss']}")
st.write(f"**Hidden Activation:** {settings['hidden_activation']}")
st.write(f"**Output Activation:** {settings['output_activation']}")
st.write(f"**Regularization:** L2 = {settings['l2_regularization']}")


st.divider()


# Input features and output classes
col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Features")

    for feature in settings["input_features"]:
        st.write(f"- `{feature}`")

with col2:
    st.subheader("Output Queues")

    for queue in settings["classes"]:
        st.write(f"- {queue}")


st.divider()


# Inference configuration
st.subheader("Inference Configuration")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Neural Network Weight",
    f"{pipeline.NEURAL_WEIGHT * 100:.0f}%",
)

col2.metric(
    "Similarity Weight",
    f"{pipeline.SIMILARITY_WEIGHT * 100:.0f}%",
)

col3.metric("Nearest Neighbours (K)", pipeline.K)

st.caption(
    "Predictions combine neural network probabilities "
    "with similarity scores from the training records."
)


st.divider()


# Model parameter verification
st.subheader("Loaded Model Parameters")

parameter_rows = []

for name, value in parameters.items():
    parameter_rows.append({
        "Parameter": name,
        "Shape": str(value.shape),
        "Status": "Loaded",
    })

st.dataframe(
    parameter_rows,
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Development Macro-F1 is the recorded development-set result, "
    "not a live production accuracy measurement."
)
