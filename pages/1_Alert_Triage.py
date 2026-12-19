
import streamlit as st
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from app.services.triage import create_triage_service
from app.database import initialize_database, save_alert

st.set_page_config(
    page_title="Alert Triage",
    page_icon=":material/notifications_active:",
    layout="wide",
)

initialize_database()


@st.cache_resource
def get_service():
    return create_triage_service()


def generate_run_id():
    return (
        f"RUN_{datetime.now(timezone.utc).strftime('%Y%m%d')}_"
        f"{uuid4().hex[:6].upper()}"
    )


st.title(":material/notifications_active: Alert Triage")
st.write("Submit a network alert for AI-assisted classification.")

st.divider()

st.subheader("Alert Information")
st.caption("Enter the four alert measurements. Other details are generated automatically.")

with st.form("alert_form"):
    col1, col2 = st.columns(2)

    with col1:
        requests = st.number_input(
            "Total Requests",
            min_value=1,
            value=None,
            step=1,
            placeholder="e.g. 500",
        )

        failures = st.number_input(
            "Total Failures",
            min_value=0,
            value=None,
            step=1,
            placeholder="e.g. 50",
        )

    with col2:
        duration_s = st.number_input(
            "Duration (seconds)",
            min_value=1,
            value=None,
            step=1,
            placeholder="e.g. 300",
        )

        request_rate_change = st.number_input(
            "Request Rate Change",
            value=None,
            step=0.01,
            placeholder="e.g. 0.25",
            help="Change in request rate compared with the previous monitoring window.",
        )

    submitted = st.form_submit_button(
        "Analyze Alert",
        type="primary",
        use_container_width=True,
    )


if submitted:
    if (
        requests is None
        or failures is None
        or duration_s is None
        or request_rate_change is None
    ):
        st.error("Please fill in all four fields.")

    elif failures > requests:
        st.error("Failures cannot exceed total requests.")

    else:
        try:
            requests = int(requests)
            failures = int(failures)
            duration_s = int(duration_s)

            # Generate monitoring window timestamps.
            window_end_dt = datetime.now(timezone.utc)
            window_start_dt = window_end_dt - timedelta(seconds=duration_s)

            window_start = window_start_dt.isoformat()
            window_end = window_end_dt.isoformat()

            # Generate unique identifiers.
            evidence_id = f"MANUAL:{uuid4().hex[:12].upper()}"
            window_id = f"W_{uuid4().hex[:8].upper()}"

            # Reuse one Run ID throughout the current browser session.
            if "triage_run_id" not in st.session_state:
                st.session_state.triage_run_id = generate_run_id()

            run_id = st.session_state.triage_run_id

            # Calculate derived features.
            request_rate = requests / duration_s
            failure_fraction = failures / requests

            record = {
                "evidence_id": evidence_id,
                "run_id": run_id,
                "window_id": window_id,
                "window_start": window_start,
                "window_end": window_end,
                "requests": requests,
                "failures": failures,
                "duration_s": duration_s,
                "request_rate": request_rate,
                "failure_fraction": failure_fraction,
                "request_rate_change": float(request_rate_change),
            }

            service = get_service()
            result = service.analyze(record)

            saved_id = save_alert(record, result)

            st.caption(f"Saved to Alert History · Record #{saved_id}")

            st.divider()
            st.subheader("Analysis Result")

            if result["status"] == "success":
                st.success("Alert analyzed successfully.")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Predicted Queue",
                        result["review_queue"],
                    )

                with col2:
                    st.metric(
                        "Confidence",
                        f"{result['confidence'] * 100:.2f}%",
                    )

                st.subheader("Supporting Alerts")
                st.write(
                    "The following training alerts were most similar "
                    "to the submitted alert:"
                )

                for alert_id in result["supporting_alert_ids"]:
                    st.write(f"- {alert_id}")

            else:
                st.warning("This alert requires manual review.")

                st.write("Status:", result["status"])
                st.write(
                    "Reason:",
                    result.get("review_reason", "Invalid input"),
                )

                if result.get("missing_fields"):
                    st.write("Missing fields:", result["missing_fields"])

                if result.get("invalid_fields"):
                    st.write("Invalid fields:", result["invalid_fields"])

        except Exception as error:
            st.error(f"Unable to analyze alert: {error}")
