import streamlit as st
from datetime import datetime, timedelta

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


st.title(":material/notifications_active: Alert Triage")
st.write("Submit a network alert for AI-assisted classification.")

st.divider()

st.subheader("Alert Information")

with st.form("alert_form"):
    col1, col2 = st.columns(2)

    with col1:
        evidence_id = st.text_input(
            "Evidence ID",
            placeholder="e.g. MANUAL:W001"
        )
        run_id = st.text_input(
            "Run ID",
            placeholder="e.g. RUN_001"
        )
        window_id = st.text_input(
            "Window ID",
            placeholder="e.g. W001"
        )
        requests = st.number_input(
            "Total Requests",
            min_value=0,
            value=None,
            placeholder="e.g. 500"
        )
        failures = st.number_input(
            "Total Failures",
            min_value=0,
            value=None,
            placeholder="e.g. 50"
        )

    with col2:
        duration_s = st.number_input(
            "Duration (seconds)",
            min_value=1,
            value=None,
            placeholder="e.g. 300"
        )
        request_rate = st.number_input(
            "Request Rate",
            min_value=0.0,
            value=None,
            placeholder="e.g. 1.666667"
        )
        failure_fraction = st.number_input(
            "Failure Fraction",
            min_value=0.0,
            max_value=1.0,
            value=None,
            placeholder="e.g. 0.100000"
        )
        request_rate_change = st.number_input(
            "Request Rate Change",
            value=None,
            placeholder="e.g. 0.250000"
        )

    window_start = st.text_input(
        "Window Start",
        placeholder="e.g. 2026-12-15T10:00:00"
    )
    window_end = st.text_input(
        "Window End",
        placeholder="e.g. 2026-12-15T10:05:00"
    )

    submitted = st.form_submit_button(
        "Analyze Alert",
        type="primary",
        use_container_width=True
    )


if submitted:

    if failures > requests:
        st.error("Failures cannot exceed total requests.")

    elif not evidence_id.strip() or not run_id.strip() or not window_id.strip():
        st.error("Evidence ID, Run ID, and Window ID are required.")

    else:
        try:
            start = datetime.strptime(
                window_start,
                "%Y-%m-%dT%H:%M:%S",
            )
            end = datetime.strptime(
                window_end,
                "%Y-%m-%dT%H:%M:%S",
            )

            if end <= start:
                raise ValueError("Window end must be after window start.")

            record = {
                "evidence_id": evidence_id.strip(),
                "run_id": run_id.strip(),
                "window_id": window_id.strip(),
                "window_start": window_start,
                "window_end": window_end,
                "requests": int(requests),
                "failures": int(failures),
                "duration_s": int(duration_s),
                "request_rate": float(request_rate),
                "failure_fraction": float(failure_fraction),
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
                st.write("Reason:", result.get("review_reason", "Invalid input"))

                if result.get("missing_fields"):
                    st.write("Missing fields:", result["missing_fields"])

        except ValueError as error:
            st.error(f"Invalid input: {error}")

        except Exception as error:
            st.error(f"Unable to analyze alert: {error}")
