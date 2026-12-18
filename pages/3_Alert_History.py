
import json
import streamlit as st

from app.database import (
    initialize_database,
    get_alerts,
    get_alert_by_id,
)

st.set_page_config(
    page_title="Alert History",
    page_icon=":material/history:",
    layout="wide",
)

initialize_database()

st.title(":material/history: Alert History")
st.write("Review previously analyzed network alerts.")
st.divider()

# Load all saved alerts
all_alerts = get_alerts()

total_alerts = len(all_alerts)
successful_alerts = sum(
    row["status"] == "success" for row in all_alerts
)
review_alerts = total_alerts - successful_alerts

# Summary metrics
st.subheader("History Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Alerts", total_alerts)
col2.metric("Successful Analyses", successful_alerts)
col3.metric("Needs Review", review_alerts)

st.divider()

# Search and filter
st.subheader("Search Alerts")

col1, col2 = st.columns([2, 1])

with col1:
    search_query = st.text_input(
        "Search by Evidence ID, Run ID, or Window ID",
        placeholder="e.g. MANUAL:TEST001",
    )

with col2:
    available_statuses = sorted({
        row["status"] for row in all_alerts
    })

    selected_status = st.selectbox(
        "Filter by Status",
        ["All"] + available_statuses,
    )

filtered_alerts = get_alerts(
    search=search_query.strip() or None,
    status=selected_status,
)

st.divider()

# Alert records
st.subheader("Alert Records")

if not filtered_alerts:
    st.info("No matching alert records found.")

else:
    st.caption(f"{len(filtered_alerts)} record(s) found.")

    display_rows = []

    for row in filtered_alerts:
        display_rows.append({
            "Record ID": row["id"],
            "Evidence ID": row["evidence_id"],
            "Run ID": row["run_id"],
            "Window ID": row["window_id"],
            "Status": row["status"],
            "Predicted Queue": row["review_queue"] or "Needs Review",
            "Confidence": (
                f"{row['confidence'] * 100:.2f}%"
                if row["confidence"] is not None
                else "N/A"
            ),
            "Analyzed At (UTC)": row["analyzed_at"],
        })

    st.dataframe(
        display_rows,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # Detailed record view
    st.subheader("Alert Details")

    record_options = {
        row["id"]: (
            f"#{row['id']} | {row['evidence_id']} | "
            f"{row['status']}"
        )
        for row in filtered_alerts
    }

    selected_id = st.selectbox(
        "Select an alert to inspect",
        options=list(record_options.keys()),
        format_func=lambda value: record_options[value],
    )

    selected_alert = get_alert_by_id(selected_id)

    if selected_alert:
        st.markdown(f"**Record #{selected_alert['id']}**")
        st.caption(
            f"Analyzed at: {selected_alert['analyzed_at']} (UTC)"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Status",
            selected_alert["status"],
        )

        col2.metric(
            "Review Queue",
            selected_alert["review_queue"] or "Needs Review",
        )

        confidence = selected_alert["confidence"]

        col3.metric(
            "Confidence",
            f"{confidence * 100:.2f}%" if confidence is not None else "N/A",
        )

        if selected_alert["review_reason"]:
            st.warning(selected_alert["review_reason"])

        st.markdown("**Supporting Alerts**")

        supporting_ids = json.loads(
            selected_alert["supporting_alert_ids"] or "[]"
        )

        if supporting_ids:
            for alert_id in supporting_ids:
                st.write(f"- {alert_id}")
        else:
            st.write("No supporting alerts available.")

        st.markdown("**Missing Fields**")
        missing_fields = json.loads(
            selected_alert["missing_fields"] or "[]"
        )
        st.write(missing_fields if missing_fields else "None")

        st.markdown("**Invalid Fields**")
        invalid_fields = json.loads(
            selected_alert["invalid_fields"] or "[]"
        )
        st.write(invalid_fields if invalid_fields else "None")

        st.markdown("**Submitted Input**")
        input_data = json.loads(selected_alert["input_data"])
        st.json(input_data)
