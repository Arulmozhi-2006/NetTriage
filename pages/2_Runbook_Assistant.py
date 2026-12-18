
import streamlit as st

from app.services.runbooks import create_runbook_service


st.set_page_config(
    page_title="Runbook Assistant",
    page_icon=":material/menu_book:",
    layout="wide",
)


@st.cache_resource
def get_service():
    return create_runbook_service()


st.title(":material/menu_book: Runbook Assistant")
st.write(
    "Find relevant operational runbooks using lexical "
    "and semantic similarity."
)

st.divider()

st.subheader("Search Runbooks")

st.write(
    "Describe the network alert, observed behaviour, "
    "or operational issue."
)

with st.form("runbook_search_form"):

    query = st.text_area(
        "Alert Description",
        placeholder=(
            "e.g. Request failures increased significantly "
            "with repeated timeout errors."
        ),
        height=120,
    )

    submitted = st.form_submit_button(
        "Find Runbooks",
        type="primary",
        use_container_width=True,
    )


if submitted:

    if not query.strip():
        st.warning("Please enter an alert description.")

    else:
        try:
            service = get_service()

            results = service.search(
                query=query.strip(),
                top_k=3,
            )

            st.divider()
            st.subheader("Search Results")

            if not results:

                st.warning(
                    "No sufficiently relevant runbook was found. "
                    "The query was rejected by the abstention "
                    "threshold (0.30)."
                )

                st.info(
                    "Try providing more specific information "
                    "about the alert or its observed symptoms."
                )

            else:

                st.success(
                    f"Found {len(results)} relevant runbook(s)."
                )

                for result in results:

                    with st.container(border=True):

                        st.markdown(
                            f"**Rank {result['rank']} "
                            f"· {result['runbook_id']}**"
                        )

                        st.subheader(result["title"])

                        st.write(
                            f"**Operational Route:** "
                            f"{result['route']}"
                        )

                        st.write("**Signal Features**")
                        st.write(result["signal_features"])

                        st.write("**Recommended Guidance**")
                        st.write(result["guidance"])

                        st.divider()

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Lexical Similarity",
                            f"{result['lexical_score']:.4f}",
                        )

                        col2.metric(
                            "Semantic Similarity",
                            f"{result['dense_score']:.4f}",
                        )

                        col3.metric(
                            "Combined Similarity",
                            f"{result['combined_score']:.4f}",
                        )

        except Exception as error:

            st.error(
                f"Unable to search runbooks: {error}"
            )