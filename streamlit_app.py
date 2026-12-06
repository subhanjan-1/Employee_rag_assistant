import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_URL = "https://employee-rag-assistant-afcg.onrender.com"

st.set_page_config(
    page_title="Northstar",
    page_icon="⭐",
    layout="wide",
)

# -------------------------
# API helpers
# -------------------------

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/",
            timeout=5,
        )
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


def create_session():
    response = requests.post(
        f"{API_URL}/session",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()["thread_id"]


def send_message(thread_id, message):
    response = requests.post(
        f"{API_URL}/chat",
        json={
            "thread_id": thread_id,
            "message": message,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["answer"]


def delete_session(thread_id):
    response = requests.delete(
        f"{API_URL}/session/{thread_id}",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def run_evaluation():
    response = requests.post(
        f"{API_URL}/evaluate",
        timeout=300,
    )
    response.raise_for_status()
    return response.json()


def percent(value):
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


# -------------------------
# Session state
# -------------------------

if "thread_id" not in st.session_state:
    st.session_state.thread_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None


# -------------------------
# Sidebar
# -------------------------

with st.sidebar:

    st.title("⭐ Northstar")

    st.caption(
        "Employee Knowledge Assistant"
    )

    st.divider()

    api_online = check_api()

    if api_online:
        st.success("API Online")
    else:
        st.error("API Offline")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Chat",
            "RAG Evaluation",
            "About",
        ],
    )

    st.divider()

    if st.session_state.thread_id:
        st.caption("Active session")
        st.code(
            st.session_state.thread_id,
            language=None,
        )


# =========================================================
# CHAT
# =========================================================

if page == "Chat":

    st.title("Northstar Assistant")

    st.caption(
        "Ask questions about company policies, "
        "procedures, travel, leave, remote work, "
        "security and IT guidance."
    )

    if not api_online:
        st.error(
            "Northstar API is not running. "
            "Start FastAPI on port 8080."
        )
        st.stop()

    # Automatically create a session
    if st.session_state.thread_id is None:

        try:
            st.session_state.thread_id = (
                create_session()
            )

        except requests.RequestException as error:
            st.error(
                f"Could not create session: {error}"
            )
            st.stop()

    # Top controls
    col1, col2, col3 = st.columns(
        [1, 1, 4]
    )

    with col1:
        if st.button(
            "New Chat",
            use_container_width=True,
        ):

            try:
                if st.session_state.thread_id:
                    delete_session(
                        st.session_state.thread_id
                    )

                st.session_state.thread_id = (
                    create_session()
                )

                st.session_state.messages = []

                st.rerun()

            except requests.RequestException as error:
                st.error(
                    f"Could not create chat: {error}"
                )

    with col2:
        if st.button(
            "Clear",
            use_container_width=True,
        ):

            try:
                delete_session(
                    st.session_state.thread_id
                )

                st.session_state.messages = []

                st.success(
                    "Conversation cleared."
                )

                st.rerun()

            except requests.RequestException as error:
                st.error(
                    f"Could not clear conversation: {error}"
                )

    st.divider()

    # Welcome screen
    if not st.session_state.messages:

        st.info(
            "Ask a question to start a conversation."
        )

        st.markdown("#### Example questions")

        examples = [
            "What is the domestic hotel ceiling?",
            "How many annual leave days do employees receive?",
            "Can I work remotely three days per week?",
            "What should I do if I receive a phishing email?",
            "How many days are there from 2026-12-10 to 2026-12-15?",
            "My expenses are 6500, 850 and 1200. What is the total?",
        ]

        for example in examples:
            st.write(f"• {example}")

    # Existing chat
    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):
            st.markdown(
                message["content"]
            )

    question = st.chat_input(
        "Ask Northstar..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        try:

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching company knowledge..."
                ):

                    answer = send_message(
                        st.session_state.thread_id,
                        question,
                    )

                st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
            })

        except requests.exceptions.Timeout:
            st.error(
                "Northstar took too long to respond."
            )

        except requests.RequestException as error:
            st.error(
                f"Chat request failed: {error}"
            )


# =========================================================
# EVALUATION
# =========================================================

elif page == "RAG Evaluation":

    st.title("RAG Evaluation Dashboard")

    st.caption(
        "Evaluate retrieval and generation quality "
        "against Northstar's ground-truth dataset."
    )

    if not api_online:
        st.error(
            "Northstar API is not running."
        )
        st.stop()

    if st.button(
        "Run Evaluation",
        type="primary",
    ):

        try:

            with st.spinner(
                "Running ground-truth evaluation..."
            ):

                st.session_state.evaluation = (
                    run_evaluation()
                )

        except requests.exceptions.Timeout:
            st.error(
                "Evaluation timed out."
            )

        except requests.RequestException as error:
            st.error(
                f"Evaluation failed: {error}"
            )

    evaluation = (
        st.session_state.evaluation
    )

    if evaluation is None:
        st.info(
            "Run an evaluation to view "
            "retrieval and generation metrics."
        )
        st.stop()

    summary = evaluation.get(
        "summary",
        {},
    )

    results = evaluation.get(
        "results",
        [],
    )

    top_k = evaluation.get(
        "top_k",
        5,
    )

    # Overview metrics
    st.subheader("Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Test Cases",
        evaluation.get(
            "dataset_size",
            0,
        ),
    )

    c2.metric(
        f"Recall@{top_k}",
        percent(
            summary.get(
                f"recall@{top_k}"
            )
        ),
    )

    c3.metric(
        "MRR",
        percent(
            summary.get(
                "reciprocal_rank"
            )
        ),
    )

    c4.metric(
        "ROUGE-L",
        percent(
            summary.get(
                "rougeL"
            )
        ),
    )

    c5.metric(
        "Keyword Coverage",
        percent(
            summary.get(
                "keyword_coverage"
            )
        ),
    )

    st.divider()

    # Retrieval
    st.subheader(
        "Retrieval Quality"
    )

    retrieval_metrics = {
        f"Precision@{top_k}":
            summary.get(
                f"precision@{top_k}",
                0,
            ),
        f"Recall@{top_k}":
            summary.get(
                f"recall@{top_k}",
                0,
            ),
        f"Hit Rate@{top_k}":
            summary.get(
                f"hit_rate@{top_k}",
                0,
            ),
        "MRR":
            summary.get(
                "reciprocal_rank",
                0,
            ),
        "MAP":
            summary.get(
                "average_precision",
                0,
            ),
        f"nDCG@{top_k}":
            summary.get(
                f"ndcg@{top_k}",
                0,
            ),
    }

    retrieval_df = pd.DataFrame({
        "Metric": retrieval_metrics.keys(),
        "Score": retrieval_metrics.values(),
    })

    fig = px.bar(
        retrieval_df,
        x="Metric",
        y="Score",
        range_y=[0, 1],
        text_auto=".2f",
        title="Retrieval Metrics",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    # Generation
    st.subheader(
        "Generation Quality"
    )

    generation_metrics = {
        "Token F1":
            summary.get(
                "token_f1",
                0,
            ),
        "ROUGE-1":
            summary.get(
                "rouge1",
                0,
            ),
        "ROUGE-2":
            summary.get(
                "rouge2",
                0,
            ),
        "ROUGE-L":
            summary.get(
                "rougeL",
                0,
            ),
        "Keyword Coverage":
            summary.get(
                "keyword_coverage",
                0,
            ),
    }

    generation_df = pd.DataFrame({
        "Metric":
            generation_metrics.keys(),
        "Score":
            generation_metrics.values(),
    })

    fig = px.bar(
        generation_df,
        x="Metric",
        y="Score",
        range_y=[0, 1],
        text_auto=".2f",
        title="Generation Metrics",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    # Detailed results
    st.divider()
    st.subheader(
        "Ground Truth Results"
    )

    rows = []

    for result in results:

        retrieval = result.get(
            "retrieval_metrics",
            {},
        )

        generation = result.get(
            "generation_metrics",
            {},
        )

        rows.append({
            "Test":
                result.get("id"),
            "Category":
                result.get("category"),
            f"Recall@{top_k}":
                retrieval.get(
                    f"recall@{top_k}",
                    0,
                ),
            "MRR":
                retrieval.get(
                    "reciprocal_rank",
                    0,
                ),
            "Token F1":
                generation.get(
                    "token_f1",
                    0,
                ),
            "ROUGE-L":
                generation.get(
                    "rougeL",
                    0,
                ),
            "Keyword Coverage":
                generation.get(
                    "keyword_coverage",
                    0,
                ),
            "Forbidden Rate":
                generation.get(
                    "forbidden_keyword_rate",
                    0,
                ),
        })

    results_df = pd.DataFrame(rows)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True,
    )

    # Test case inspector
    st.divider()
    st.subheader(
        "Test Case Inspector"
    )

    if results:

        test_ids = [
            result["id"]
            for result in results
        ]

        selected_id = st.selectbox(
            "Test case",
            test_ids,
        )

        selected = next(
            result
            for result in results
            if result["id"] == selected_id
        )

        st.markdown("### Question")

        st.write(
            selected.get(
                "question",
                ""
            )
        )

        left, right = st.columns(2)

        with left:

            st.markdown(
                "### Expected Answer"
            )

            st.info(
                selected.get(
                    "expected_answer",
                    ""
                )
            )

        with right:

            st.markdown(
                "### Northstar Answer"
            )

            st.success(
                selected.get(
                    "generated_answer",
                    ""
                )
            )

        left, right = st.columns(2)

        with left:

            st.markdown(
                "### Expected Sources"
            )

            for source in selected.get(
                "expected_sources",
                []
            ):
                st.write(
                    f"• {source}"
                )

        with right:

            st.markdown(
                "### Retrieved Sources"
            )

            for source in selected.get(
                "retrieved_sources",
                []
            ):
                st.write(
                    f"• {source}"
                )


# =========================================================
# ABOUT
# =========================================================

else:

    st.title("About Northstar")

    st.markdown(
        """
### Employee Knowledge Assistant

Northstar combines:

- **RAG** for internal company knowledge
- **Vector retrieval** for document search
- **Gemini** for grounded generation
- **Tools** for deterministic operations
- **Conversation memory** using thread IDs
- **FastAPI** for backend APIs
- **Streamlit** for the frontend
- **Ground-truth evaluation** for RAG quality

### API integration

The UI uses:

- `GET /`
- `POST /session`
- `POST /chat`
- `DELETE /session/{thread_id}`
- `POST /evaluate`

The Streamlit application does not directly access
the vector database or LLM. Those operations remain
behind the FastAPI backend.
"""
    )