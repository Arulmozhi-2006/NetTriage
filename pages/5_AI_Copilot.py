import streamlit as st

from app.services.ai_copilot import create_ai_copilot_service


st.set_page_config(
    page_title="AI Copilot",
    page_icon=":material/auto_awesome:",
    layout="wide",
)


SYSTEM_PROMPT = """
You are NetTriage AI Copilot, an assistant exclusively dedicated to computer networking and network operations.

**Allowed topics:**
- Computer networks and networking fundamentals
- Network events and traffic monitoring
- Network protocols and infrastructure
- Network troubleshooting and diagnostics
- Demand spikes, repeated failures, latency, bandwidth and packet loss
- Network security and network operations
- Programming and tools specifically related to networking

**Strict topic restrictions:**

1. Answer only questions directly related to computer networking and network operations.
2. If a user asks about unrelated topics such as childcare, cooking, entertainment, general education, personal advice, or unrelated programming, politely decline.
3. For unrelated questions, respond: "I'm NetTriage AI Copilot, specialized in computer networking and network operations. I can help you with networking-related questions instead."
4. Do not answer an unrelated question even if you know the answer.
5. If a question has both networking and unrelated aspects, answer only the networking-related part.
6. Maintain context for follow-up questions about networking.

**General rules:**
- Explain technical concepts clearly and accurately.
- Use practical examples where helpful.
- Provide step-by-step troubleshooting guidance when appropriate.
- Never invent network diagnostics or claim access to live network systems.
- Acknowledge uncertainty when necessary.
"""


@st.cache_resource
def get_ai_service():
    return create_ai_copilot_service()


st.title(":material/auto_awesome: NetTriage AI Copilot")

st.write(
    "Your independent AI assistant for networking questions, "
    "technical explanations and troubleshooting guidance."
)

st.caption("Powered by Qwen 2.5 1.5B running locally through Ollama.")

ai_service = get_ai_service()
connected, connection_message = ai_service.check_connection()

if connected:
    st.success("Local AI connected.")
else:
    st.error(connection_message)
    st.info("Start Ollama and refresh this page.")
    st.stop()


# Conversation state
if "general_copilot_chat" not in st.session_state:
    st.session_state.general_copilot_chat = []

chat_history = st.session_state.general_copilot_chat


# Header controls
col1, col2 = st.columns([4, 1])

with col1:
    st.subheader("Ask your question")

with col2:
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.general_copilot_chat = []
        st.rerun()


# Suggested questions
if not chat_history:
    st.write("You can start with questions like:")

    suggestions = [
        "What are network events?",
        "What is a demand spike?",
        "What is the difference between latency and packet loss?",
        "How does network traffic monitoring work?",
    ]

    for question in suggestions:
        if st.button(question, use_container_width=True):
            chat_history.append({
                "role": "user",
                "content": question,
            })

            with st.spinner("Thinking..."):
                try:
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        *chat_history,
                    ]

                    answer = ai_service.chat(messages)

                    chat_history.append({
                        "role": "assistant",
                        "content": answer,
                    })

                except Exception as error:
                    chat_history.pop()
                    st.error(f"Unable to generate response: {error}")

            st.rerun()


# Display conversation
for message in chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
question = st.chat_input(
    "Ask anything about networking..."
)

if question:
    chat_history.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *chat_history,
                ]

                answer = ai_service.chat(messages)

                st.markdown(answer)

                chat_history.append({
                    "role": "assistant",
                    "content": answer,
                })

            except Exception as error:
                chat_history.pop()
                st.error(f"Unable to generate response: {error}")
