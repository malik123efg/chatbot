from dotenv import load_dotenv
import os
import json
import time
import streamlit as st 

from langchain_groq import ChatGroq # for selecting models
from langchain_core.chat_history import InMemoryChatMessageHistory # for temp memory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# Setup 
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(page_title="Chatbot with Memory", page_icon="💬")
st.title("💬 Groq Chatbot with Memory")

# sidebar controls
with st.sidebar:
    st.subheader("Chatbot Controls")
    model_name = st.selectbox(
        "Groq Models",
        ["llama-3.3-70b-versatile","llama-3.1-8b-instant","openai/gpt-oss-20b","openai/gpt-oss-120b"],
        index=1
    )

    temperature = st.slider("Temperature (Creativity)", 0.0,1.0,0.7)

    max_tokens = st.slider("Max Tokens", 50, 300, 150)

    system_prompt = st.text_area(
        "System prompt (rules)",
        value = "You are the smartest assistant who always give concise. Use short, clear explanations."
    )

    st.caption("Tip: Lower temperature for straightforward task; raise for brainstorming.")

    if st.button(" 🧹 Clear Chat"):
        st.session_state.pop("history",None)
        st.rerun()


# API key guard
if not GROQ_API_KEY:
    st.error(" 🔑 Your API key is missing, please add it to your .env")
    st.stop()

# Initializing single history
if "history" not in st.session_state:
    st.session_state.history = InMemoryChatMessageHistory()

# LLM  + prompt + chain

llm = ChatGroq(
    model = model_name,
    temperature= temperature,
    max_tokens= max_tokens
)

prompt = ChatPromptTemplate.from_messages([
    ("system","{system_prompt}"),
    MessagesPlaceholder(variable_name="history"),
    ("human","{input}")
])

chain = prompt | llm | StrOutputParser()

chat_with_history = RunnableWithMessageHistory(
    chain,
    lambda session_id: st.session_state.history,
    input_messages_key="input",
    history_messages_key="history"
)


# render existing conversation
# only show human/ai message (skip system message if present)
for msg in st.session_state.history.messages:
    role = getattr(msg, "type", None) or getattr(msg, "role", "")
    content = msg.content 
    if role == "human":
        st.chat_message("user").write(content)
    elif role in ("ai","assistant"):
        st.chat_message("assistant").write(content)


# handle user turn
user_input = st.chat_input("Type your message here...")

if user_input:
    # Display the user message in the UI
    st.chat_message("user").write(user_input)

    # invoke the chain with history tracking
    # session_id can be any stable string; using "default" for single-user app

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            response_text = chat_with_history.invoke(
                {"input": user_input, "system_prompt": system_prompt},
                config={"configurable": {"session_id": "default"}},
            )
        except Exception as e:
            st.error(f"Model Error: {e}")
            response_text = ""

        # typing effect (optional)
        typed = ""

        for ch in response_text:
            typed += ch
            placeholder.markdown(typed)


# Download Chat
if st.session_state.history.messages:
    export = []

    for m in st.session_state.history.messages:
        role = getattr(m, "type", None) or getattr(m, "role","")
        if role == "human":
            export.append({"role":"user","text": m.content})
        elif role in ("ai", "assistant"):
            export.append({"role":"assistant","text":m.content})


    st.download_button(
        " ⬇️ Download chat JSON",
        data = json.dumps(export, ensure_ascii=False, indent=2),
        file_name="chat_history.json",
        mime="application/json",
        use_container_width=True
    )
