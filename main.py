import os
from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

st.title("ChatBot using Google Generative AI")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    api_key=os.getenv("GEMINI_API_KEY")
)

memory = StreamlitChatMessageHistory(key="chat_history")

# Display past messages
for msg in memory.messages:
    st.chat_message(msg.type).write(msg.content)

# Chat input outside the loop
if user_input := st.chat_input("Hey I'm your chatbot, how can I help you?"):
    st.chat_message("human").write(user_input)
    memory.add_user_message(user_input)

    with st.chat_message("assistant"):
        response = llm.invoke(memory.messages)
        st.write(response.content)
        memory.add_ai_message(response.content)
