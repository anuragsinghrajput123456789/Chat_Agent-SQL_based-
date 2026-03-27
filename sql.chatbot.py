from dotenv import load_dotenv
import os
import streamlit as st

load_dotenv()

# LLM
from langchain_groq import ChatGroq

# SQL
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit

# Agent
from langchain.agents import create_agent

# Memory
from langgraph.checkpoint.memory import InMemorySaver


# -------------------- DATABASE --------------------
db = SQLDatabase.from_uri("sqlite:///my_tasks.db")

db.run(
    """
    CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        description TEXT,
        status TEXT CHECK (status IN ('pending', 'in_progress', 'completed')) DEFAULT 'pending',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
"""
)

# -------------------- PROMPT --------------------
system_prompt = """
You are a SQL assistant.

Rules:
- Convert user requests into SQL queries.
- Use the 'tasks' table only.
- Return clean, human-readable answers.
"""

# -------------------- MODEL --------------------
model = ChatGroq(model="openai/gpt-oss-20b", streaming=True)

# -------------------- TOOLS --------------------
toolkit = SQLDatabaseToolkit(db=db, llm=model)
tools = toolkit.get_tools()

# -------------------- MEMORY --------------------
memory = InMemorySaver()


# -------------------- AGENT --------------------
@st.cache_resource
def get_agent():
    return create_agent(
        model=model, tools=tools, checkpointer=memory, system_prompt=system_prompt
    )


agent = get_agent()

# -------------------- UI --------------------
st.title("TaskBot - Manage your todos")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for message in st.session_state.messages:
    st.chat_message(message["role"]).markdown(message["content"])

# Input
prompt = st.chat_input("Ask me to manage your tasks")

if prompt:
    # Show user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # AI response
    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            response = agent.invoke(
                {"messages": [{"role": "user", "content": prompt}]},
                {"configurable": {"thread_id": "1"}},
            )

            result = response["messages"][-1].content
            st.markdown(result)

            # Save AI message
            st.session_state.messages.append({"role": "assistant", "content": result})

