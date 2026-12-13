import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_classic.callbacks import StreamlitCallbackHandler
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv

load_dotenv()

## Arxiv and Wikipedia Tools
api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=250)
arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)

api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=250)
wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)

search = DuckDuckGoSearchRun(name="search")

st.title("LangChain - Chat with Search")
"""
In this example, we are using `StreamlitCallbackHandler` to display the thoughts and actions of an agent in an interactive Streamlit app.
"""

## Sidebar for Settings
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API Key", type="password")

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I am a chatbot who can search the web. How may I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input(placeholder="What is Machine Learning?"):
    if not api_key:
        st.info("Please add your Groq API key in the sidebar to continue.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    # Use a model with reliable native tool-calling support on Groq
    llm = ChatGroq(groq_api_key=api_key, model_name="openai/gpt-oss-120b")
    tools = [search, arxiv, wiki]

    # Build a proper tool-calling prompt with chat_history and agent_scratchpad
    agent_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that can search the web, Wikipedia, and arXiv."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_tool_calling_agent(llm, tools, agent_prompt)
    search_agent = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

    # Convert prior messages (excluding the current prompt) into LangChain message objects
    chat_history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages[:-1]
    ]

    with st.chat_message("assistant"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        response = search_agent.invoke(
            {"input": prompt, "chat_history": chat_history},
            config={"callbacks": [st_cb]}
        )
        output = response["output"]
        st.session_state.messages.append({"role": "assistant", "content": output})
        st.write(output)
