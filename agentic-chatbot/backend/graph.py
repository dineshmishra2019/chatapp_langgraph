from __future__ import annotations

import os
from typing import Literal, TypedDict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import Tool

from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults

from langgraph.graph import StateGraph, END


class AgentState(TypedDict):
	messages: List[BaseMessage]
	next: Literal["agent", "tool"]


def build_tools() -> list[Tool]:
	tools: list[Tool] = []
	tavily_api_key = os.getenv("TAVILY_API_KEY")
	if tavily_api_key:
		tools.append(TavilySearchResults(max_results=5))
	return tools


def build_ollama(model_override: Optional[str] = None) -> Tuple[ChatOllama, str]:
	model = model_override or os.getenv("OLLAMA_MODEL", "mistral")
	temperature = float(os.getenv("MODEL_TEMPERATURE", "0.2"))
	base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
	llm = ChatOllama(model=model, temperature=temperature, base_url=base_url, num_ctx=1024)
	return llm, f"ollama:{model}"


def should_use_tool(state: AgentState) -> Literal["agent", "tool"]:
	last_user = state["messages"][-1].content.lower()
	if any(keyword in last_user for keyword in ["search", "web", "latest", "news"]):
		return "tool"
	return "agent"


def agent_node(state: AgentState, llm: ChatOllama):
	prompt = ChatPromptTemplate.from_messages([
		("system", "You are an agentic assistant. Use tools when needed. Be concise."),
		MessagesPlaceholder("messages"),
	])
	chain = prompt | llm
	result = chain.invoke({"messages": state["messages"]})
	return {"messages": [result]}


def tool_node(state: AgentState, tools: list[Tool], llm: ChatOllama):
	if not tools:
		return agent_node(state, llm)
	tool = tools[0]
	last_user = state["messages"][-1].content
	search_results = tool.run(last_user)
	prompt = ChatPromptTemplate.from_messages([
		("system", "You searched the web. Use the results to answer clearly."),
		("human", "Query: {query}\nResults: {results}"),
	])
	chain = prompt | llm
	result = chain.invoke({"query": last_user, "results": search_results})
	return {"messages": [result]}


def build_graph(model_name: Optional[str]):
	tools = build_tools()
	llm, used_model = build_ollama(model_name)
	graph = StateGraph(AgentState)

	def start(state: AgentState):
		return {"next": should_use_tool(state)}

	graph.add_node("agent", lambda s: agent_node(s, llm))
	graph.add_node("tool", lambda s: tool_node(s, tools, llm))
	graph.set_entry_point("agent")

	graph.add_edge("agent", END)
	graph.add_conditional_edges("agent", lambda s: s.get("next", "agent"), {"tool": "tool", "agent": END})
	graph.add_edge("tool", END)

	return graph.compile(), used_model


def run_graph(user_messages: list[dict], provider: str = "ollama", model: Optional[str] = None) -> Tuple[str, str]:
	messages: List[BaseMessage] = []
	for m in user_messages:
		role = m.get("role")
		content = m.get("content", "")
		if role == "user":
			messages.append(HumanMessage(content=content))
		elif role == "assistant":
			messages.append(AIMessage(content=content))

	# First attempt with requested/default model
	graph, used_model = build_graph(model)
	try:
		result = graph.invoke({"messages": messages, "next": "agent"})
		for msg in reversed(result["messages"]):
			if isinstance(msg, AIMessage):
				return msg.content, used_model
		return "I'm sorry, I could not generate a response.", used_model
	except Exception as e:
		text = str(e)
		# Fallback to a smaller model if memory error
		if "more system memory" in text or "out of memory" in text.lower():
			fallback = os.getenv("OLLAMA_FALLBACK_MODEL", "llama3.2:1b")
			graph2, used2 = build_graph(fallback)
			result = graph2.invoke({"messages": messages, "next": "agent"})
			for msg in reversed(result["messages"]):
				if isinstance(msg, AIMessage):
					return msg.content, used2
			return "I'm sorry, I could not generate a response.", used2
		# Re-raise other errors
		raise
