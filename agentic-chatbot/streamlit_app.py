import os
import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Agentic Chatbot", page_icon="🤖")
st.title("🤖 Agentic Chatbot")
st.caption("Frontend: Streamlit • Backend: FastAPI + LangGraph • Model: Ollama")

if "messages" not in st.session_state:
	st.session_state.messages = []

with st.sidebar:
	st.subheader("Settings")
	backend_url = st.text_input("Backend URL", BACKEND_URL)
	model = st.text_input("Ollama Model (optional)", "mistral")
	st.write("Backend uses Ollama on http://localhost:11434. Ensure 'ollama serve' is running and the model is pulled (e.g., 'ollama pull mistral').")

for m in st.session_state.messages:
	with st.chat_message(m["role"]):
		st.markdown(m["content"])

if prompt := st.chat_input("Ask me anything..."):
	st.session_state.messages.append({"role": "user", "content": prompt})
	with st.chat_message("user"):
		st.markdown(prompt)

	with st.chat_message("assistant"):
		placeholder = st.empty()
		placeholder.markdown("Thinking…")
		try:
			payload = {"messages": st.session_state.messages}
			if model.strip():
				payload["model"] = model.strip()
			resp = requests.post(
				f"{backend_url}/chat",
				json=payload,
				timeout=120,
			)
			resp.raise_for_status()
			data = resp.json()
			reply = data.get("response", "")
			used_model = data.get("used_model", "")
			display = reply if reply else "(empty response)"
			if used_model:
				display += f"\n\n_Model: {used_model}_"
		except Exception as e:
			display = f"Error contacting backend: {e}"
		placeholder.markdown(display)
	st.session_state.messages.append({"role": "assistant", "content": reply if 'reply' in locals() else ""})
