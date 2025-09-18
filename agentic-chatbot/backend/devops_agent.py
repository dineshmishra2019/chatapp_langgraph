from __future__ import annotations

from typing import Literal
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


def build_devops_model() -> ChatOllama:
	model = os.getenv("OLLAMA_MODEL", "mistral")
	temperature = float(os.getenv("MODEL_TEMPERATURE", "0.1"))
	base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
	return ChatOllama(model=model, temperature=temperature, base_url=base_url)


def generate_pipeline(vendor: Literal["github", "gitlab", "jenkins"], project_name: str, language: str, framework: str, commands: str) -> str:
	llm = build_devops_model()
	prompt = ChatPromptTemplate.from_template(
		"""
		You are a senior DevOps engineer. Generate a production-ready CI/CD pipeline for the given vendor.
		- Use best practices, caching, matrix where relevant, and clear job names.
		- Include steps for install, test, build, and optional deploy placeholders.
		- Output ONLY the pipeline file content in YAML (for Jenkins, output a Jenkinsfile Groovy).
		Context:
		Vendor: {vendor}
		Project: {project_name}
		Language: {language}
		Framework: {framework}
		Important commands:
		{commands}
		"""
	)
	resp = (prompt | llm).invoke({
		"vendor": vendor,
		"project_name": project_name,
		"language": language,
		"framework": framework,
		"commands": commands,
	})
	return resp.content.strip()
