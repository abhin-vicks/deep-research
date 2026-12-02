from agents import Agent, WebSearchTool, ModelSettings, function_tool
from dotenv import load_dotenv
import os
from exa_py import Exa

load_dotenv(override=True)
MODEL_NAME = os.getenv("DEFAULT_MODEL_NAME", "gpt-5.4-mini")
exa_api_key = os.getenv("EXA_API_KEY")
exa = Exa(api_key=exa_api_key)

@function_tool
def web_search(query: str) -> str:
    """Search the web for the given query and return the top results with highlights."""
    response = exa.search(
        query,
        type="auto",
        num_results=5,
        contents={"highlights": True},
    )
    chunks = []
    for r in response.results:
        highlights = " ".join(r.highlights or [])
        chunks.append(f"Title: {r.title}\nURL: {r.url}\n{highlights}")
    return "\n\n---\n\n".join(chunks)

INSTRUCTIONS = """
You are a research assistant. Given a search term, you search the web for that term and 
produce a concise summary of the results. The summary must 2-3 paragraphs and less than 300 words.
Capture the main points and be succinct. Reply only with the summary.
"""

settings = ModelSettings(tool_choice="required")
tools = [web_search]

search_agent = Agent(name="Search Agent", instructions=INSTRUCTIONS, tools=tools, model=MODEL_NAME, model_settings=settings)