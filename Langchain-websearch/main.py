
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama

from typing import List
from pydantic import BaseModel,Field


load_dotenv()

# tavily = TavilyClient()
# @tool
# def search(query: str) -> str:
#     """
#         Tool that searches over internet
#         Args:
#             query (str): The search query
#         Returns:
#             str: The search results
#     """
#     print(f"Searching for: {query}")
#     # Implement your web search logic here
#     return tavily.search(query=query)


class Source(BaseModel):
    """Scema for a source of information."""
    url: str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for the agent's response."""
    answer: str = Field(description="The answer to the user's query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

llm = ChatOllama(
        model="llama3.2",
        temperature=0.7
)
# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    print("Hello from langchain-websearch!")
    result = agent.invoke({"messages": [HumanMessage(content="Top 3 React jobs in Bangalore?")]})
    print(result)


if __name__ == "__main__":
    main()
    
    