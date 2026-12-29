
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama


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

llm = ChatOllama(
        model="llama3.2",
        temperature=0.7
)
# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-websearch!")
    result = agent.invoke({"messages": [HumanMessage(content="Top 3 React jobs in Bangalore?")]})
    print(result)


if __name__ == "__main__":
    main()
    
    