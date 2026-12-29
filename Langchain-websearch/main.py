from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI


@tool
def search(query: str) -> str:
    """
        Tool that searches over internet
        Args:
            query (str): The search query
        Returns:
            str: The search results
    """
    print(f"Searching for: {query}")
    # Implement your web search logic here
    return "Tokyo weather is 25°C, sunny with a chance of rain in the evening."

llm = ChatOllama(
        model="llama3.2",
        temperature=0.7
)
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-websearch!")
    result = agent.invoke({"messages": [HumanMessage(content="What is the weather in Tokyo?")]})
    print(result)


if __name__ == "__main__":
    main()
    
    