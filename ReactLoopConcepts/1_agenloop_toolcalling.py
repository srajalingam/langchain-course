from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)  # Load environment variables from .env file

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage,ToolMessage

from langsmith import traceable

MAX_ITERATIONS = 10
MODEL = "qwen3:4b"
# MODEL = "llama3.2:latest"

@tool
def get_product_price(product_name: str) -> float:
    """
    Get the price of a product.
    """
    print(f"Fetching price for product: {product_name}")
    # Simulate fetching product price from an external source
    product_prices = {
        "laptop": 999.0,
        "smartphone": 699.0,
        "headphones": 199.0,
        "monitor": 299.0
    }
    return product_prices.get(product_name, "Product not found")

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Apply a discount to the price.
    Available tiers: bronze (5%), silver (10%), gold (15%), platinum (20%)
    """
    print(f"Applying discount: {discount_tier}% to price: {price}")
    discount_tiers = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
        "platinum": 20
    }

    discounted_price = discount_tiers.get(discount_tier, 0)
    return round(price * (1 - discounted_price / 100), 2)


# Agent loop 

@traceable(name="agent_loop", tags=["agent", "loop"])
def run_agent(question:str):
    tools = [get_product_price, apply_discount]
    tool_dict = {tool.name: tool for tool in tools}

    llm = init_chat_model(f"ollama:{MODEL}", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Initial question: {question}")
    print("=" *60)

    messages=[
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. You have access to the following tools:\n"
                "you have access to a product catalog tool."
                "and a discount tool."
                "STRICT RULES - You must follow these exactly:\n"
                "1.Never guess or assume any product price. "
                "you must call get_product_price to get the price of a product.\n"
                "2.Only apply a discount after you have obtained the product price. "
                "a price from get_product_price is required before calling apply_discount.\n"
                "returned by get_product_price - do not guess a price.\n"
                "3.Never calculate a discount percentage yourself using math. "
                "use the apply_discount tool instead."
                "4. If the user does not specify a discount tier," \
                "ask them which tier to use - do not assume one.\n"
            )
        ),
        HumanMessage(content=question)
    ]

    for iteration in range(1,MAX_ITERATIONS+1):
        print(f"Iteration {iteration}------")

        ai_message = llm_with_tools.invoke(messages)

        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print("No tool calls detected. Final response:")
            print(ai_message.content)
            return ai_message.content

        # process only the first tool call for simplicity
        tool_call = tool_calls[0]
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_call_id = tool_call.get("id")

        print(f"Processing tool call: {tool_name} with args: {tool_args}")

        tool_to_call = tool_dict.get(tool_name)
        if tool_to_call is None:
            raise ValueError(f"Tool {tool_name} not found.")

        observation = tool_to_call.invoke(tool_args)
        print(f" [Tool Result]: {observation}")

        messages.append(ai_message)
        messages.append(ToolMessage(
            content=str(observation),
            tool_name=tool_name,
            tool_call_id=tool_call_id
        ))
    print("Max iterations reached. Final response:")
    print(ai_message.content)

if __name__ == "__main__":
    print("Starting agent loop...")
    question = "What is the price of a laptop after applying a gold discount?"
    result=run_agent(question)
    print(f"Result: {result}")