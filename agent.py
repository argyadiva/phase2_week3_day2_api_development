"""Cafe agent: menu facts, one lookup tool, and a chat model."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

MENU = {"espresso": 20000, "latte": 30000, "tea": 15000}
SYSTEM_PROMPT = """You are a small cafe's menu assistant.
Use get_menu_price for menu prices. Prices are in Indonesian rupiah (IDR).
Never invent a menu item or price. If an item is not found, say so.
Keep answers friendly and short. You can explain the menu but cannot place orders.
"""
# Keep classroom runs short.
RUN_CONFIG = {"recursion_limit": 8}
RUN_TIMEOUT_SECONDS = 60


@tool
def get_menu_price(item: str) -> str:
    """Look up one cafe menu item's price in IDR, for example latte or tea."""
    # Match inputs such as " LATTE " to the menu key "latte".
    name = item.strip().lower()
    price = MENU.get(name)
    if price is None:
        return f"Menu item '{name}' not found. Available items: {', '.join(MENU)}."
    return f"{name}: IDR {price:,}"


def build_agent():
    """Create the agent. This does not ask the model a question yet."""
    # 1. Read settings from this lab's .env file.
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("API_KEY", "").strip()
    model_name = os.getenv("AGENT_MODEL", "").strip()
    if not api_key or not model_name:
        raise ValueError("Set API_KEY and AGENT_MODEL in this lab's .env file.")

    # 2. Configure the model connection.
    model = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=os.getenv("API_BASE_URL") or None,
        use_responses_api=False,
        reasoning_effort=os.getenv("REASONING_EFFORT") or None,
        timeout=30,
        max_retries=0,
        max_tokens=300,
    )
    # 3. Give the model its tool and instructions.
    return create_agent(model=model, tools=[get_menu_price], system_prompt=SYSTEM_PROMPT)


def text_only(message: BaseMessage) -> str:
    """Keep visible text; skip tool arguments and reasoning blocks."""
    if isinstance(message.content, str):
        return message.content
    text_parts = []
    for block in message.content:
        if isinstance(block, str):
            text_parts.append(block)
        elif block.get("type") == "text":
            text_parts.append(block.get("text", ""))
    return "".join(text_parts)
