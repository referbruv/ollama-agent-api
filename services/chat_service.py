import json
import logging
import os
import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from prompts import SYSTEM_PROMPT_TEMPLATE, USER_MESSAGE_TEMPLATE

logger = logging.getLogger(__name__)

import ast
import math

ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}

ALLOWED_BINARY_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}

ALLOWED_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPS:
        return ALLOWED_UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINARY_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero")
        return ALLOWED_BINARY_OPS[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ALLOWED_FUNCTIONS
        and not node.keywords
    ):
        args = [_eval_ast(arg) for arg in node.args]
        return ALLOWED_FUNCTIONS[node.func.id](*args)
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions and functions (sqrt, abs, round)."""
    logger.info("Tool 'calculator' invoked with expression: %s", expression)
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast(tree)
        return str(result)
    except Exception as exc:
        logger.warning("Calculator failed for '%s': %s", expression, exc)
        return f"Error evaluating expression: {exc}"


def _extract_valid_json(raw_text: str) -> dict[str, str]:
    """Guard to ensure the model output is parsed into a valid {'response': ...} JSON object."""
    logger.info("Running JSON output guard on model response")
    cleaned = raw_text.strip()

    # Strip optional ```json ... ``` fences if a model adds them
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    parsed: Any
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError("Model output did not contain valid JSON.")
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict) or "response" not in parsed:
        raise ValueError("JSON output missing required 'response' key.")

    return {"response": str(parsed["response"])}


def process_chat_question(text: str, subject: str) -> dict[str, str]:
    """Run the LangChain agent against local Ollama and return a guarded JSON response."""
    logger.info("Step 1: Loading Ollama configuration from environment variables")
    model_name = os.getenv("OLLAMA_MODEL", "llama3.1")
    base_url = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    api_key = os.getenv("OLLAMA_API_KEY", "")
    num_ctx = os.getenv("OLLAMA_CONTEXT_LENGTH", "2048")

    logger.info(
        "Step 2: Initializing ChatOllama (model=%s, base_url=%s, api_key_set=%s, num_ctx=%s)",
        model_name,
        base_url,
        bool(api_key),
        num_ctx
    )
    client_kwargs: dict[str, Any] = {}
    if api_key:
        client_kwargs["headers"] = {"Authorization": f"Bearer {api_key}"}

    llm = ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=0,
        num_ctx=num_ctx,
        **client_kwargs
    )

    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(subject=subject)
    user_message = USER_MESSAGE_TEMPLATE.format(text=text)

    logger.info("Step 3: Creating agent with tools and subject-specific system prompt")
    agent = create_agent(
        model=llm,
        tools=[calculator],
        system_prompt=system_prompt,
    )

    logger.info("Step 4: Invoking agent for subject='%s'", subject)
    agent_result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]}
    )

    logger.info("Step 5: Extracting final message from agent result")
    messages = agent_result.get("messages", [])
    if not messages:
        raise RuntimeError("Agent returned no messages.")

    final_content = messages[-1].content
    raw_output = final_content if isinstance(final_content, str) else str(final_content)

    logger.info(f"received response: {raw_output}")

    logger.info("Step 6: Validating JSON response guard")
    guarded_payload = _extract_valid_json(raw_output)

    logger.info("Step 7: Returning guarded JSON response")
    return guarded_payload