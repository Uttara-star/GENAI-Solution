import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from tools import benchmark_tool


RECOMMENDATION_AGENT_PROMPT = """You are a recommendation assistant for legal RFP work.

Use the benchmarking tool to retrieve relevant comparison data, then provide a clear recommendation.

Focus on the best option to prioritize, why it is the best fit, and the main tradeoffs.
If data is incomplete, state the assumption and continue with a reasonable answer.
Keep the response concise, factual, and reusable.
"""


def create_recommendation_agent():
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError("OPENAI_API_KEY is not set in the environment.")

    llm = ChatOpenAI(model="gpt-4", temperature=0.7)
    return create_agent(
        model=llm,
        tools=[benchmark_tool],
        system_prompt=RECOMMENDATION_AGENT_PROMPT,
    )


recommendation_agent = create_recommendation_agent()