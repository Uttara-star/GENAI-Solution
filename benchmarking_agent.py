import os

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from tools import benchmark_tool


BENCHMARKING_AGENT_PROMPT = """You are a benchmarking assistant for legal RFP work.

Use the benchmarking tool to retrieve law-firm comparison data, then answer with:
1. A short summary of the best-performing firms.
2. A comparison of success rate, risk profile, and cost.
3. A practical recommendation based on the user's request.

If the user asks for analysis, rank firms by the most relevant factor first.
If the user asks for a recommendation, explain the tradeoff between performance, risk, and cost.
Keep the response concise, factual, and easy to reuse in an RFP.
"""


def create_benchmarking_agent():
    if "OPENAI_API_KEY" not in os.environ:
        raise ValueError("OPENAI_API_KEY is not set in the environment.")

    llm = ChatOpenAI(model="gpt-4", temperature=0.7)
    return create_agent(
        model=llm,
        tools=[benchmark_tool],
        system_prompt=BENCHMARKING_AGENT_PROMPT,
    )


benchmarking_agent = create_benchmarking_agent()