from tools import benchmark_tool
import os
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

# Initialize the OpenAI language model
if "OPENAI_API_KEY" not in os.environ:
	raise ValueError("OPENAI_API_KEY is not set in the environment.")

llm = ChatOpenAI(model="gpt-4", temperature=0.7)

# Initialize the agent with the tool
agent = create_agent(model=llm, tools=[benchmark_tool])

