from langchain_core.tools import Tool
import pandas as pd

# Define a function to retrieve benchmarking data from a CSV file
def fetch_benchmark_data(query: str) -> str:
    """
    Retrieves benchmarking data from a CSV file and returns it as a string.

    Parameters:
        query (str): A query from the agent (not used in this example).
    Returns:
        str: Benchmarking data formatted as a string.
    """
    try:
        # Load benchmarking data from benchmarking_data.csv
        data = pd.read_csv("benchmarking_data.csv")
        # Convert data to a string for easier processing
        return data.to_string(index=False)
    except Exception as e:
        return f"Error fetching data: {str(e)}"

# Define the Tool to retrieve benchmarking data
benchmark_tool = Tool(
    name="Benchmark Retrieval Tool",
    func=fetch_benchmark_data,
    description="Fetches benchmarking data for law firms from benchmarking_data.csv."
)