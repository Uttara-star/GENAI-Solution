import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from benchmarking_agent import create_benchmarking_agent
from recommendation_agent import create_recommendation_agent


st.set_page_config(
    page_title="GENAI RFP Engine",
    page_icon="📄",
    layout="wide",
)

st.title("GENAI RFP Engine")
st.caption("Git-backed Streamlit app for benchmarking and recommendation workflows.")


def get_api_key() -> str | None:
    try:
        return st.secrets["OPENAI_API_KEY"]
    except (StreamlitSecretNotFoundError, KeyError):
        return os.getenv("OPENAI_API_KEY")


def prepare_environment() -> str | None:
    api_key = get_api_key()
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    return api_key


def extract_agent_text(result) -> str:
    if isinstance(result, str):
        return result

    if isinstance(result, dict):
        if result.get("messages"):
            last_message = result["messages"][-1]
            content = getattr(last_message, "content", None)
            if content:
                return content
        if result.get("output"):
            return str(result["output"])

    return str(result)


@st.cache_resource
def load_agents():
    benchmarking_agent = create_benchmarking_agent()
    recommendation_agent = create_recommendation_agent()
    return benchmarking_agent, recommendation_agent


api_key = prepare_environment()

if not api_key:
    st.error("Set OPENAI_API_KEY in Streamlit secrets or environment variables to enable the app.")
    st.stop()

benchmarking_agent, recommendation_agent = load_agents()

left_column, right_column = st.columns(2)

with left_column:
    st.subheader("Recommendation Request")
    recommendation_prompt = st.text_area(
        "Enter the business problem or RFP request",
        height=220,
        placeholder="Describe the solution, customer problem, key differentiators, architecture, cost, and future-proofing goals.",
    )
    recommendation_run = st.button("Generate Recommendation", type="primary")

with right_column:
    st.subheader("Benchmark Query")
    benchmark_prompt = st.text_area(
        "Enter the comparison question",
        height=220,
        placeholder="Ask for firm comparisons, market positioning, or a benchmark summary.",
    )
    benchmark_run = st.button("Generate Benchmark Summary")

if recommendation_run:
    if not recommendation_prompt.strip():
        st.warning("Enter a recommendation request first.")
    else:
        with st.spinner("Generating recommendation..."):
            result = recommendation_agent.invoke(
                {"messages": [{"role": "user", "content": recommendation_prompt}]}
            )
        st.subheader("Recommendation Output")
        st.write(extract_agent_text(result))

if benchmark_run:
    if not benchmark_prompt.strip():
        st.warning("Enter a benchmark query first.")
    else:
        with st.spinner("Generating benchmark summary..."):
            result = benchmarking_agent.invoke(
                {"messages": [{"role": "user", "content": benchmark_prompt}]}
            )
        st.subheader("Benchmark Output")
        st.write(extract_agent_text(result))

with st.expander("Deployment notes"):
    st.markdown(
        """
        - Connect this repository to Streamlit Community Cloud or another Git-backed host.
        - Use `app.py` as the entrypoint.
        - Set `OPENAI_API_KEY` in Streamlit secrets or the hosting environment.
        - The app loads the latest code directly from the connected Git branch on each deployment.
        """
    )
