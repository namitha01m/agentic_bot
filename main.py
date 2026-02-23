from llm.llm_provider import get_llm
from memory.vector_store import VectorMemory
from memory.stream_memory import StreamingMemory

from retrieval.static_retriever import StaticRetriever
from retrieval.enterprise_search import EnterpriseSearch
from retrieval.streaming_context import StreamingRetriever

from tools.retrieval_tools import build_tools

from agents.planner_agent import PlannerAgent
from agents.retrieval_agent import RetrievalAgent
from agents.synthesis_agent import SynthesisAgent

from graph.workflow import build_graph
from config import settings


def build_system():

    llm = get_llm()

    vector_memory = VectorMemory(settings.VECTOR_DB_PATH)
    stream_memory = StreamingMemory()

    static_r = StaticRetriever(vector_memory)
    enterprise_r = EnterpriseSearch()
    streaming_r = StreamingRetriever(stream_memory)

    tools = build_tools(static_r, enterprise_r, streaming_r)

    planner = PlannerAgent(llm)
    retriever = RetrievalAgent(tools)
    synthesizer = SynthesisAgent(llm)

    return build_graph(planner, retriever, synthesizer)


if __name__ == "__main__":

    graph = build_system()

    result = graph.invoke({
        "query": "What is the latest hydrogen safety rule?"
    })

    print(result["answer"])