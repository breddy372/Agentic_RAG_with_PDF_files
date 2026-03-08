import os
from dotenv import load_dotenv
from src.utils.log_config import setup_logger

load_dotenv()

from src.core.agents.langraph_nodes import WorkFlowNodes
from src.utils.schema import ConversationState

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, RemoveMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.services.llm_client import LLMClient
from src.services.embedding_service_faiss import EmbeddingServiceFaiss

logger = setup_logger(__name__)


def build_workflow_graph() -> StateGraph:

    llm_client = LLMClient()
    embedding_service = EmbeddingServiceFaiss()
    embedding_service.load_index()

    workflownodes = WorkFlowNodes(llm_client, embedding_service)

    workflow = StateGraph(ConversationState)

    # Add nodes
    workflow.add_node("validate_input", workflownodes.validate_input_node)
    workflow.add_node("retrieve", workflownodes.retrieve_node)
    workflow.add_node("bot_response", workflownodes.bot_response_node)

    # Set entry point
    workflow.set_entry_point("validate_input")

    # Define edges: validate -> retrieve -> bot_response -> END
    workflow.add_conditional_edges(
        "validate_input",
        lambda state: "end" if state.get("abort") else "continue",
        {"end": END, "continue": "retrieve"},
    )
    workflow.add_edge("retrieve", "bot_response")
    workflow.add_edge("bot_response", END)

    # Compile with memory checkpointer
    memory = MemorySaver()
    compiled = workflow.compile(checkpointer=memory)

    return compiled