import os
from src.utils.log_config import setup_logger

from src.utils.schema import ConversationState

from langchain_core.messages import AIMessage, HumanMessage

from src.utils.const import (

    DEFAULT_ERROR_MESSSAGE
)

logger = setup_logger(__name__)


class WorkFlowNodes:
    def __init__(self, llm_client, embedding_service):

        self.llm_client = llm_client
        self.embedding_service = embedding_service


    def validate_input_node(self, state: ConversationState, config) -> ConversationState:

        human_messages = [msg for msg in state["messages"] if isinstance(msg, HumanMessage)]
        ai_messages = [msg for msg in state["messages"] if isinstance(msg, AIMessage)]

        if not human_messages:
            logger.info("no messages found")
            state["abort"] = True
            state["response"] = {"status_code": 400, "content": {"query_class": "error", "data": "no human message found"}}
            return state

        state["last_human_message"] = human_messages[-1].content
        state["last_ai_message"] = ai_messages[-1].content if ai_messages else None

        return state


    def retrieve_node(self, state: ConversationState, config) -> ConversationState:
        """
        Retrieves relevant context from the FAISS vector store based on the user's query.
        Stores the retrieved document contents and metadata in state["context"].
        """
        query = state.get("last_human_message", "")

        if not query:
            logger.warning("No query found for retrieval. Skipping.")
            state["context"] = []
            return state

        try:
            results = self.embedding_service.search(query, k=5)

            context_entries = []
            for doc in results:
                meta = doc.metadata
                entry = (
                    f"[Source: {meta.get('document_name', 'unknown')} | "
                    f"Page: {meta.get('page_number', '?')} | "
                    f"Type: {meta.get('content_type', 'text')}]\n"
                    f"{doc.page_content}"
                )
                context_entries.append(entry)

            state["context"] = context_entries
            logger.info(f"Retrieved {len(context_entries)} context chunks for query: '{query[:80]}'")

        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            state["context"] = []

        return state


    def bot_response_node(self, state: ConversationState, config) -> ConversationState:
        """
        Generates a response using the LLM, grounded in the retrieved context.
        Appends the AI response to state["messages"] and sets state["response"].
        """
        query = state.get("last_human_message", "")
        context = state.get("context", [])
        all_messages = state.get("messages", [])

        if not query:
            logger.warning("No query found for response generation.")
            state["response"] = {"status_code": 400, "content": {"query_class": "error", "data": "no query found"}}
            return state

        # Format context
        if context:
            context_block = "\n\n---\n\n".join(context)
        else:
            context_block = "No additional context found."

        # Prepare formatting for HuggingFace (list of dicts)
        hf_messages = []
        for i, msg in enumerate(all_messages):
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            content = msg.content
            
            # Inject context ONLY into the very last user message
            if i == len(all_messages) - 1:
                content = (
                    f"You are a helpful assistant. Use the following context to answer the user's question, "
                    f"and remember previous conversation turns. "
                    f"If the context does not contain enough information, say so honestly.\n\n"
                    f"### Context:\n{context_block}\n\n"
                    f"### Question:\n{content}"
                )
                
            hf_messages.append({"role": role, "content": content})

        try:
            response_text = self.llm_client.generate_response(hf_messages)

            state["messages"] = [AIMessage(content=response_text)]
            state["response"] = {"status_code": 200, "content": {"query_class": "success", "data": response_text}}
            logger.info("Bot response generated successfully.")

        except Exception as e:
            logger.error(f"LLM response generation failed: {e}")
            state["messages"] = [AIMessage(content=DEFAULT_ERROR_MESSSAGE)]
            state["response"] = {"status_code": 500, "content": {"query_class": "error", "data": DEFAULT_ERROR_MESSSAGE}}

        return state
