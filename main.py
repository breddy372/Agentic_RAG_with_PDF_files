import uvicorn
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import HumanMessage

from src.utils.log_config import setup_logger
from src.utils.schema import RequestQuery
from src.core.agents.graph_builder import build_workflow_graph

logger = setup_logger(__name__)

app_graph = build_workflow_graph()

app = FastAPI(title="Workflow Agent", description="Workflow Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/query")
async def query(request: RequestQuery):
    """Query the workflow agent."""
    try:
        if not request.thread_id:
            raise HTTPException(status_code=400, detail="Thread ID is required")

        if not request.query:
            raise HTTPException(status_code=400, detail="Query is required")

        config = {"configurable": {"thread_id": request.thread_id}}

        previous_state = app_graph.get_state(config=config)

        if previous_state.values.get("abort"):
            raise HTTPException(status_code=400, detail="Workflow has been aborted")

        previous_messages = previous_state.values.get("messages", [])
        messages = previous_messages + [HumanMessage(content=request.query)]

        input_data = {"messages": messages}
        result_state = app_graph.invoke(input_data, config=config)

        # result_state is a dict from invoke()
        response = result_state.get("response")
        if response:
            return response
        return {"status_code": 200, "content": {"data": result_state["messages"][-1].content}}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    logger.info("Starting Workflow Agent...")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
