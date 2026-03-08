from pydantic import BaseModel, Field
from typing import List, Annotated, TypedDict, Optional, Dict, Any
import operator
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage


class ConversationState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], operator.add]
    context: List[str]
    last_human_message: Optional[BaseMessage]
    last_ai_message: Optional[BaseMessage]
    response: Dict[str, Any]
    abort: bool
    config: Dict[str, Any]


class RequestQuery(BaseModel):
    query: str
    thread_id: Optional[str] = None


