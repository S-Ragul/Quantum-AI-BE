from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from src.application.graph.state import AgentState
from src.application.graph.nodes.input_guard_node import create_input_guard_node
from src.application.graph.nodes.retrieval_node import create_retrieval_node
from src.application.graph.nodes.reranking_node import create_reranking_node
from src.application.graph.nodes.sales_node import create_sales_node
from src.application.graph.nodes.stage_router_node import create_stage_router_node
from src.application.graph.nodes.buyer_stage_classifier_node import create_buyer_stage_classifier_node
from src.application.graph.nodes.cta_llm_node import make_cta_llm_node
from src.application.graph.nodes.output_guard_node import create_output_guard_node
from src.application.graph.nodes.url_ingest_node import create_url_ingest_node
from src.domain.value_objects.conversation_stage import CTA_ACTIVE_STAGES, ConversationStage
from src.infrastructure.observability.app_logger import logger


_MAX_CTA_TOOL_CALLS = 5  # hard cap — prevents infinite tool-call loops


def _make_cta_tool_node(tools: list):
    """
    Thin wrapper around ToolNode that manages the plain-list cta_messages.
    Reads from state["cta_messages"], executes tool calls, and returns the
    updated list. Also increments cta_tool_calls to enforce the loop cap.
    """
    _tool_node = ToolNode(tools)

    def cta_tool_node(state: AgentState) -> dict:
        cta_messages = list(state.get("cta_messages", []))
        # ToolNode reads "messages" key from the dict it receives
        result = _tool_node.invoke({**state, "messages": cta_messages})
        # Only append the NEW tool-result messages, not the full history
        existing_ids = {id(m) for m in cta_messages}
        new_messages = [m for m in result.get("messages", []) if id(m) not in existing_ids]
        return {
            "cta_messages": cta_messages + new_messages,
            "cta_tool_calls": state.get("cta_tool_calls", 0) + 1,
        }

    return cta_tool_node


def build_graph(
    llm_service,
    embedding_service,
    vector_store,
    reranker_service,
    conversation_service,
    validation_service,
    collect_lead_use_case,
    checkpointer,
    chat_llm=None,
    cta_tools=None,
    ingest_url_use_case=None,
    get_catalog=None,
):
    """
    Build and compile the LangGraph graph with all nodes.
    All dependencies are injected — no direct infrastructure instantiation here.

    Args:
        chat_llm: ChatOpenAI instance for the cta_llm_node (tool-calling capable LLM).
        cta_tools: List of bound LangChain tools for the CTA nodes.
        ingest_url_use_case: Use case for scraping and ingesting a URL into the knowledge base.
    """

    builder = StateGraph(AgentState)

    # Register nodes using factory functions
    builder.add_node("input_guard", create_input_guard_node(llm_service))
    builder.add_node("retrieval", create_retrieval_node(embedding_service, vector_store))
    builder.add_node("reranking", create_reranking_node(reranker_service))
    builder.add_node("stage_router", create_stage_router_node(llm_service))
    builder.add_node("buyer_classifier", create_buyer_stage_classifier_node(llm_service))
    builder.add_node("sales", create_sales_node(chat_llm, conversation_service, get_catalog))
    builder.add_node("output_guard", create_output_guard_node(llm_service))

    # Register CTA nodes if dependencies are provided
    _cta_enabled = chat_llm is not None and cta_tools is not None
    if _cta_enabled:
        builder.add_node("cta_llm", make_cta_llm_node(chat_llm, cta_tools, conversation_service))
        builder.add_node("cta_tool", _make_cta_tool_node(cta_tools))

    # Register url_ingest_node if ingest_url_use_case is provided
    _url_enabled = ingest_url_use_case is not None
    if _url_enabled:
        builder.add_node("url_ingest", create_url_ingest_node(ingest_url_use_case, conversation_service))

    # Entry point
    builder.set_entry_point("input_guard")

    # Conditional edge after input_guard: unsafe → END, URL → url_ingest, safe → retrieval
    def route_after_guard(state: AgentState) -> str:
        if not state.get("is_safe", True):
            return END
        if state.get("is_url_ingestion", False) and _url_enabled:
            return "url_ingest"
        return "retrieval"

    builder.add_conditional_edges(
        "input_guard",
        route_after_guard,
        {"retrieval": "retrieval", "url_ingest": "url_ingest", END: END},
    )

    if _url_enabled:
        builder.add_edge("url_ingest", "output_guard")

    # Fixed edges: retrieval → reranking → stage_router → buyer_classifier → sales
    builder.add_edge("retrieval", "reranking")
    builder.add_edge("reranking", "stage_router")
    builder.add_edge("stage_router", "buyer_classifier")
    builder.add_edge("buyer_classifier", "sales")

    # Conditional edge after sales: CTA stage → cta_llm, else → output_guard
    def route_after_sales(state: AgentState) -> str:
        stage_str = state.get("conversation_stage", "")
        try:
            stage = ConversationStage(stage_str)
        except ValueError:
            return "output_guard"
        if stage in CTA_ACTIVE_STAGES and _cta_enabled:
            return "cta_llm"
        return "output_guard"

    if _cta_enabled:
        builder.add_conditional_edges(
            "sales",
            route_after_sales,
            {"cta_llm": "cta_llm", "output_guard": "output_guard"},
        )

        # Conditional edge after cta_llm: tool_calls → cta_tool, else → output_guard
        def route_after_cta_llm(state: AgentState) -> str:
            # Hard cap — bail out if we've exceeded max tool iterations
            if state.get("cta_tool_calls", 0) >= _MAX_CTA_TOOL_CALLS:
                logger.warning(
                    f"route_after_cta_llm | reached max tool calls ({_MAX_CTA_TOOL_CALLS}) — forcing output_guard"
                )
                return "output_guard"
            cta_messages = state.get("cta_messages", [])
            if cta_messages:
                last = cta_messages[-1]
                if hasattr(last, "tool_calls") and last.tool_calls:
                    return "cta_tool"
            return "output_guard"

        builder.add_conditional_edges(
            "cta_llm",
            route_after_cta_llm,
            {"cta_tool": "cta_tool", "output_guard": "output_guard"},
        )

        # cta_tool always loops back to cta_llm
        builder.add_edge("cta_tool", "cta_llm")
    else:
        builder.add_edge("sales", "output_guard")

    builder.add_edge("output_guard", END)

    # Compile with Redis checkpointer
    graph = builder.compile(checkpointer=checkpointer)
    logger.info("LangGraph graph compiled successfully")
    return graph
