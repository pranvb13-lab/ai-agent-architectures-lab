import asyncio
import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)

class TriageState(TypedDict):
    ticket: str
    order_id: str
    amount: float
    policy_text: str
    status: str
    final_reply: str

async def main():
    docs_dir = os.path.abspath("company_docs")
    mcp_client = MultiServerMCPClient({
        "company_filesystem": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem", docs_dir],
            "transport": "stdio",
        }
    })

    mcp_tools = await mcp_client.get_tools()
    read_file_tool = next(t for t in mcp_tools if t.name == "read_file")

    async def check_policy_node(state: TriageState):
        print("-> [Node 1: Analyze] Calling MCP Filesystem Server to read policy...")
        policy_path = os.path.join(docs_dir, "refund_policy.txt")
        policy = await read_file_tool.ainvoke({"path": policy_path})
        return {"policy_text": policy}

    def human_approval_node(state: TriageState):
        print(f"-> [Node 2a: Guardrail] Amount ${state['amount']} >= $50. Pausing for manager...")
        decision = interrupt({
            "question": f"Approve refund of ${state['amount']} for order {state['order_id']}?",
            "policy_applied": state["policy_text"]
        })
        status = "APPROVED_BY_MANAGER" if decision == "approve" else "REJECTED_BY_MANAGER"
        return {"status": status}

    def auto_approve_node(state: TriageState):
        print(f"-> [Node 2b: Auto-Approve] Amount ${state['amount']} < $50. Approved automatically.")
        return {"status": "AUTO_APPROVED"}

    def draft_reply_node(state: TriageState):
        print(f"-> [Node 3: Draft Reply] Writing final customer email (Status: {state['status']})...")
        prompt = (
            f"Customer Ticket: {state['ticket']}\n"
            f"Final Decision Status: {state['status']}\n\n"
            "Instructions:\n"
            "- The approval review is ALREADY COMPLETE.\n"
            "- If status is APPROVED_BY_MANAGER or AUTO_APPROVED, inform the customer their refund has been approved and processed.\n"
            "- If status is REJECTED_BY_MANAGER, politely explain the refund could not be approved and offer alternative support.\n"
            "- Write a clean, empathetic customer email."
        )
        response = llm.invoke(prompt)
        return {"final_reply": response.text}

    def route_by_amount(state: TriageState):
        return "human_approval" if state["amount"] >= 50.0 else "auto_approve"

    builder = StateGraph(TriageState)
    builder.add_node("check_policy", check_policy_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("auto_approve", auto_approve_node)
    builder.add_node("draft_reply", draft_reply_node)

    builder.add_edge(START, "check_policy")
    builder.add_conditional_edges("check_policy", route_by_amount)
    builder.add_edge("human_approval", "draft_reply")
    builder.add_edge("auto_approve", "draft_reply")
    builder.add_edge("draft_reply", END)

    graph = builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "ticket-ORD-992"}}
    initial_input = {
        "ticket": "Hi, my order #ORD-992 arrived broken. It cost $85. Please refund me today!",
        "order_id": "ORD-992",
        "amount": 85.0,
    }

    print("=== STARTING LANGGRAPH + MCP TRIAGE AGENT ===\n")
    result = await graph.ainvoke(initial_input, config=config)

    print("\n⏸️  WORKFLOW PAUSED FOR HUMAN APPROVAL:")
    print(result["__interrupt__"][0].value["question"])

    manager_choice = input("\nManager Decision — type 'approve' or 'reject' and press Enter: ").strip().lower()

    print("\n▶️  RESUMING WORKFLOW...")
    final_state = await graph.ainvoke(Command(resume=manager_choice), config=config)

    print("\n=== FINAL CUSTOMER EMAIL ===\n")
    print(final_state["final_reply"])

if __name__ == "__main__":
    asyncio.run(main())
