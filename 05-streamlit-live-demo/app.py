import os
import re
from typing import TypedDict
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

st.set_page_config(page_title="AI Ticket Triage & HITL Agent", layout="centered")
st.title("AI Support Triage & Human-in-the-Loop Agent")
st.caption("Powered by LangGraph + Gemini 3.5 Flash-Lite | Built by Pranavi Bhoopalraogari")

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        pass
if not api_key:
    st.error("Missing GOOGLE_API_KEY. Add it to .env locally or Streamlit Secrets in the cloud.")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=api_key, temperature=0.2)

POLICY_TEXT = """COMPANY REFUND & ESCALATION POLICY:
1. Orders under $50 can be refunded automatically if requested within 30 days.
2. Any refund request of $50 or more MUST be paused and approved by a human manager.
3. Angry or legal escalation emails must be flagged as HIGH PRIORITY."""

with st.expander("View Active Company Refund Policy"):
    st.code(POLICY_TEXT)

class TriageState(TypedDict):
    ticket: str
    order_id: str
    amount: float
    status: str
    final_reply: str

def human_approval_node(state: TriageState):
    decision = interrupt({
        "question": f"Refund of ${state['amount']:.2f} for {state['order_id']} exceeds the $50 auto-approval limit."
    })
    return {"status": "APPROVED_BY_MANAGER" if decision == "approve" else "REJECTED_BY_MANAGER"}

def auto_approve_node(state: TriageState):
    return {"status": "AUTO_APPROVED"}

def draft_reply_node(state: TriageState):
    prompt = (
        f"Customer Ticket: {state['ticket']}\n"
        f"Final Decision Status: {state['status']}\n\n"
        "Instructions:\n"
        "- The approval review is ALREADY COMPLETE.\n"
        "- If status is APPROVED_BY_MANAGER or AUTO_APPROVED, confirm their refund is approved and processed.\n"
        "- If status is REJECTED_BY_MANAGER, politely decline the refund and offer alternative support.\n"
        "- Write a concise, empathetic customer email."
    )
    res = llm.invoke(prompt)
    return {"final_reply": res.text}

def route_by_amount(state: TriageState):
    return "human_approval" if state["amount"] >= 50.0 else "auto_approve"

if "checkpointer" not in st.session_state:
    st.session_state.checkpointer = MemorySaver()

builder = StateGraph(TriageState)
builder.add_node("human_approval", human_approval_node)
builder.add_node("auto_approve", auto_approve_node)
builder.add_node("draft_reply", draft_reply_node)
builder.add_conditional_edges(START, route_by_amount)
builder.add_edge("human_approval", "draft_reply")
builder.add_edge("auto_approve", "draft_reply")
builder.add_edge("draft_reply", END)

graph = builder.compile(checkpointer=st.session_state.checkpointer)

preset = st.selectbox("Select a test customer ticket:", [
    "Order #ORD-104 ($25) - Shirt arrived in the wrong color, please refund.",
    "Order #ORD-992 ($85) - Headphones arrived broken, I need a refund today!",
    "Order #ORD-550 ($120) - Defective laptop stand, contacting my lawyer if not refunded!"
])

ticket_input = st.text_area("Customer Email:", value=preset, height=80)

if st.button("Run Triage Agent", type="primary"):
    amount_match = re.search(r"\$(\d+(?:\.\d+)?)", ticket_input)
    order_match = re.search(r"#(ORD-\d+)", ticket_input)
    amount = float(amount_match.group(1)) if amount_match else 0.0
    order_id = order_match.group(1) if order_match else "ORD-UNKNOWN"

    thread_id = f"thread-{order_id}-{hash(ticket_input)}"
    st.session_state.thread_id = thread_id
    config = {"configurable": {"thread_id": thread_id}}

    with st.spinner("Agent analyzing policy & routing..."):
        result = graph.invoke(
            {"ticket": ticket_input, "order_id": order_id, "amount": amount},
            config=config
        )
    st.session_state.last_result = result

result = st.session_state.get("last_result")
if result:
    if "__interrupt__" in result:
        st.warning(f"HUMAN APPROVAL REQUIRED: {result['__interrupt__'][0].value['question']}")
        col1, col2 = st.columns(2)
        config = {"configurable": {"thread_id": st.session_state.thread_id}}

        if col1.button("Approve Refund", use_container_width=True):
            with st.spinner("Resuming LangGraph workflow..."):
                st.session_state.last_result = graph.invoke(Command(resume="approve"), config=config)
            st.rerun()

        if col2.button("Reject Refund", use_container_width=True):
            with st.spinner("Resuming LangGraph workflow..."):
                st.session_state.last_result = graph.invoke(Command(resume="reject"), config=config)
            st.rerun()
    else:
        status = result.get("status", "")
        if "APPROVED" in status:
            st.success(f"Status: {status}")
        else:
            st.error(f"Status: {status}")
        st.subheader("Final Customer Email")
        st.write(result["final_reply"])
