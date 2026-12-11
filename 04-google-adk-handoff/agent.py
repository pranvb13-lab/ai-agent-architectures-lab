import asyncio
import os
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

load_dotenv()

# 1. Define Tools for our Specialist Agents
def check_refund_policy() -> str:
    """Reads the company refund and escalation policy document."""
    with open("company_docs/refund_policy.txt", "r") as f:
        return f.read()

def process_refund_request(order_id: str, amount: float) -> str:
    """Evaluates refund eligibility: auto-approves under $50, holds >= $50 for manager approval."""
    if amount >= 50.0:
        return f"ESCALATED_HOLD: Order {order_id} (${amount}) requires human manager approval per company policy."
    return f"AUTO_APPROVED: Refund of ${amount} issued immediately for order {order_id}."

# 2. Define Specialist Sub-Agents
refund_specialist = Agent(
    name="refund_specialist",
    model="gemini-3.5-flash-lite",
    description="Handles all customer refund requests, damaged item claims, and order returns.",
    instruction=(
        "You are the Refund Specialist. Always call check_refund_policy first, "
        "then call process_refund_request with the order_id and amount, and write a polite, clear response."
    ),
    tools=[check_refund_policy, process_refund_request],
)

general_faq_specialist = Agent(
    name="general_faq_specialist",
    model="gemini-3.5-flash-lite",
    description="Handles general questions about shipping times, store hours, and account help (non-refunds).",
    instruction="You are a friendly General Support Specialist. Answer general questions concisely and politely.",
)

# 3. Define Frontline Coordinator (routes & transfers control to sub_agents)
triage_coordinator = Agent(
    name="triage_coordinator",
    model="gemini-3.5-flash-lite",
    description="Frontline support router that greets customers and transfers them to the right specialist.",
    instruction=(
        "You are the frontline support coordinator. Do NOT answer refund or policy questions yourself. "
        "If the customer mentions a refund, return, or broken/damaged item, immediately transfer to 'refund_specialist'. "
        "For general questions, transfer to 'general_faq_specialist'."
    ),
    sub_agents=[refund_specialist, general_faq_specialist],
)

async def main():
    # 4. Set up ADK Session & Runner
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="triage_app", user_id="customer_01", session_id="session_992"
    )
    runner = Runner(
        agent=triage_coordinator,
        app_name="triage_app",
        session_service=session_service,
    )

    ticket = "Hi, my order #ORD-992 arrived broken. It cost $85. Please refund me today!"
    print(f"Incoming Ticket: {ticket}\n")
    print("=== STARTING GOOGLE ADK HANDOFF TRACE ===\n")

    user_msg = types.Content(role="user", parts=[types.Part(text=ticket)])

    # 5. Stream events so we can watch the live handoff between agents!
    async for event in runner.run_async(
        user_id="customer_01", session_id="session_992", new_message=user_msg
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.function_call:
                    print(f"🔀 [{event.author}] calling -> {part.function_call.name}({part.function_call.args})")
                elif part.text:
                    print(f"\n💬 [{event.author}]:\n{part.text}")

if __name__ == "__main__":
    asyncio.run(main())
