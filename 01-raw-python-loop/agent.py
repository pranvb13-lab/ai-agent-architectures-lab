import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# 1. Define Python functions (Tools) the LLM can call
def check_refund_policy() -> str:
    """Reads the company refund and escalation policy document."""
    with open("company_docs/refund_policy.txt", "r") as f:
        return f.read()

def process_refund(order_id: str, amount: float) -> str:
    """Issues an automatic refund if under $50, or flags for manager approval if $50 or more."""
    if amount >= 50.0:
        return f"HOLD: Order {order_id} (${amount}) requires human manager approval per policy."
    return f"APPROVED: Automatic refund of ${amount} issued for order {order_id}."

# 2. Configure Gemini with our tools
config = types.GenerateContentConfig(
    system_instruction=(
        "You are a customer support triage agent. Always check the refund policy first, "
        "call the refund tool if a refund is requested, and draft a polite response."
    ),
    tools=[check_refund_policy, process_refund],
    temperature=0.2,
)

# 3. Run the agent using Chat (recommended for automatic tool calling)
chat = client.chats.create(model="gemini-3.5-flash-lite", config=config)

ticket = "Hi, my order #ORD-992 arrived broken. It cost $85. Please refund me today!"
print(f"Incoming Ticket: {ticket}\n")

response = chat.send_message(ticket)
print("Agent Response:\n", response.text)
