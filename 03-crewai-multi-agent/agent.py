import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM

load_dotenv()

# 1. Configure Gemini using CrewAI's native LLM wrapper
gemini_llm = LLM(
    model="gemini/gemini-3.5-flash-lite",
    api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.2,
)

# Load our shared benchmark policy
with open("company_docs/refund_policy.txt", "r") as f:
    policy_text = f.read()

incoming_ticket = "Hi, my order #ORD-992 arrived broken. It cost $85. Please refund me today!"

# 2. Define 3 Specialized Agents (Role + Goal + Backstory)
policy_analyst = Agent(
    role="Refund Policy Compliance Analyst",
    goal="Evaluate incoming support tickets strictly against company refund rules and flag escalations.",
    backstory="You are a meticulous compliance analyst who verifies dollar thresholds and priority flags before any promise is made to a customer.",
    llm=gemini_llm,
    verbose=True,
)

support_writer = Agent(
    role="Senior Customer Support Specialist",
    goal="Draft clear, empathetic, and accurate email replies based on the compliance analyst's ruling.",
    backstory="You are an experienced customer experience lead skilled at writing warm, transparent updates when orders require manager review.",
    llm=gemini_llm,
    verbose=True,
)

qa_reviewer = Agent(
    role="Support Quality Assurance Manager",
    goal="Audit the drafted customer email to ensure it never promises an unauthorized instant refund over $50.",
    backstory="You are the final gatekeeper before emails go out, ensuring 100% policy adherence and a polite tone.",
    llm=gemini_llm,
    verbose=True,
)

# 3. Define Sequential Tasks (Output of Task 1 feeds automatically into Task 2, then Task 3)
analysis_task = Task(
    description=(
        f"Analyze this customer ticket:\n'{incoming_ticket}'\n\n"
        f"Using ONLY this company policy:\n{policy_text}\n\n"
        "Identify the order ID, dollar amount, priority level, and whether human manager approval is required."
    ),
    expected_output="A structured compliance ruling stating the order ID, amount, escalation flag, and exact policy rule triggered.",
    agent=policy_analyst,
)

drafting_task = Task(
    description=(
        "Using the Compliance Analyst's ruling, draft a polite customer email explaining the status of their refund request. "
        "Make sure to clearly state if it has been placed on hold for human manager approval."
    ),
    expected_output="A complete, empathetic customer support email draft.",
    agent=support_writer,
)

qa_task = Task(
    description=(
        "Review the drafted email against the company policy:\n"
        f"{policy_text}\n\n"
        "Verify that it does NOT promise an immediate refund for $85 and maintains a helpful tone. Output only the final approved email."
    ),
    expected_output="The final, QA-approved customer email ready to send.",
    agent=qa_reviewer,
)

# 4. Assemble and Run the Crew sequentially
triage_crew = Crew(
    agents=[policy_analyst, support_writer, qa_reviewer],
    tasks=[analysis_task, drafting_task, qa_task],
    process=Process.sequential,
    verbose=True,
)

print("=== STARTING CREWAI MULTI-AGENT PIPELINE ===\n")
final_result = triage_crew.kickoff()

print("\n=== FINAL QA-APPROVED EMAIL ===\n")
print(final_result)
