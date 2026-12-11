# 🤖 AI Agent Architectures Lab

**Live Interactive Demo:** [Try the LangGraph Human-in-the-Loop Triage Agent](https://refund-traige-agent.streamlit.app/)

A hands-on engineering benchmark comparing **5 distinct AI agent architectures** on a standardized **Customer Support Triage & Refund Guardrail** workflow (auto-approving refunds `< $50` and pausing for human manager approval on refunds `>= $50`).

---

## 🏗️ Architectures Compared

| # | Folder | Framework / Paradigm | Key Engineering Pattern | Best Used When... |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `01-raw-python-loop/` | **Google GenAI SDK** | Zero-framework automatic function calling | You need a lightweight, single-agent tool loop with minimal overhead. |
| **2** | `02-langgraph-mcp-hitl/` | **LangGraph + MCP** | `StateGraph`, `MemorySaver`, `interrupt()`, & MCP Filesystem Server | You need strict deterministic guardrails, durable state, and real human approvals. |
| **3** | `03-crewai-multi-agent/` | **CrewAI** | Sequential multi-agent team (`Analyst -> Writer -> QA`) | You want role-based specialists collaborating on research, drafting, and peer review. |
| **4** | `04-google-adk-handoff/` | **Google ADK** | Coordinator-to-specialist live agent handoffs (`sub_agents`) | You need a frontline router transferring conversations across specialized departments. |
| **5** | `05-streamlit-live-demo/` | **Streamlit + LangGraph** | Interactive web UI wrapping stateful `Command(resume=...)` | You need a user-facing manager dashboard or stakeholder demo. |

---

## 🚀 Run Locally

```bash
git clone https://github.com
cd ai-agent-architectures-lab
python3 -m venv .venv && source .venv/bin/activate
pip install google-genai python-dotenv langgraph langchain-google-genai langchain-mcp-adapters mcp crewai google-adk streamlit
echo "GOOGLE_API_KEY=your_key_here" > .env
streamlit run 05-streamlit-live-demo/app.py
```
