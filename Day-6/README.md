# Day 6 · Workflows, Planning and LangGraph

**AI Agents Workshop · Level 3 Multi-Agent · Day 6 (Session 1 of 3)**  
**Duration:** 2 hours · 1 session · **Format:** Trainer 50% / Students 50% · **Environment:** Google Colab · **Case Study:** Sweet Crumbs Home Bakery

Level 3 begins. Before several agents can work as a team, we need a way to **draw and control the path** a message takes: which step runs first, who decides what happens next, and where it ends. Today you learn how agents plan, build a router in plain Python, and then rebuild it as a **LangGraph** workflow you can see as a picture.

---

## Today at a Glance

- **01 · Workflows vs Agents:** Fixed path or free choice (10 min)
- **02 · Planning Techniques:** Chain-of-Thought, ReAct, Plan-and-Execute (15 min)
- **03 · A Router in Plain Python:** Classify, then `if/else` (10 min)
- **04 · LangGraph State:** The file that travels (10 min)
- **05 · Nodes and Edges:** Steps and arrows (15 min)
- **06 · Conditional Edges:** Decisions in the graph (15 min)
- **07 · Seeing the Graph Run:** Draw it, stream it (10 min)
- **08 · Agents Inside a Workflow:** The Sweet Crumbs router (15 min)

---

## 1. Workflows vs Agents

**In a workflow, you decide the steps in advance. In an agent, the model decides the steps as it goes. Real systems mix both.**

| | *Workflow* | *Agent* |
| :--- | :--- | :--- |
| **Who decides the path?** | You, in code | The model, at run time |
| **Predictable?** | Yes: same input, same steps | Less: it may take different steps |
| **Good for** | Known processes: order → check → save → confirm | Open questions: *"help me plan a party order"* |
| **Sweet Crumbs** | Every message is first sorted: order, question or other | Inside each path, the agent picks its tools |

- The usual pattern is a *workflow on the outside, agents on the inside*: fix the big steps (sort, handle, approve, save) and let agents handle the parts that need judgement.

---

## 2. Planning Techniques: How an Agent Thinks Through a Task

**Three common ways to make a model plan: think step by step, think-and-act in a loop, or write the whole plan first and then carry it out.**

| *Technique* | *How It Works* | *Good For* |
| :--- | :--- | :--- |
| *Chain-of-Thought (CoT)* | Ask the model to reason step by step before answering | Maths and logic in one reply, no tools |
| *ReAct* (Day 3) | Think → act with a tool → observe → repeat | Questions where each step depends on the last result |
| *Plan-and-Execute* | First write a numbered plan, then do each step, then check | Bigger tasks with several parts, like a party order |

---

## 3. A Router in Plain Python First

**Before LangGraph, write the workflow with what you already know: one LLM call to sort the message, then `if/else` to send it down the right path.**

```python
from typing import Literal
from pydantic import BaseModel, Field

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description="order = wants to buy or book; faq = asks about prices, timings or policies; other = anything else"
    )

classifier = llm.with_structured_output(Intent)  # Day 4: structured output

def handle(message: str) -> str:
    intent = classifier.invoke(message).intent  # 1. sort
    if intent == "order":  # 2. route
        return take_order(message)
    elif intent == "faq":
        return answer_faq(message)
    else:
        return "I can help with cakes, orders and our policies. What would you like?"
```

- Using `Literal["order", "faq", "other"]` constrains the classification to the exact branch labels your routing logic expects.
- As workflows add visual inspection, shared state across steps, human approval pauses, and multi-agent loops, LangGraph keeps the graph organized.

---

## 4. LangGraph State: The File That Travels

**In LangGraph, every step reads from and writes to one shared dictionary called the state.**

```python
from typing_extensions import TypedDict

class BakeryState(TypedDict):
    message: str  # what the customer wrote
    intent: str   # filled in by the classify step
    reply: str    # filled in by whichever path handles it
```

- Each node receives the current state and returns *only the keys it changes*, which LangGraph merges into the shared state.

---

## 5. Nodes and Edges: The Steps and the Arrows

**A node is a step (a Python function). An edge is an arrow saying which step comes next. `START` and `END` mark where the graph begins and stops.**

```python
from langgraph.graph import StateGraph, START, END

def classify(state: BakeryState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}

def answer_faq(state: BakeryState) -> dict:
    return {"reply": "...answer from search_faq..."}

builder = StateGraph(BakeryState)        # 1. a new graph that uses our state
builder.add_node("classify", classify)   # 2. add the steps
builder.add_node("faq", answer_faq)
builder.add_edge(START, "classify")      # 3. connect them
builder.add_edge("classify", "faq")
builder.add_edge("faq", END)
graph = builder.compile()                # 4. compile before running

result = graph.invoke({"message": "Do you deliver?"})
print(result["reply"])
```

- Every active branch needs an entry path from `START` and a path to `END`.

---

## 6. Conditional Edges: Decisions Inside the Graph

**A conditional edge runs a small function to choose the next node. That's how the graph sends an order one way and a question another way.**

```python
def route(state: BakeryState) -> str:
    return state["intent"]  # "order", "faq" or "other"

builder.add_conditional_edges(
    "classify",  # after this node...
    route,       # ...call this function...
    {"order": "order", "faq": "faq", "other": "other"},  # ...and go to the matching node
)
```

- Keep `Literal` intent options and conditional edge target mappings in sync so every possible label maps to a valid node.

---

## 7. Seeing the Graph Run: Draw It, Stream It

**Two habits make graphs easy to trust: draw the graph as a picture, and stream each step as it runs.**

```python
from IPython.display import Image, display

display(Image(graph.get_graph().draw_mermaid_png()))  # the picture, inside Colab

for step in graph.stream({"message": "Do you deliver?"}, stream_mode="updates"):
    print(step)  # {'classify': {'intent': 'faq'}} then {'faq': {'reply': '...'}}
```

- `graph.invoke(...)` returns the final state, whereas `graph.stream(..., stream_mode="updates")` shows each node's output in sequence for easier debugging.

---

## 8. Agents Inside a Workflow: The Sweet Crumbs Router

**Put a small agent inside each path. The workflow decides which agent handles the message; the agent decides how.**

```python
faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT,
)  # answers questions only

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT,
)  # takes orders only

def answer_faq(state: BakeryState) -> dict:
    result = faq_agent.invoke({"messages": [{"role": "user", "content": state["message"]}]})
    return {"reply": result["messages"][-1].content}
```

- Scoping tools per specialist agent reduces tool-selection mistakes and lets you test each branch independently.

---

## Today's Build: The Sweet Crumbs Router in LangGraph

Start from your Day 5 notebook (`setup`, `llm`, tools, and the FAQ collection), then add these cells in order.

### Cell 1 · State and Classifier

```python
!pip install -q langgraph

from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

class BakeryState(TypedDict):
    message: str
    intent: str
    reply: str

class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = wants to buy or book cakes; faq = asks about prices, timings or "
            "policies; other = greetings or anything unrelated to the bakery"
        )
    )

classifier = llm.with_structured_output(Intent)
```

### Cell 2 · Two Focused Agents

```python
FAQ_PROMPT = """You answer questions for Sweet Crumbs Home Bakery.
Use get_price for prices, is_open for timings and search_faq for policies. Never guess.
If the answer isn't found, say "I'll check with the owner." Under 50 words."""

ORDER_PROMPT = """You take cake orders for Sweet Crumbs Home Bakery.
Use get_price for totals. Before log_order, make sure you have name, item, quantity and
pickup date; ask for anything missing. After saving, read the order back. Under 60 words."""

faq_agent = create_agent(model=llm, tools=[search_faq, get_price, is_open], system_prompt=FAQ_PROMPT)
order_agent = create_agent(model=llm, tools=[get_price, log_order], system_prompt=ORDER_PROMPT)
```

### Cell 3 · Nodes, Edges, Compile

```python
def classify(state: BakeryState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}

def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content

def answer_faq(state: BakeryState) -> dict:
    return {"reply": ask_agent(faq_agent, state["message"])}

def take_order(state: BakeryState) -> dict:
    return {"reply": ask_agent(order_agent, state["message"])}

def other(state: BakeryState) -> dict:
    return {"reply": "Hello from Sweet Crumbs! I can help with cakes, prices, orders and our policies."}

def route(state: BakeryState) -> str:
    return state["intent"]

builder = StateGraph(BakeryState)
builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", other)

builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, {"order": "order", "faq": "faq", "other": "other"})
builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()

from IPython.display import Image, display
display(Image(graph.get_graph().draw_mermaid_png()))
```

### Cell 4 · Run and Watch

```python
tests = [
    "Do you deliver to my area?",
    "I'm Ravi, book 2 eggless plum cakes for 24 Dec",
    "Good morning!",
    "Is the plum cake nut-free?",
]

for msg in tests:
    print("\nCustomer:", msg)
    for step in graph.stream({"message": msg}, stream_mode="updates"):
        print("  ", step)
```

### Test It Like a Customer

- Try ambiguous or mixed messages such as `"I want to know if you can make 2 cakes by tomorrow"`, `"hi"`, or Telugu-English phrasing, and inspect the streamed intent. If a message routes incorrectly, tighten `Field(description=...)` or add a few-shot example.

> **Note:** This graph does not yet include conversation memory across turns; checkpointers, human-in-the-loop approval, and multi-agent coordination follow in later sessions.

---

## Your 50%: Do It Yourself

1. **Draw first:** On paper, sketch your workflow first and mark every decision point as a diamond.
2. **Your state:** Define a `TypedDict` containing the keys your workflow needs.
3. **Your router:** Build a classifier with `Literal` intents for your domain and a LangGraph graph with at least 3 nodes and 1 conditional edge.
4. **See it:** Render the compiled graph in Colab and verify every node and edge against your sketch.
5. **Test every path:** Send at least one message down every branch and record the streamed step updates.

> **Before Day 7:** Set up Python, VS Code, and your GitHub repository locally for offline lab work, and list the steps in your business flow that require explicit owner approval.

---

## Summary: Day 6 in One Table

| *Idea* | *One Line* | *Analogy* |
| :--- | :--- | :--- |
| **Workflow vs agent** | You fix the path vs the model chooses it | Train vs auto-rickshaw |
| **Planning** | CoT, ReAct, Plan-and-Execute | Show working, taste as you cook, wedding checklist |
| **Plain router** | Classify once, then `if/else` | Hospital reception |
| **State** | One shared dict; nodes return only what they change | Job card at a service centre |
| **Nodes and edges** | Steps and arrows, `START` to `END`, then compile | Metro map |
| **Conditional edges** | A function picks the next node | Traffic police at a junction |
| **Draw and stream** | Picture of the graph; one update per step | Ball-by-ball replay |
| **Agents in a workflow** | Workflow routes, focused agents handle | College office departments |
