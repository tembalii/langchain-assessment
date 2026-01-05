from langchain_google_genai import ChatGoogleGenerativeAI



llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",   # ✅ guaranteed to work
    temperature=0,
    max_output_tokens=256
)

class AgentState(dict): pass

def answer_node(state):
    prompt = f"Answer the following question:\n{state['question']}"
    response = llm.invoke(prompt)
    state["draft_answer"] = response.content
    return state

def critique_node(state):
    prompt = f"Critique this answer:\n{state['draft_answer']}"
    critique = llm.invoke(prompt)
    state["critique"] = critique.content
    return state

def revise_node(state):
    prompt = (
        f"Revise this answer based on critique:\n"
        f"Critique: {state['critique']}\n"
        f"Answer: {state['draft_answer']}"
    )
    revised = llm.invoke(prompt)
    state["final_answer"] = revised.content
    return state

def needs_revision(state):
    critique = state.get("critique", "").lower()
    return any(w in critique for w in ["incorrect", "unclear", "incomplete"])

def run_agent(question):
    state = AgentState({"question": question})
    state = answer_node(state)
    state = critique_node(state)
    if needs_revision(state):
        state = revise_node(state)
    return state.get("final_answer") or state.get("draft_answer")

if __name__ == "__main__":
    print(run_agent("What is the capital of France?"))
