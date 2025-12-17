"""
LangGraph Agent with LangSmith Evaluation

This implementation demonstrates:
1. A LangGraph-based agent using StateGraph with nodes and conditional edges
2. LangSmith evaluation using the SDK (programmatic)
3. Instructions for viewing results in the LangSmith UI

Requirements:
- pip install langgraph langchain-google-genai langsmith
- Set environment variables: GOOGLE_API_KEY, LANGSMITH_API_KEY
"""

from typing import TypedDict
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langsmith import Client, traceable
from langsmith.evaluation import evaluate


# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_output_tokens=256
)

# Define state schema using TypedDict for type safety
class AgentState(TypedDict):
    question: str
    draft_answer: str
    critique: str
    final_answer: str


# ============================================================================
# LANGGRAPH IMPLEMENTATION
# ============================================================================
#
# Design Decisions & Trade-offs:
#
# 1. **State Management**: Using TypedDict for AgentState provides type safety
#    and makes the state schema explicit. Alternative would be a Pydantic model,
#    but TypedDict is simpler and integrates well with LangGraph's state updates.
#
# 2. **Conditional Revision**: The should_revise() function uses keyword matching
#    on critique content. This is a simple heuristic but has limitations:
#    - Pros: Fast, deterministic, no additional LLM call
#    - Cons: May miss nuanced critiques, could trigger false positives/negatives
#    - Improvement: Could use an LLM-as-judge to evaluate if revision is needed,
#      or use a more sophisticated NLP approach
#
# 3. **Graph Structure**: Linear flow (answer → critique → [optional revise] → end)
#    is simple but effective. Could be extended with:
#    - Multiple revision cycles (loop back to critique after revision)
#    - Parallel critique from multiple perspectives
#    - Early exit if answer confidence is high
#
# 4. **Node Granularity**: Each node does one thing (answer, critique, revise).
#    This makes the graph easy to understand and debug, but could be optimized
#    by combining some operations if performance is critical.
#
# 5. **State Updates**: Each node returns a partial state update (dict with only
#    changed fields). LangGraph merges these automatically, which is clean but
#    means we need to be careful about field names matching the TypedDict.
#

def answer_node(state: AgentState) -> AgentState:
    """Generate an initial answer to the question."""
    prompt = f"Answer the following question:\n{state['question']}"
    response = llm.invoke(prompt)
    return {"draft_answer": response.content}


def critique_node(state: AgentState) -> AgentState:
    """Critique the draft answer for correctness and completeness."""
    prompt = f"Critique this answer. Be specific about any issues:\n{state['draft_answer']}"
    critique = llm.invoke(prompt)
    return {"critique": critique.content}


def revise_node(state: AgentState) -> AgentState:
    """Revise the answer based on the critique."""
    prompt = (
        f"Revise this answer based on the critique:\n"
        f"Original Answer: {state['draft_answer']}\n"
        f"Critique: {state['critique']}\n"
        f"Provide an improved answer:"
    )
    revised = llm.invoke(prompt)
    return {"final_answer": revised.content}


def should_revise(state: AgentState) -> str:
    """Conditional edge function: determines if revision is needed."""
    critique = state.get("critique", "").lower()
    needs_revision = any(w in critique for w in ["incorrect", "unclear", "incomplete", "wrong", "missing"])
    return "revise" if needs_revision else "end"


# Build the LangGraph workflow
def create_agent_graph():
    """Create and compile the LangGraph agent."""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("answer", answer_node)
    workflow.add_node("critique", critique_node)
    workflow.add_node("revise", revise_node)
    
    # Add edges
    workflow.add_edge(START, "answer")
    workflow.add_edge("answer", "critique")
    workflow.add_conditional_edges(
        "critique",
        should_revise,
        {
            "revise": "revise",
            "end": END
        }
    )
    workflow.add_edge("revise", END)
    
    return workflow.compile()


# ============================================================================
# LANGGRAPH AGENT RUNNER
# ============================================================================

@traceable(name="qa_agent")
def run_agent(question: str) -> dict:
    """
    Run the LangGraph agent on a question.
    This function is wrapped with @traceable for LangSmith tracking.
    """
    graph = create_agent_graph()
    
    # Initialize state
    initial_state: AgentState = {
        "question": question,
        "draft_answer": "",
        "critique": "",
        "final_answer": ""
    }
    
    # Run the graph
    final_state = graph.invoke(initial_state)
    
    # Return the final answer (or draft if no revision occurred)
    return {
        "answer": final_state.get("final_answer") or final_state.get("draft_answer", ""),
        "draft_answer": final_state.get("draft_answer", ""),
        "critique": final_state.get("critique", ""),
        "revised": bool(final_state.get("final_answer"))
    }


# ============================================================================
# LANGSMITH EVALUATION
# ============================================================================
#
# Evaluation Design Decisions:
#
# 1. **Custom Evaluator**: The correctness_evaluator uses simple string matching
#    (checking if expected answer is contained in predicted answer). This works
#    for factual questions but has limitations:
#    - Pros: Fast, deterministic, no cost
#    - Cons: May give false negatives for paraphrased correct answers
#    - Improvement: Could use LLM-as-a-judge for semantic similarity, or
#      combine multiple evaluators (correctness, completeness, helpfulness)
#
# 2. **Dataset Management**: The create_dataset function handles existing datasets
#    gracefully. In production, you might want to version datasets or use
#    dataset tags/splits for train/test/validation.
#
# 3. **Traceability**: The @traceable decorator on run_agent() ensures all runs
#    are logged to LangSmith. This enables:
#    - Debugging individual runs in the UI
#    - Understanding which questions trigger revisions
#    - Analyzing token usage and latency
#    - Comparing different agent versions
#
# 4. **Evaluation Scope**: Currently evaluates only correctness. Could extend to:
#    - Response time/latency
#    - Token usage efficiency
#    - Whether revision improved the answer
#    - User satisfaction (if you have feedback)
#

def create_dataset(client: Client, dataset_name: str = "qa_agent_evaluation") -> str:
    """Create a dataset in LangSmith for evaluation."""
    try:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Evaluation dataset for QA agent with critique and revision workflow"
        )
        print(f"✅ Created dataset: {dataset_name} (ID: {dataset.id})")
        return dataset.id
    except Exception as e:
        # Dataset might already exist, try to get it
        datasets = list(client.list_datasets(dataset_name=dataset_name))
        if datasets:
            dataset_id = datasets[0].id
            print(f"✅ Using existing dataset: {dataset_name} (ID: {dataset_id})")
            return dataset_id
        raise e


def add_examples_to_dataset(client: Client, dataset_id: str):
    """Add test examples to the dataset."""
    examples = [
        {
            "inputs": {"question": "What is the capital of France?"},
            "outputs": {"answer": "Paris"}
        },
        {
            "inputs": {"question": "Who wrote 1984?"},
            "outputs": {"answer": "George Orwell"}
        },
        {
            "inputs": {"question": "What is 2 + 2?"},
            "outputs": {"answer": "4"}
        },
        {
            "inputs": {"question": "What is the largest planet in our solar system?"},
            "outputs": {"answer": "Jupiter"}
        },
        {
            "inputs": {"question": "In what year did World War II end?"},
            "outputs": {"answer": "1945"}
        },
    ]
    
    client.create_examples(examples=examples, dataset_id=dataset_id)
    print(f"✅ Added {len(examples)} examples to dataset")


def correctness_evaluator(run, example) -> dict:
    """
    Custom evaluator that checks if the answer contains the expected answer.
    This is a simple string matching evaluator.
    
    Trade-off: Simple and fast, but may miss semantically correct answers
    that use different wording. For production, consider LLM-as-a-judge
    for more nuanced evaluation.
    """
    predicted = run.outputs.get("answer", "").lower()
    expected = example.outputs.get("answer", "").lower()
    
    # Check if expected answer is contained in predicted answer
    score = 1.0 if expected in predicted else 0.0
    
    return {
        "key": "correctness",
        "score": score,
        "comment": f"Expected: {expected}, Got: {predicted[:50]}..."
    }


def run_langsmith_evaluation(dataset_name: str = "qa_agent_evaluation"):
    """
    Run LangSmith evaluation experiment using the SDK.
    
    This function:
    1. Creates/retrieves a dataset
    2. Adds test examples
    3. Runs evaluation with custom evaluators
    4. Returns experiment results
    """
    client = Client()
    
    # Create or get dataset
    dataset_id = create_dataset(client, dataset_name)
    
    # Add examples
    add_examples_to_dataset(client, dataset_id)
    
    # Run evaluation
    print("\n🚀 Starting LangSmith evaluation...")
    print("=" * 60)
    
    results = evaluate(
        run_agent,
        data=dataset_id,
        evaluators=[correctness_evaluator],
        experiment_prefix="langgraph_qa_agent",
        max_concurrency=2,
        description="Evaluation of LangGraph QA agent with critique and revision workflow"
    )
    
    print("\n✅ Evaluation complete!")
    print(f"📊 View results in LangSmith UI: https://smith.langchain.com/")
    print(f"   Navigate to: Datasets & Experiments > {dataset_name}")
    
    return results


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    import os
    
    # Check for required API keys
    if not os.getenv("GOOGLE_API_KEY"):
        print("⚠️  Warning: GOOGLE_API_KEY not set")
    
    if not os.getenv("LANGSMITH_API_KEY"):
        print("⚠️  Warning: LANGSMITH_API_KEY not set")
        print("   LangSmith evaluation will not work without this key")
        print("   Get your API key from: https://smith.langchain.com/")
    
    print("=" * 60)
    print("LANGGRAPH QA AGENT WITH LANGSMITH EVALUATION")
    print("=" * 60)
    print()
    
    # Option 1: Quick test run
    print("📝 Quick Test Run:")
    print("-" * 60)
    test_question = "What is the capital of France?"
    result = run_agent(test_question)
    print(f"Question: {test_question}")
    print(f"Answer: {result['answer']}")
    print(f"Revised: {result['revised']}")
    print()
    
    # Option 2: Run full LangSmith evaluation
    print("=" * 60)
    print("LANGSMITH EVALUATION (SDK)")
    print("=" * 60)
    print()
    print("To run evaluation, uncomment the line below:")
    print("# run_langsmith_evaluation()")
    print()
    
    # Uncomment to run evaluation:
    run_langsmith_evaluation()
    
    print()
    print("=" * 60)
    print("VIEWING RESULTS IN LANGSMITH UI")
    print("=" * 60)
    print()
    print("After running evaluation, view results in the LangSmith UI:")
    print()
    print("1. Go to: https://smith.langchain.com/")
    print("2. Navigate to: Datasets & Experiments")
    print("3. Find your dataset: 'qa_agent_evaluation'")
    print("4. Click on the experiment: 'langgraph_qa_agent_<timestamp>'")
    print()
    print("In the UI you can:")
    print("  • View all test cases and their scores")
    print("  • See detailed traces of each agent run")
    print("  • Analyze which questions needed revision")
    print("  • Compare performance across different runs")
    print("  • Export results for further analysis")
    print()