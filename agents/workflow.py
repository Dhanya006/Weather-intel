import time

from langgraph.graph import StateGraph, START, END

from agents.agent_state import (
    AgentState,
    initialize_state
)

from agents.supervisor import create_plan

from agents.executor import (
    prepare_execution,
    execute_action,
    finalize_execution
)

from agents.explanation_agent import explain_results

from agents.forecast_assembly import get_local_today


# 1. Supervisor node

def supervisor_node(state):

    state = create_plan(state)

    return state


# 2. Prepare execution node

def preparation_node(state):

    state = prepare_execution(state)

    state["next_action"] = ""

    return state


# 3. Select next action

def select_action_node(state):

    state = state.copy()

    if state["workflow_status"] == "STEP_LIMIT_REACHED":

        state["next_action"] = "FINISH"

        return state

    # Identify tools already processed

    processed_tools = (

        set(state["completed_tools"])

        | set(state["failed_tools"])
    )

    # Include intentional skips

    for log in state["agent_logs"]:

        if log.get("status") == "NOT_APPLICABLE":

            processed_tools.add(log["agent"])

    # Select the next pending tool

    for tool in state["execution_plan"]:

        if tool not in processed_tools:

            state["next_action"] = tool

            return state

    # No remaining tools

    state["next_action"] = "FINISH"

    return state


# 4. Conditional routing

def route_action(state):

    if state["next_action"] == "FINISH":

        return "finalize"

    return "execute"


# 5. Execute selected agent

def execution_node(state):

    tool_name = state["next_action"]

    state = execute_action(
        state,
        tool_name
    )

    return state


# 6. Finalize workflow

def finalization_node(state):

    state = finalize_execution(state)

    state["next_action"] = ""

    return state


# 7. Build LangGraph workflow

def build_workflow(use_ai=False):

    graph = StateGraph(AgentState)

    # Explanation mode

    def explanation_node(state):

        return explain_results(

            state,

            use_ai=use_ai
        )

    # Register nodes

    graph.add_node(
        "supervisor",
        supervisor_node
    )

    graph.add_node(
        "prepare",
        preparation_node
    )

    graph.add_node(
        "select_action",
        select_action_node
    )

    graph.add_node(
        "execute",
        execution_node
    )

    graph.add_node(
        "finalize",
        finalization_node
    )

    graph.add_node(
        "explanation",
        explanation_node
    )

    # Define workflow connections

    graph.add_edge(
        START,
        "supervisor"
    )

    graph.add_edge(
        "supervisor",
        "prepare"
    )

    graph.add_edge(
        "prepare",
        "select_action"
    )

    # Conditional execution loop

    graph.add_conditional_edges(

        "select_action",

        route_action,

        {
            "execute": "execute",
            "finalize": "finalize"
        }
    )

    graph.add_edge(
        "execute",
        "select_action"
    )

    graph.add_edge(
        "finalize",
        "explanation"
    )

    graph.add_edge(
        "explanation",
        END
    )

    return graph.compile()


# 8. Main workflow function

def run_weather_workflow(

    query,

    city,

    forecast_date,

    selected_model="qwen/qwen3.8-27b",

    use_ai=False

):

    start = time.perf_counter()

    # Initialize shared agent state

    state = initialize_state(

        query=query,

        city=city,

        forecast_date=str(forecast_date),

        selected_model=selected_model
    )

    # Build compiled graph

    workflow = build_workflow(
        use_ai=use_ai
    )

    # Execute LangGraph workflow

    result = workflow.invoke(

        state,

        config={
            "recursion_limit": 100
        }
    )

    result["execution_time_seconds"] = round(

        time.perf_counter() - start,

        3
    )

    return result


# 9. Test LangGraph integration

if __name__ == "__main__":

    print("WEATHERINTEL AI - LANGGRAPH WORKFLOW")
    print("=" * 60)

    city = "Bengaluru"

    today = get_local_today(city)

    scenarios = [

        {
            "name": "Current weather query",
            "query": "What is the current weather?",
            "expected_tools": 1
        },

        {
            "name": "Rain forecast query",
            "query": "Will it rain?",
            "expected_tools": 4
        },

        {
            "name": "Complete weather analysis",
            "query": "Give me a complete weather analysis",
            "expected_tools": 9
        }
    ]

    for scenario in scenarios:

        print("\nSCENARIO:", scenario["name"])

        result = run_weather_workflow(

            query=scenario["query"],

            city=city,

            forecast_date=str(today.date()),

            use_ai=False
        )

        print("Query:", result["query"])

        print("Intent:", result["intent"])

        print(
            "Execution plan:",
            result["execution_plan"]
        )

        print(
            "Workflow status:",
            result["workflow_status"]
        )

        print(
            "Completed tools:",
            result["completed_tools"]
        )

        print(
            "Failed tools:",
            result["failed_tools"]
        )

        print(
            "Execution steps:",
            result["step_count"]
        )

        print(
            "Execution time:",
            result["execution_time_seconds"],
            "seconds"
        )

        print(
            "Token usage:",
            result["token_usage"]
        )

        print("\nFINAL RESPONSE")

        print(result["final_response"])

        # Validate dynamic tool selection

        assert (

            len(result["execution_plan"])

            == scenario["expected_tools"]
        )

        # Validate zero-token execution

        assert (

            result["token_usage"]["total_tokens"]

            == 0
        )

        # Validate response generation

        assert result["final_response"].strip()

        # Validate successful execution

        assert result["workflow_status"] == "SUCCESS"

        print("\nValidation: PASSED")

        print("-" * 60)

    # Display graph structure

    print("\nLANGGRAPH STRUCTURE")

    workflow = build_workflow()

    print(
        workflow.get_graph().draw_mermaid()
    )

    print("\nLANGGRAPH INTEGRATION TEST COMPLETED")