from typing import Dict, List, TypedDict, Any, Annotated, Optional, Union
import operator
import json
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.tools import BaseTool, ToolException
from operator import add, sub, mul, truediv
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Message schema
class AgentState(TypedDict):
    messages: List[Any]
    tools: List[Dict]

# Define calculator input schema
class CalculatorInput(BaseModel):
    expression: str = Field(description="The mathematical expression to evaluate")

# Define a simple calculator tool
class Calculator(BaseTool):
    name: str = "calculator"
    description: str = "Evaluate a mathematical expression."
    args_schema: Any = CalculatorInput
    
    def _run(self, expression: str) -> float:
        """Evaluate a mathematical expression."""
        try:
            return eval(expression, {"__builtins__": {}}, {"add": add, "sub": sub, "mul": mul, "div": truediv})
        except Exception as e:
            raise ToolException(f"Error evaluating expression: {str(e)}")

# Define the tools the agent will have access to
def get_tools():
    return [
        Calculator(),
    ]

# Convert tools to dict format for Azure OpenAI
def get_tools_as_dict():
    tools_list = []
    for tool in get_tools():
        tool_dict = {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }
        
        if hasattr(tool, "args_schema"):
            schema_dict = tool.args_schema.schema()
            if "properties" in schema_dict:
                tool_dict["function"]["parameters"]["properties"] = schema_dict["properties"]
                if "required" in schema_dict:
                    tool_dict["function"]["parameters"]["required"] = schema_dict["required"]
                    
        tools_list.append(tool_dict)
    
    return tools_list

# Use the tools directly in the agent
def execute_tool(tool_name, tool_input):
    tools_map = {tool.name: tool for tool in get_tools()}
    try:
        if tool_name in tools_map:
            tool = tools_map[tool_name]
            # Handle input as either a string or dict
            if isinstance(tool_input, str):
                try:
                    # Try to parse as JSON
                    parsed_input = json.loads(tool_input)
                    if isinstance(parsed_input, dict):
                        result = tool.invoke(parsed_input)
                    else:
                        result = tool.invoke({"expression": tool_input})
                except json.JSONDecodeError:
                    # Use as raw string input
                    result = tool.invoke({"expression": tool_input})
            elif isinstance(tool_input, dict):
                result = tool.invoke(tool_input)
            else:
                result = tool.invoke({"expression": str(tool_input)})
                
            return str(result)
        else:
            return f"Tool '{tool_name}' not found"
    except Exception as e:
        return f"Error: {str(e)}"

# Define node to call the LLM
def call_llm(state: AgentState):
    messages = state["messages"]
    
    # Initialize the LLM
    llm = AzureChatOpenAI(
        azure_endpoint=os.getenv("OPENAI_BASE_URL"),
        openai_api_version=os.getenv("API_VERSION"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        model=os.getenv("OPENAI_CHAT_MODEL"),
        openai_api_type="azure",
        max_tokens=8000,  # Reduced to avoid token limit issues
        temperature=0.7
    )
    
    # Get tools in the format Azure OpenAI expects
    tools_dict = get_tools_as_dict()
    
    # Don't add the extra prompt to avoid confusion
    response = llm.invoke(
        messages,
        tools=tools_dict
    )
    
    return {"messages": messages + [response]}

# Define node to handle tools
def handle_tools(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    # If no tool calls, we're done
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return {"messages": messages}
    
    # Execute tools
    outputs = []
    
    # Process all tool calls
    for tool_call in last_message.tool_calls:
        try:
            # Extract tool call information
            tool_name = tool_call.get("name", "unknown_tool")
            tool_args = tool_call.get("args", {})
            
            # Execute the tool
            result = execute_tool(tool_name, tool_args)
            
            # Create tool message
            tool_message = ToolMessage(
                content=str(result),
                name=tool_name,
                tool_call_id=tool_call.get("id", "")
            )
            outputs.append(tool_message)
        except Exception as e:
            # Handle errors
            tool_message = ToolMessage(
                content=f"Error executing tool: {str(e)}",
                name=tool_call.get("name", "unknown_tool"),
                tool_call_id=tool_call.get("id", "")
            )
            outputs.append(tool_message)
    
    return {"messages": messages + outputs}

# Define the routing logic
def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    
    # If the last message is from the AI and has no tool calls, we're done
    if isinstance(last_message, AIMessage):
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return "end"
        return "tools"
    # If the last message is tool output, continue with the agent
    elif isinstance(last_message, ToolMessage):
        return "agent"
    # Default fallback
    else:
        return "agent"

# Create the agent graph
def create_agent():
    # Define the graph
    builder = StateGraph(AgentState)
    
    # Add the nodes
    builder.add_node("agent", call_llm)
    builder.add_node("tools", handle_tools)
    
    # Add the edges
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "end": END,
        },
    )
    builder.add_edge("tools", "agent")
    
    # Set the entry point
    builder.set_entry_point("agent")
    
    # Compile the graph
    return builder.compile()

# Function to run the agent
def run_agent(input_message: str):
    agent = create_agent()
    
    # Initialize the state with just the messages
    state = {
        "messages": [HumanMessage(content=input_message)],
        "tools": [],  # Empty list, we're using get_tools_as_dict() in the LLM call
    }
    
    try:
        # Run the agent without streaming to avoid potential serialization issues
        final_state = agent.invoke(state)
        messages = final_state["messages"]
        
        # Return AI's responses
        ai_messages = [msg for msg in messages if isinstance(msg, AIMessage)]
        return ai_messages[-1].content if ai_messages else "No response generated."
    except Exception as e:
        # Return any errors that occur
        print(f"Error in agent execution: {str(e)}")
        return f"I encountered an error: {str(e)}"