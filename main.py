import os
import re
from typing import Dict, Any, Callable
from anthropic import Anthropic

class Agent:
    def __init__(self, tools: Dict[str, Callable], max_iterations=10):
        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.tools = tools
        self.max_iterations = max_iterations
        
        # Build tool descriptions for the system prompt
        tool_descriptions = "\n".join([
            f"- {name}: {func.__doc__ or 'No description'}"
            for name, func in tools.items()
        ])
        
        self.system_prompt = f"""You are a helpful assistant with access to tools. When you need to use a tool, format it exactly like this:

USE_TOOL(tool_name, arg1="value1", arg2="value2")

Available tools:
{tool_descriptions}

Only use tools when necessary to complete the user's request. If no tool is needed, respond normally."""
    
    def run(self, goal: str) -> str:
        messages = [{"role": "user", "content": goal}]
        
        for i in range(self.max_iterations):
            response = self.client.messages.create(
                model="claude-3-5-haiku-latest",
                max_tokens=1000,
                system=self.system_prompt,
                messages=messages
            )
            
            content = response.content[0].text
            messages.append({"role": "assistant", "content": content})
            
            # Check if Claude wants to use a tool
            tool_call = self._extract_tool_call(content)
            if not tool_call:
                return content  # No tool needed, we're done
            
            # Run the tool
            tool_name, args = tool_call
            if tool_name in self.tools:
                try:
                    result = self.tools[tool_name](**args)
                    messages.append({"role": "user", "content": f"Tool result: {result}"})
                except Exception as e:
                    messages.append({"role": "user", "content": f"Tool error: {str(e)}"})
            else:
                messages.append({"role": "user", "content": f"Tool '{tool_name}' not found"})
        
        return "Max iterations reached"
    
    def _extract_tool_call(self, text: str):
        # Look for pattern: USE_TOOL(tool_name, arg1="val1", arg2="val2")
        pattern = r'USE_TOOL\((\w+),\s*(.+?)\)'
        match = re.search(pattern, text)
        if not match:
            return None
        
        tool_name = match.group(1)
        args_str = match.group(2)
        
        # Parse args (handles quoted strings)
        args = {}
        for arg in re.findall(r'(\w+)=(["\']?)([^"\']+)\2', args_str):
            key, _, val = arg
            args[key] = val
        
        return tool_name, args

# Example tools
def get_weather(city: str) -> str:
    """Get current weather for a city"""
    # Mock weather data - replace with real API
    weather_data = {
        "london": "Cloudy, 15°C",
        "paris": "Sunny, 22°C", 
        "tokyo": "Rainy, 18°C"
    }
    return weather_data.get(city.lower(), f"Weather data not available for {city}")

def calculate(expression: str) -> str:
    """Calculate a mathematical expression"""
    try:
        # Safe eval for basic math
        allowed = set('0123456789+-*/()., ')
        if all(c in allowed for c in expression):
            result = eval(expression)
            return str(result)
        else:
            return "Invalid expression"
    except:
        return "Calculation error"

# Usage example
if __name__ == "__main__":
    # Make sure to set ANTHROPIC_API_KEY environment variable
    agent = Agent(tools={
        "get_weather": get_weather,
        "calculate": calculate
    })
    
    print("Agent Assistant Ready! Type 'quit' or 'exit' to end.")
    print("Available tools: get_weather, calculate")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
                
            if not user_input:
                continue
                
            result = agent.run(user_input)
            print(f"\nAgent: {result}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except EOFError:
            print("\n\nGoodbye!")
            break
