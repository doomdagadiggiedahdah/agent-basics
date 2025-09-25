import os
import re
import requests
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
        
        # while loop, really
        for i in range(self.max_iterations):

            # call the model
            response = self.client.messages.create(
                model="claude-3-5-haiku-latest",
                max_tokens=1000,
                system=self.system_prompt,
                messages=messages
            )
            
            # get just the actual response
            content = response.content[0].text
            messages.append({"role": "assistant", "content": content})
            
            # Check for tool usage
            tool_call = self._extract_tool_call(content)
            if not tool_call:
                return content  # if not, just return the actual response
            
            # begin the running of the tool
            # start with just destructuring
            tool_name, args = tool_call
            
            # Show the tool call to the user
            args_str = ", ".join([f"{k}='{v}'" for k, v in args.items()])
            print(f"\n🔧 Tool Call: {tool_name}({args_str})")
            
            if tool_name in self.tools:
                try:
                    result = self.tools[tool_name](**args) # thisi s where execution happens, not above.
                    print(f"🔧 Tool Result: {result}\n")
                    messages.append({"role": "user", "content": f"Tool result: {result}"})
                except Exception as e:
                    print(f"🔧 Tool Error: {str(e)}\n")
                    messages.append({"role": "user", "content": f"Tool error: {str(e)}"})
            else:
                error_msg = f"Tool '{tool_name}' not found"
                print(f"🔧 Tool Error: {error_msg}\n")
                messages.append({"role": "user", "content": error_msg})
        
        return "Max iterations reached"
    
    def _extract_tool_call(self, text: str):
        # Look for pattern: USE_TOOL(tool_name, arg1="val1", arg2="val2")
        pattern = r'USE_TOOL\((\w+),\s*(.+)\)' # parsing of tools and arguments.
        match = re.search(pattern, text, re.DOTALL)
        if not match:
            return None # done everytime; if no tool then None
        
        tool_name = match.group(1)
        args_str = match.group(2)
        
        # Parse args with better handling of quoted strings
        args = {}
        
        # Find all key="value" pairs, handling multiline quoted strings
        current_pos = 0
        while current_pos < len(args_str):
            # Find the next key ## idk what these keys are. ahhh variable and its argument
            key_match = re.search(r'(\w+)\s*=\s*', args_str[current_pos:])
            if not key_match:
                break
            
            key = key_match.group(1)
            key_end = current_pos + key_match.end()
            
            # Check if the value is quoted
            if key_end < len(args_str) and args_str[key_end] in ['"', "'"]:
                quote_char = args_str[key_end]
                value_start = key_end + 1
                
                # Find the closing quote, handling escaped quotes
                value_end = value_start
                while value_end < len(args_str):
                    if args_str[value_end] == quote_char and (value_end == value_start or args_str[value_end-1] != '\\'):
                        break
                    value_end += 1
                
                if value_end < len(args_str):
                    value = args_str[value_start:value_end]
                    args[key] = value
                    current_pos = value_end + 1
                else:
                    # Unclosed quote, take rest of string
                    value = args_str[value_start:]
                    args[key] = value
                    break
            else:
                # Unquoted value, find next comma or end
                comma_pos = args_str.find(',', key_end)
                if comma_pos == -1:
                    value = args_str[key_end:].strip()
                else:
                    value = args_str[key_end:comma_pos].strip()
                args[key] = value
                current_pos = comma_pos + 1 if comma_pos != -1 else len(args_str)
            
            # Skip comma and whitespace
            while current_pos < len(args_str) and args_str[current_pos] in ', \t\n':
                current_pos += 1
        
        return tool_name, args

# Example tools

# literally just an API call and its handling.
def get_weather(city: str) -> str:
    """Get current weather for a city using Open-Meteo API"""
    try:
        # Step 1: Get coordinates for the city using Nominatim geocoding
        geocode_url = f"https://nominatim.openstreetmap.org/search"
        geocode_params = {
            'city': city,
            'format': 'json',
            'limit': 1
        }
        geocode_headers = {
            'User-Agent': 'WeatherAgent/1.0 (example@email.com)'
        }
        
        geo_response = requests.get(geocode_url, params=geocode_params, headers=geocode_headers, timeout=10)
        geo_data = geo_response.json()
        
        if not geo_data:
            return f"City '{city}' not found. Please check the spelling."
        
        latitude = float(geo_data[0]['lat'])
        longitude = float(geo_data[0]['lon'])
        location_name = geo_data[0].get('display_name', city).split(',')[0]
        
        # Step 2: Get weather data from Open-Meteo API
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_params = {
            'latitude': latitude,
            'longitude': longitude,
            'current': 'temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code',
            'timezone': 'auto'
        }
        
        weather_response = requests.get(weather_url, params=weather_params, timeout=10)
        weather_data = weather_response.json()
        
        if 'current' not in weather_data:
            return f"Weather data not available for {city}"
        
        current = weather_data['current']
        temp = current['temperature_2m']
        humidity = current['relative_humidity_2m']
        wind_speed = current['wind_speed_10m']
        weather_code = current['weather_code']
        
        # Map weather codes to descriptions
        weather_descriptions = {
            0: "Clear sky",
            1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Fog", 48: "Depositing rime fog",
            51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
            61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
            71: "Slight snow fall", 73: "Moderate snow fall", 75: "Heavy snow fall",
            80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
            95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail"
        }
        
        weather_desc = weather_descriptions.get(weather_code, "Unknown weather condition")
        
        return f"{location_name}: {weather_desc}, {temp}°C (Humidity: {humidity}%, Wind: {wind_speed} km/h)"
        
    except requests.exceptions.RequestException as e:
        return f"Network error while fetching weather data: {str(e)}"
    except (KeyError, IndexError, ValueError) as e:
        return f"Error parsing weather data: {str(e)}"
    except Exception as e:
        return f"Unexpected error getting weather for {city}: {str(e)}"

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

def write_file(filename: str, content: str, mode: str = "w") -> str:
    """Write content to a file. Mode can be 'w' (overwrite) or 'a' (append)"""
    try:
        # Security: restrict to current directory and subdirectories only
        import os.path
        if '..' in filename or filename.startswith('/') or '~' in filename:
            return "Error: File path not allowed for security reasons. Use relative paths in current directory only."
        
        # Validate mode parameter
        if mode not in ['w', 'a']:
            return "Error: Mode must be 'w' (write/overwrite) or 'a' (append)"
        
        # Write the file
        with open(filename, mode, encoding='utf-8') as f:
            f.write(content)
        
        action = "written to" if mode == 'w' else "appended to"
        size = len(content.encode('utf-8'))
        return f"Successfully {action} '{filename}' ({size} bytes)"
        
    except PermissionError:
        return f"Error: Permission denied writing to '{filename}'"
    except OSError as e:
        return f"Error: Could not write to '{filename}': {str(e)}"
    except Exception as e:
        return f"Unexpected error writing to '{filename}': {str(e)}"

# Usage example
if __name__ == "__main__":
    agent = Agent(tools={
        "get_weather": get_weather,
        "calculate": calculate,
        "write_file": write_file
    })
    
    print("Agent Assistant Ready! Type 'quit' or 'exit' to end.")
    print("Available tools:")
    print("  • get_weather - Real-time weather data from Open-Meteo API (no API key needed!)")
    print("  • calculate - Mathematical calculations")
    print("  • write_file - Write content to files (supports write and append modes)")
    print("-" * 70)
    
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
