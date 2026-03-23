#!/usr/bin/env python3
"""
Minimal Agent Loop - OpenClaw-style personal agent for your workstation.

Usage:
    python agent.py

Features:
    - Persistent conversation memory
    - Tool use (python, bash, read, write)
    - Daily logging to memory files
    - Simple REPL interface
"""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Configuration
AGENT_DIR = Path.home() / ".agent"
MEMORY_DIR = AGENT_DIR / "memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)

# Files
SESSION_FILE = AGENT_DIR / "session.json"
MEMORY_FILE = AGENT_DIR / "MEMORY.md"
SOUL_FILE = AGENT_DIR / "SOUL.md"

# Tools available to the agent
TOOLS_PROMPT = """
You are a helpful assistant running in a terminal agent loop. You can use tools by responding in this format:

TOOL: python
```
code here
```

TOOL: bash
```
command here
```

TOOL: read
```
/path/to/file
```

TOOL: write
```
/path/to/file
---
content here
```

Or just respond normally if no tools are needed. After using tools, I'll show you the results and you can continue.
""".strip()


class Agent:
    def __init__(self):
        self.history = self.load_session()
        self.ensure_files()
    
    def ensure_files(self):
        """Create default memory files if they don't exist."""
        if not SOUL_FILE.exists():
            SOUL_FILE.write_text("# SOUL.md\n\nYou are a helpful coding assistant.\n")
        if not MEMORY_FILE.exists():
            MEMORY_FILE.write_text("# MEMORY.md\n\nLong-term memory for important context.\n")
    
    def load_session(self):
        """Load conversation history from disk."""
        if SESSION_FILE.exists():
            return json.loads(SESSION_FILE.read_text())
        return [{"role": "system", "content": TOOLS_PROMPT}]
    
    def save_session(self):
        """Save conversation history to disk."""
        SESSION_FILE.write_text(json.dumps(self.history, indent=2))
    
    def log_daily(self, user_msg, assistant_msg):
        """Append to today's memory file."""
        today = datetime.now().strftime("%Y-%m-%d")
        daily_file = MEMORY_DIR / f"{today}.md"
        
        timestamp = datetime.now().strftime("%H:%M")
        entry = f"\n## {timestamp}\n\n**You:** {user_msg}\n\n**Agent:** {assistant_msg}\n"
        
        with open(daily_file, "a") as f:
            f.write(entry)
    
    def call_gemini(self, messages):
        """Call Gemini CLI with conversation history."""
        # Convert messages to Gemini CLI format
        prompt = self.format_messages(messages)
        
        result = subprocess.run(
            ["gemini", prompt],  # Adjust if your CLI has different syntax
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            return f"Error: {result.stderr}"
        
        return result.stdout.strip()
    
    def format_messages(self, messages):
        """Convert message history to a single prompt."""
        lines = []
        for m in messages:
            role = m["role"]
            content = m["content"]
            if role == "system":
                lines.append(f"System: {content}")
            elif role == "user":
                lines.append(f"User: {content}")
            elif role == "assistant":
                lines.append(f"Assistant: {content}")
            elif role == "tool":
                lines.append(f"Tool result: {content}")
        return "\n\n".join(lines)
    
    def execute_tool(self, response):
        """Parse and execute any tool calls in the response."""
        if "TOOL:" not in response:
            return None
        
        lines = response.split("\n")
        tool_type = None
        code_lines = []
        results = []
        
        for line in lines:
            if line.startswith("TOOL:"):
                # Execute previous tool if exists
                if tool_type and code_lines:
                    result = self.run_tool(tool_type, "\n".join(code_lines))
                    results.append(f"{tool_type}: {result}")
                
                tool_type = line.replace("TOOL:", "").strip().lower()
                code_lines = []
            elif line.startswith("```"):
                continue
            else:
                code_lines.append(line)
        
        # Execute last tool
        if tool_type and code_lines:
            result = self.run_tool(tool_type, "\n".join(code_lines))
            results.append(f"{tool_type}: {result}")
        
        return "\n".join(results) if results else None
    
    def run_tool(self, tool_type, code):
        """Execute a specific tool."""
        try:
            if tool_type == "python":
                # Execute Python code
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                stdout = result.stdout.strip()
                stderr = result.stderr.strip()
                return stdout if stdout else (stderr if stderr else "Done.")
            
            elif tool_type == "bash":
                # Execute shell command
                result = subprocess.run(
                    code,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                stdout = result.stdout.strip()
                stderr = result.stderr.strip()
                return stdout if stdout else (stderr if stderr else "Done.")
            
            elif tool_type == "read":
                # Read file
                path = Path(code.strip())
                if path.exists():
                    return path.read_text()
                return f"File not found: {path}"
            
            elif tool_type == "write":
                # Write file
                parts = code.split("---", 1)
                if len(parts) == 2:
                    path = Path(parts[0].strip())
                    content = parts[1].strip()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content)
                    return f"Wrote {len(content)} chars to {path}"
                return "Invalid write format"
            
            else:
                return f"Unknown tool: {tool_type}"
        
        except Exception as e:
            return f"Error: {e}"
    
    def chat(self, user_input):
        """Main chat loop."""
        # Add user message to history
        self.history.append({"role": "user", "content": user_input})
        
        # Get response from Gemini
        print("\n[thinking...]")
        response = self.call_gemini(self.history)
        
        # Display response
        print(f"\n{response}")
        
        # Check for and execute tools
        tool_result = self.execute_tool(response)
        if tool_result:
            print(f"\n[Tool result: {tool_result[:200]}...]")
            self.history.append({"role": "assistant", "content": response})
            self.history.append({"role": "tool", "content": tool_result})
            
            # Get follow-up from Gemini with tool results
            print("\n[processing results...]")
            response2 = self.call_gemini(self.history)
            print(f"\n{response2}")
            self.history.append({"role": "assistant", "content": response2})
        else:
            self.history.append({"role": "assistant", "content": response})
        
        # Save session
        self.save_session()
        
        # Log to daily file
        assistant_response = response
        if tool_result:
            assistant_response += f"\n\n[Tool used: {tool_result[:100]}...]"
        self.log_daily(user_input, assistant_response)
        
        return response


def main():
    agent = Agent()
    
    print("=" * 50)
    print("Agent Loop - Type 'exit' to quit")
    print("=" * 50)
    print(f"Memory: {MEMORY_DIR}")
    print(f"Session: {SESSION_FILE}")
    print()
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Special commands
            if user_input.startswith("/"):
                if user_input == "/clear":
                    agent.history = [{"role": "system", "content": TOOLS_PROMPT}]
                    agent.save_session()
                    print("Session cleared.")
                    continue
                
                if user_input == "/memory":
                    print(MEMORY_FILE.read_text() if MEMORY_FILE.exists() else "No memory file")
                    continue
                
                if user_input.startswith("/remember "):
                    note = user_input[10:]
                    with open(MEMORY_FILE, "a") as f:
                        f.write(f"\n- {datetime.now().strftime('%Y-%m-%d')}: {note}\n")
                    print("Added to memory.")
                    continue
            
            # Normal chat
            agent.chat(user_input)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
