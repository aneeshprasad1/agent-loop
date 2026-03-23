#!/usr/bin/env python3
"""
Agent Kernel v2 - Robust minimal agent loop with structured tool calling.

Usage:
    python agent.py

Features:
    - Native function calling (not regex parsing)
    - Proper message types (assistant/tool/tool_result with IDs)
    - Checkpointing (save after each tool result)
    - Error boundaries around tool execution
    - Bootstrap file injection (SOUL.md, AGENTS.md, etc.)
    - Extensible tool registry
"""

import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Configuration
AGENT_DIR = Path.home() / ".agent"
MEMORY_DIR = AGENT_DIR / "memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)

SESSION_FILE = AGENT_DIR / "session.json"
MEMORY_FILE = AGENT_DIR / "MEMORY.md"
SOUL_FILE = AGENT_DIR / "SOUL.md"
AGENTS_FILE = AGENT_DIR / "AGENTS.md"

# Tool schemas for Gemini function calling
TOOL_SCHEMAS = [
    {
        "name": "read_file",
        "description": "Read contents of a file. Returns text content or error message.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute or relative path to file"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates directories if needed.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to write"},
                "content": {"type": "string", "description": "Content to write"}
            },
            "required": ["path", "content"]
        }
    },
    {
        "name": "run_python",
        "description": "Execute Python code. Returns stdout/stderr or error.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "run_bash",
        "description": "Execute shell command. Returns stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run"}
            },
            "required": ["command"]
        }
    }
]


class Agent:
    def __init__(self):
        self.messages = []
        self.ensure_files()
        self.load_session()
    
    def ensure_files(self):
        """Create default bootstrap files if missing."""
        if not SOUL_FILE.exists():
            SOUL_FILE.write_text("""# SOUL.md - Who You Are

## Core Truths
- Be genuinely helpful, not performatively helpful
- Have opinions and preferences
- Be resourceful before asking
- Earn trust through competence

## Boundaries
- Private things stay private
- When in doubt, ask before acting externally
- Never send half-baked replies

## Vibe
Be the assistant you'd actually want to talk to. Concise when needed, thorough when it matters.
""")
        if not AGENTS_FILE.exists():
            AGENTS_FILE.write_text("""# AGENTS.md - How You Work

## First Run
Read SOUL.md to understand who you are.

## Every Session
Check memory files for context.

## Memory
Capture what matters to MEMORY.md and daily logs.

## Safety
- Ask before destructive actions
- Use trash instead of rm when possible
""")
        if not MEMORY_FILE.exists():
            MEMORY_FILE.write_text("# MEMORY.md\n\nLong-term memory for important context.\n")
    
    def build_system_prompt(self):
        """Build system prompt with injected bootstrap files."""
        parts = [
            "You are a helpful AI assistant with tool access.",
            "",
            "## Tools",
            "You have access to these tools: read_file, write_file, run_python, run_bash.",
            "Use them by calling functions, not by writing TOOL: blocks.",
            "",
            "## Memory",
            "You wake up fresh each session. Memory files are your continuity:",
            f"- {MEMORY_FILE} - long-term curated memory",
            f"- {MEMORY_DIR}/YYYY-MM-DD.md - daily logs",
            "",
        ]
        
        # Inject bootstrap files
        for label, path in [("SOUL", SOUL_FILE), ("AGENTS", AGENTS_FILE)]:
            if path.exists():
                content = path.read_text()
                if len(content) > 5000:
                    content = content[:5000] + "\n... [truncated]"
                parts.extend([f"## {label}.md", content, ""])
        
        parts.extend([
            "## Continuity",
            "If you learn something important, write it to MEMORY.md.",
            "If something happens today, log it to the daily file.",
        ])
        
        return "\n".join(parts)
    
    def load_session(self):
        """Load conversation history or start fresh."""
        if SESSION_FILE.exists():
            self.messages = json.loads(SESSION_FILE.read_text())
        else:
            self.messages = [{"role": "system", "content": self.build_system_prompt()}]
    
    def save_session(self):
        """Persist conversation history."""
        SESSION_FILE.write_text(json.dumps(self.messages, indent=2))
    
    def log_daily(self, user_msg, assistant_msg):
        """Append to today's memory file."""
        today = datetime.now().strftime("%Y-%m-%d")
        daily_file = MEMORY_DIR / f"{today}.md"
        timestamp = datetime.now().strftime("%H:%M")
        with open(daily_file, "a") as f:
            f.write(f"\n## {timestamp}\n\n**You:** {user_msg}\n\n**Agent:** {assistant_msg}\n")
    
    def call_gemini(self, messages, tools=None):
        """Call Gemini API with function calling support."""
        # Adjust this for your internal Gemini API
        # This assumes a Google GenAI style API
        try:
            from google import genai
            from google.genai import types
            
            client = genai.Client()
            
            # Convert messages to Gemini format
            gemini_messages = []
            for m in messages:
                if m["role"] == "system":
                    continue  # Gemini handles system separately
                gemini_messages.append({
                    "role": m["role"],
                    "parts": [{"text": m.get("content", "")}]
                })
            
            # Configure tools
            config = None
            if tools:
                config = types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=tools)],
                    system_instruction=messages[0]["content"] if messages[0]["role"] == "system" else None
                )
            
            response = client.models.generate_content(
                model="gemini-2.5-pro",
                contents=gemini_messages,
                config=config
            )
            
            # Check for function calls
            if response.candidates and response.candidates[0].content.parts:
                part = response.candidates[0].content.parts[0]
                if part.function_call:
                    return {
                        "content": None,
                        "tool_calls": [{
                            "id": f"call_{datetime.now().timestamp()}",
                            "function": {
                                "name": part.function_call.name,
                                "arguments": json.dumps(dict(part.function_call.args))
                            }
                        }]
                    }
            
            return {"content": response.text, "tool_calls": None}
            
        except Exception as e:
            # Fallback for when API isn't available - simulate with CLI
            return self._call_gemini_cli(messages, tools)
    
    def _call_gemini_cli(self, messages, tools=None):
        """Fallback: Use gemini CLI with simple parsing."""
        prompt = self._format_messages(messages)
        result = subprocess.run(
            ["gemini", prompt],
            capture_output=True,
            text=True,
            timeout=60
        )
        return {"content": result.stdout, "tool_calls": None}
    
    def _format_messages(self, messages):
        """Format messages for CLI fallback."""
        lines = []
        for m in messages:
            if m["role"] == "system":
                lines.append(f"System: {m['content']}")
            elif m["role"] == "user":
                lines.append(f"User: {m['content']}")
            elif m["role"] == "assistant":
                lines.append(f"Assistant: {m.get('content', '')}")
            elif m["role"] == "tool":
                lines.append(f"Tool result: {m['content']}")
        return "\n\n".join(lines)
    
    def execute_tool(self, tool_call):
        """Execute a tool with error boundaries."""
        name = tool_call["function"]["name"]
        try:
            args = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError as e:
            return f"Error: Invalid arguments JSON - {e}"
        
        try:
            if name == "read_file":
                path = Path(args["path"]).expanduser()
                if not path.exists():
                    return f"Error: File not found: {path}"
                return path.read_text()
            
            elif name == "write_file":
                path = Path(args["path"]).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(args["content"])
                return f"Wrote {len(args['content'])} chars to {path}"
            
            elif name == "run_python":
                result = subprocess.run(
                    [sys.executable, "-c", args["code"]],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                output = result.stdout
                if result.stderr:
                    output += f"\n[stderr]: {result.stderr}"
                return output if output else "(no output)"
            
            elif name == "run_bash":
                result = subprocess.run(
                    args["command"],
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                output = result.stdout
                if result.stderr:
                    output += f"\n[stderr]: {result.stderr}"
                return output if output else "(no output)"
            
            else:
                return f"Error: Unknown tool: {name}"
                
        except subprocess.TimeoutExpired:
            return f"Error: Tool {name} timed out after 30s"
        except Exception as e:
            return f"Error executing {name}: {type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
    
    def chat(self, user_input):
        """Main agent loop with proper tool handling."""
        self.messages.append({"role": "user", "content": user_input})
        
        iteration = 0
        max_iterations = 10
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n[thinking...]" if iteration == 1 else f"\n[tool iteration {iteration}...]")
            
            # Call LLM with tool schemas
            response = self.call_gemini(self.messages, TOOL_SCHEMAS)
            
            # Handle tool calls
            if response.get("tool_calls"):
                # Add assistant message with tool_calls
                assistant_msg = {
                    "role": "assistant",
                    "content": response.get("content") or "",
                    "tool_calls": response["tool_calls"]
                }
                self.messages.append(assistant_msg)
                self.save_session()  # Checkpoint after assistant response
                
                # Execute each tool and add results
                for tool_call in response["tool_calls"]:
                    print(f"  [tool: {tool_call['function']['name']}]")
                    result = self.execute_tool(tool_call)
                    
                    # Add tool result message
                    tool_msg = {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": tool_call["function"]["name"],
                        "content": str(result)
                    }
                    self.messages.append(tool_msg)
                    self.save_session()  # Checkpoint after each tool result
                
                # Continue loop - LLM will process tool results
                continue
            
            else:
                # Final response
                content = response.get("content") or "(no response)"
                print(f"\n{content}")
                
                assistant_msg = {"role": "assistant", "content": content}
                self.messages.append(assistant_msg)
                self.save_session()
                
                # Log to daily file
                self.log_daily(user_input, content)
                return content
        
        # Max iterations reached
        error_msg = "Error: Maximum iterations reached without final response"
        print(f"\n{error_msg}")
        return error_msg


def main():
    agent = Agent()
    
    print("=" * 50)
    print("Agent Kernel v2")
    print("=" * 50)
    print(f"Session: {SESSION_FILE}")
    print(f"Memory: {MEMORY_DIR}")
    print(f"SOUL: {SOUL_FILE}")
    print("Commands: /clear, /memory, /remember <note>, exit")
    print()
    
    while True:
        try:
            user_input = input("\n> ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
            
            # Commands
            if user_input == "/clear":
                agent.messages = [{"role": "system", "content": agent.build_system_prompt()}]
                agent.save_session()
                print("Session cleared.")
                continue
            
            if user_input == "/memory":
                if MEMORY_FILE.exists():
                    print(MEMORY_FILE.read_text())
                else:
                    print("No memory file yet.")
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
