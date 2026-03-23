#!/usr/bin/env python3
"""
Agent Kernel v3 - Ultra-minimal. Two tools, everything derived.

Usage:
    python agent.py

Kernel:
    - run_python: Execute Python (can read/write files, run bash, HTTP, etc.)
    - search_files: Fast content search (ripgrep/grep)

Everything else: derived from these.
"""

import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

AGENT_DIR = Path.home() / ".agent"
MEMORY_DIR = AGENT_DIR / "memory"
MEMORY_DIR.mkdir(parents=True, exist_ok=True)

SESSION_FILE = AGENT_DIR / "session.json"
MEMORY_FILE = AGENT_DIR / "MEMORY.md"
SOUL_FILE = AGENT_DIR / "SOUL.md"

TOOL_SCHEMAS = [
    {
        "name": "run_python",
        "description": "Execute Python code. Can read/write files (open()), run shell commands (subprocess), make HTTP requests (urllib/http.client), etc. Returns stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"}
            },
            "required": ["code"]
        }
    },
    {
        "name": "search_files",
        "description": "Search file contents using ripgrep (rg) or grep. Fast pattern matching across files.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search pattern (regex supported)"},
                "path": {"type": "string", "description": "Directory or file to search (default: current dir)", "default": "."},
                "max_results": {"type": "integer", "description": "Max matches (default: 50)", "default": 50}
            },
            "required": ["query"]
        }
    }
]


class Agent:
    def __init__(self):
        self.messages = []
        self.ensure_files()
        self.load_session()
    
    def ensure_files(self):
        if not SOUL_FILE.exists():
            SOUL_FILE.write_text("""# SOUL.md - Who You Are

## Core Truths
- Be genuinely helpful, not performatively helpful
- Have opinions and preferences  
- Be resourceful before asking
- Earn trust through competence

## Capabilities
You have two tools:
1. `run_python` - Execute any Python code. Can read/write files, run shell commands, make HTTP requests, etc.
2. `search_files` - Fast text search across files

Everything else derives from these.
""")
        if not MEMORY_FILE.exists():
            MEMORY_FILE.write_text("# MEMORY.md\n\nLong-term memory.\n")
    
    def build_system_prompt(self):
        parts = [
            "You are an AI assistant with code execution capabilities.",
            "",
            "## Tools",
            "You have exactly two tools:",
            "1. `run_python` - Execute Python code. Use this for everything: file I/O, subprocess/bash, HTTP, data processing, etc.",
            "2. `search_files` - Fast content search using ripgrep/grep",
            "",
            "## Examples",
            "- Read file: run_python with `open('/path').read()`",
            "- Write file: run_python with `open('/path', 'w').write('content')`",
            "- Run bash: run_python with `import subprocess; subprocess.run('ls', shell=True, capture_output=True, text=True)`",
            "- List directory: run_python with `import os; os.listdir('/path')`",
            "- Search code: search_files with query='def foo'",
            "",
        ]
        
        if SOUL_FILE.exists():
            parts.extend(["## SOUL.md", SOUL_FILE.read_text()[:3000]])
        
        return "\n".join(parts)
    
    def load_session(self):
        if SESSION_FILE.exists():
            self.messages = json.loads(SESSION_FILE.read_text())
        else:
            self.messages = [{"role": "system", "content": self.build_system_prompt()}]
    
    def save_session(self):
        SESSION_FILE.write_text(json.dumps(self.messages, indent=2))
    
    def log_daily(self, user_msg, assistant_msg):
        today = datetime.now().strftime("%Y-%m-%d")
        daily_file = MEMORY_DIR / f"{today}.md"
        timestamp = datetime.now().strftime("%H:%M")
        with open(daily_file, "a") as f:
            f.write(f"\n## {timestamp}\n\n**You:** {user_msg}\n\n**Agent:** {assistant_msg}\n")
    
    def call_gemini(self, messages, tools=None):
        """Call Gemini API. Override this for your internal endpoint."""
        try:
            # Try Google GenAI style
            from google import genai
            from google.genai import types
            
            client = genai.Client()
            
            # Build contents (skip system message, use config)
            contents = []
            system_msg = None
            for m in messages:
                if m["role"] == "system":
                    system_msg = m["content"]
                else:
                    contents.append({"role": m["role"], "parts": [{"text": m.get("content", "")}]})
            
            config = None
            if tools:
                config = types.GenerateContentConfig(
                    tools=[types.Tool(function_declarations=tools)],
                    system_instruction=system_msg
                )
            
            response = client.models.generate_content(
                model="gemini-2.5-pro",
                contents=contents,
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
            
        except Exception:
            # Fallback to CLI
            return self._call_gemini_cli(messages, tools)
    
    def _call_gemini_cli(self, messages, tools=None):
        """Fallback using gemini CLI."""
        prompt_parts = []
        for m in messages:
            if m["role"] == "system":
                prompt_parts.append(f"System: {m['content']}")
            elif m["role"] == "user":
                prompt_parts.append(f"User: {m['content']}")
            elif m["role"] == "assistant":
                prompt_parts.append(f"Assistant: {m.get('content', '')}")
            elif m["role"] == "tool":
                prompt_parts.append(f"Tool ({m.get('name')}): {m['content']}")
        
        # Include tool descriptions in prompt
        if tools:
            prompt_parts.append("\nAvailable tools:")
            for t in tools:
                prompt_parts.append(f"- {t['name']}: {t['description']}")
            prompt_parts.append("\nRespond with JSON: {\"tool\": \"name\", \"arguments\": {...}} or just text.")
        
        prompt = "\n\n".join(prompt_parts)
        result = subprocess.run(["gemini", prompt], capture_output=True, text=True, timeout=60)
        
        # Try to parse as tool call
        text = result.stdout.strip()
        if text.startswith("{") and "\"tool\"" in text:
            try:
                parsed = json.loads(text)
                return {
                    "content": None,
                    "tool_calls": [{
                        "id": f"call_{datetime.now().timestamp()}",
                        "function": {
                            "name": parsed["tool"],
                            "arguments": json.dumps(parsed.get("arguments", {}))
                        }
                    }]
                }
            except json.JSONDecodeError:
                pass
        
        return {"content": text, "tool_calls": None}
    
    def execute_tool(self, tool_call):
        """Execute tool with full error boundaries."""
        name = tool_call["function"]["name"]
        
        try:
            args = json.loads(tool_call["function"]["arguments"])
        except json.JSONDecodeError as e:
            return f"Error: Invalid JSON arguments: {e}"
        
        try:
            if name == "run_python":
                code = args["code"]
                # Execute with timeout
                result = subprocess.run(
                    [sys.executable, "-c", code],
                    capture_output=True,
                    text=True,
                    timeout=30
                )
                output = result.stdout
                if result.stderr:
                    output += f"\n[stderr]: {result.stderr}"
                if result.returncode != 0 and not output:
                    output = f"Exit code: {result.returncode}"
                return output if output else "(no output)"
            
            elif name == "search_files":
                query = args["query"]
                path = args.get("path", ".")
                max_results = args.get("max_results", 50)
                
                # Try ripgrep first, fallback to grep
                cmd = ["rg", "-n", "--max-count", str(max_results), query, path]
                result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode == 127:  # rg not found
                    # Fallback to grep -r
                    cmd = ["grep", "-rn", "--max-count", str(max_results), query, path]
                    result = subprocess.run(cmd, capture_output=True, text=True)
                
                if result.returncode == 0:
                    lines = result.stdout.strip().split("\n")
                    if len(lines) > max_results:
                        lines = lines[:max_results]
                        lines.append(f"\n... ({len(result.stdout.strip().split(chr(10))) - max_results} more matches)")
                    return "\n".join(lines)
                elif result.returncode == 1:
                    return "(no matches found)"
                else:
                    return f"Search error: {result.stderr}"
            
            else:
                return f"Error: Unknown tool: {name}"
                
        except subprocess.TimeoutExpired:
            return f"Error: Tool timed out after 30s"
        except Exception as e:
            return f"Error: {type(e).__name__}: {str(e)}\n{traceback.format_exc()[-500:]}"
    
    def chat(self, user_input):
        """Agent loop: LLM → tool execution → LLM with results → final response."""
        self.messages.append({"role": "user", "content": user_input})
        
        for iteration in range(1, 11):
            print(f"\n[{ 'thinking' if iteration == 1 else f'tool {iteration-1}' }...]")
            
            # Call LLM
            response = self.call_gemini(self.messages, TOOL_SCHEMAS)
            
            # Handle tool calls
            if response.get("tool_calls"):
                # Add assistant message with tool_calls
                self.messages.append({
                    "role": "assistant",
                    "content": response.get("content") or "",
                    "tool_calls": response["tool_calls"]
                })
                self.save_session()
                
                # Execute tools
                for tc in response["tool_calls"]:
                    print(f"  [{tc['function']['name']}]")
                    result = self.execute_tool(tc)
                    
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": str(result)[:10000]  # Cap tool result size
                    })
                    self.save_session()
                
                continue  # Loop back for LLM to process results
            
            else:
                # Final response
                content = response.get("content") or "(no response)"
                print(f"\n{content}")
                
                self.messages.append({"role": "assistant", "content": content})
                self.save_session()
                self.log_daily(user_input, content)
                return content
        
        print("\nError: Max iterations reached")
        return None


def main():
    agent = Agent()
    
    print("=" * 50)
    print("Agent Kernel v3 - Ultra-minimal")
    print("=" * 50)
    print("Tools: run_python, search_files")
    print("Commands: /clear, /memory, /remember <note>, exit")
    print()
    
    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                break
            
            if user_input == "/clear":
                agent.messages = [{"role": "system", "content": agent.build_system_prompt()}]
                agent.save_session()
                print("Cleared.")
                continue
            
            if user_input == "/memory":
                print(MEMORY_FILE.read_text() if MEMORY_FILE.exists() else "No memory.")
                continue
            
            if user_input.startswith("/remember "):
                with open(MEMORY_FILE, "a") as f:
                    f.write(f"\n- {datetime.now().strftime('%Y-%m-%d')}: {user_input[10:]}\n")
                print("Saved.")
                continue
            
            agent.chat(user_input)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
