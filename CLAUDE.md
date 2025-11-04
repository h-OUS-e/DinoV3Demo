# CLAUDE.md
This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Project Overview
To do.

# Coding Principle
Write code for clarity first. Prefer readable, maintainable solutions with clear names, comments only where things are unclear, and follow code quality best practices.

## Code Quality & Best Practices
- **DRY (Don't Repeat Yourself)**: Reuse functions instead of duplicating logic. Always check if other files might have a function you can reuse.
- **Single Source of Truth**: Define each piece of knowledge exactly once.
- **Encapsulation**: Keep related logic together in the same class/module.
- **Single Responsibility**: Each function/class should do one thing well.
- **Avoid Code Smells**: Avoid magic constants, hard-coded dependencies, anemic domain models, unless your are producting a quick test.

---

## Code style 
- Indentation: 4 spaces (no tabs)
- Line length: Maximum 88 characters
- Blank lines: Use 2 between top-level functions and classes, 1 inside methods
- Code should be explicit, clear, and consistent.
- Keep code simple and avoid boilerplate.
- Prefer readability over clever tricks.
- Use docstrings with Google Style but keep dscription, short, minimal and concise.
- Do not add examples in docstring unless it is a complicated function.
- Avoid adding emojis or em dashes. Only use ✓ to indicate completed items.

---

## Python Coding Style
- Use classes for any object that may need multiple methods.
- Use functions for any simple one time tasks.
- Prefer functions over classes where possible.
- Always attempt to reuse classes and functions.
- Always attempt to build classes that are general. If there is a specific object, build a general class, then build a specific class that inherits the parent general class.

---

## Testing with Example Usage
- Use `if __name__ == "__main__":` at the end of a python file to show how to use some functions
- Prefer running single tests, and not the whole test suite, for performance.
- Keep the test code simple. We can test things in an interactive notebook if you add  EXAMPLE_USAGE in the end.

---

## Importing modules in subfolders.
- If a python file is importing a module but doesn't live in root, add this code block at the top to allow it to import anything that exists in the project (in folder or outside of it):
``` python
import os
import sys
from pathlib import Path

# Reset root path if running file from here.
if Path.cwd().name != "{RootName}":
    def reset_project_root(marker="{RootName}"):
        path = Path(__file__).resolve()
        root = Path.cwd()
        for parent in path.parents:
            if parent.name == marker:
                root= parent
        sys.path.insert(0, str(root))
        os.chdir(root)  # Change working directory to project root
        print(root)
    reset_project_root()
```

---

# LLM Prompt Engineering Guide
Quick reference for creating effective prompts.
---

## LLM Prompt Style
- **Be Direct**: Use imperative voice. Say "Determine whether..." not "You are tasked with determining..."
- **No Filler**: Remove "Note that", "Please", "It's important to"
- **Task First**: State the core task in the first sentence
- Use `#` for every main prompting title
- Reuse the same prompting titles when possible (e.g. # Role, # Objective, # Planing, # Instructions, etc...)
- Prompt the model to "think" internally since we are using gpt-5-nano which is a reasoning model.
- Keep it short, simple, concise so it can be easily edited and adjusted. Do not over-specify.
- Avoid example-specific instructions.

---

## Formatting
- **Section Headers**: Use # as an appendix: `# Role, # Objective, # Planing, # Instructions, # Inputs, # Tasks, # Output JSON`
- **Field Names**: Bold in descriptions: `**username** (string): The Instagram handle`
- **Ranges**: Use en-dashes `0.95–1.0` not hyphens `0.95-1.0`
- **Precision**: Always specify: "rounded to two decimals"
- **Code Blocks**: Use ```json with complete example output

---

## Prompt Structure

---

## Key Patterns

---

## Checklist


# Project Folder Hierarchy
The project as of now has two folders, agents and prompts. Agents includes all the LLM agents that will import prompts into instructions payload from prompts folder.
Create prompts in the prompt folder, and agents in the agent folder. Any other python files or utils or main.py should be in root.