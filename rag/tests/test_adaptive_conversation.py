"""
Interactive command-line test of the adaptive assessment.

Run from the project root:

    python -m rag.tests.test_adaptive_conversation

The conversation logic lives in rag/assessment/conversation_engine.py so
that the web API (ml_api.py) uses exactly the same code. This file only
re-exports it, so existing tests and audits keep working.
"""

from rag.assessment.conversation_engine import *  # noqa: F401,F403
from rag.assessment.conversation_engine import main

if __name__ == "__main__":
    main()
