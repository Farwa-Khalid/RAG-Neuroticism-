"""
Make the engine's messages visible to the offline tests.

The conversation engine sends notices and questions through logging
(say() and ask() in conversation_engine.py), not print(). The offline
tests capture stdout to check those messages, so this handler writes
each log line to whatever sys.stdout is at that moment, including a
contextlib.redirect_stdout() buffer.
"""

import logging
import sys


class _CurrentStdout(logging.Handler):

    def emit(self, record):
        print(self.format(record), file=sys.stdout)


def show_engine_messages():
    """Send the engine's log lines to the current stdout (once)."""

    engine_logger = logging.getLogger("rag.assessment.conversation_engine")

    if any(isinstance(h, _CurrentStdout) for h in engine_logger.handlers):
        return

    handler = _CurrentStdout()
    handler.setFormatter(logging.Formatter("%(message)s"))
    engine_logger.addHandler(handler)
    engine_logger.setLevel(logging.INFO)
