"""
outputs/ - Output formatters for pipeline results.
"""

from .json_out import JSONOutputWriter
from .console import ConsoleOutputWriter

__all__ = ["JSONOutputWriter", "ConsoleOutputWriter"]
