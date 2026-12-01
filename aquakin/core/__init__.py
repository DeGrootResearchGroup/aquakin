"""Core data structures and AST machinery (no Pydantic dependency)."""

from aquakin.core.conditions import SpatialConditions
from aquakin.core.context import CompileContext
from aquakin.core.compiler import compile_model
from aquakin.core.model import CompiledModel

__all__ = ["CompileContext", "CompiledModel", "SpatialConditions", "compile_model"]
