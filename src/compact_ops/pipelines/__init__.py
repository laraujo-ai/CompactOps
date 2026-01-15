"""Pipeline module for CompactOps CLI commands.

This module provides a registry-based architecture for CLI commands,
enabling clean separation between argument parsing and execution logic.
Each pipeline defines its own argument configuration and execution handler.

Example:
    >>> from compact_ops.pipelines import PIPELINE_REGISTRY
    >>> for name, pipeline in PIPELINE_REGISTRY.items():
    ...     print(f"{name}: {pipeline.help_text}")
"""

from __future__ import annotations

from typing import Dict, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace


class PipelineProtocol(Protocol):
    """Protocol defining the interface for pipeline commands.

    All pipeline implementations must provide these attributes and methods
    to be compatible with the CLI registry system.

    Attributes:
        help_text: Brief description of the command for CLI help output.
    """

    help_text: str

    def configure_arguments(self, parser: "ArgumentParser") -> None:
        """Configure command-specific arguments on the parser.

        Args:
            parser: The argparse subparser to configure with arguments.
        """
        ...

    def execute(self, args: "Namespace") -> None:
        """Execute the pipeline with parsed arguments.

        Args:
            args: Parsed command-line arguments.
        """
        ...


from compact_ops.pipelines.trt_pipeline import TrtPipeline
from compact_ops.pipelines.qdq_pipeline import QdqPipeline


PIPELINE_REGISTRY: Dict[str, PipelineProtocol] = {
    "quantize_trt": TrtPipeline(),
    "quantize_qdq": QdqPipeline(),
}


__all__ = ["PIPELINE_REGISTRY", "PipelineProtocol"]
