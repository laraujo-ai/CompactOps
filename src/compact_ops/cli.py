import argparse
import sys

from compact_ops.pipelines import PIPELINE_REGISTRY


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure the main argument parser.

    Returns:
        Configured ArgumentParser with all registered subcommands.
    """
    parser = argparse.ArgumentParser(
        prog="compactops",
        description="CompactOps CLI - ONNX Model Optimizer and Quantizer",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        title="commands",
        description="Available optimization commands",
        required=True,
    )

    for command_name, pipeline in PIPELINE_REGISTRY.items():
        subparser = subparsers.add_parser(
            command_name,
            help=pipeline.help_text,
        )
        pipeline.configure_arguments(subparser)

    return parser


def main() -> None:
    """Main entry point for the CompactOps CLI.

    Parses command-line arguments and dispatches to the appropriate
    pipeline based on the selected command.
    """
    parser = create_argument_parser()
    args = parser.parse_args()

    pipeline = PIPELINE_REGISTRY.get(args.command)
    if pipeline is None:
        parser.print_help()
        sys.exit(1)

    pipeline.execute(args)


if __name__ == "__main__":
    main()
