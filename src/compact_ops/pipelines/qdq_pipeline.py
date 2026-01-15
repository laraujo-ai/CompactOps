import sys
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Callable, TYPE_CHECKING

from loguru import logger

from compact_ops.quantization import CalibrationReader, quantize_qdq
from compact_ops.utils import load_user_preprocessing_func

if TYPE_CHECKING:
    from compact_ops.quantization import CalibrationReader as CalibrationReaderType


class QdqPipeline:
    """Pipeline for ONNX QDQ explicit INT8 quantization.

    This pipeline generates a quantized ONNX model with explicit
    QuantizeLinear and DequantizeLinear operators embedded in the graph.
    The output model is suitable for execution on various backends that
    support QDQ format quantization.

    Attributes:
        help_text: Brief description displayed in CLI help output.
    """

    help_text: str = (
        "Generate INT8 quantized model with explicit QDQ operators "
        "(ONNX Runtime Static Quantization)"
    )

    def configure_arguments(self, parser: ArgumentParser) -> None:
        """Configure command-line arguments for the QDQ pipeline.

        Args:
            parser: The argparse subparser to configure with arguments.
        """
        parser.add_argument(
            "-i",
            "--input",
            required=True,
            help="Path to the input ONNX model",
        )
        parser.add_argument(
            "-o",
            "--output",
            required=True,
            help="Output path for the quantized ONNX model",
        )
        parser.add_argument(
            "--calib-dir",
            required=True,
            help="Directory containing calibration images",
        )
        parser.add_argument(
            "--exp_file",
            required=True,
            help="Path to Python file containing preprocessing function",
        )
        parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="Enable verbose logging",
        )

    def execute(self, args: Namespace) -> None:
        """Execute the QDQ quantization pipeline.

        Args:
            args: Parsed command-line arguments containing input, output,
                calib_dir, exp_file, and verbose options.

        Raises:
            SystemExit: If the input model is not found, preprocessing
                function cannot be loaded, or quantization fails.
        """
        logger.info(f"Initializing QDQ quantization pipeline for: {args.input}")

        self._validate_input_model(args.input)
        preprocessing_func = self._load_preprocessing(args.exp_file)
        data_reader = self._create_data_reader(
            args.calib_dir,
            preprocessing_func,
            args.input,
        )
        self._run_quantization(args, data_reader)

    def _validate_input_model(self, model_path: str) -> None:
        """Validate that the input model file exists.

        Args:
            model_path: Path to the ONNX model file.

        Raises:
            SystemExit: If the model file does not exist.
        """
        if not Path(model_path).exists():
            logger.error(f"Input ONNX model not found: {model_path}")
            sys.exit(1)

    def _load_preprocessing(self, exp_file: str) -> Callable:
        """Load the user-defined preprocessing function.

        Args:
            exp_file: Path to Python file containing preprocessing function.

        Returns:
            The loaded preprocessing callable.

        Raises:
            SystemExit: If the preprocessing function cannot be loaded.
        """
        try:
            return load_user_preprocessing_func(exp_file)
        except Exception as error:
            logger.error(f"Failed to load preprocessing function: {error}")
            sys.exit(1)

    def _create_data_reader(
        self,
        calib_dir: str,
        preprocessing_func: Callable,
        model_path: str,
    ) -> "CalibrationReaderType":
        """Create the calibration data reader.

        Args:
            calib_dir: Directory containing calibration images.
            preprocessing_func: Function to preprocess images.
            model_path: Path to the input ONNX model.

        Returns:
            Configured CalibrationReader instance.

        Raises:
            SystemExit: If the data reader cannot be initialized.
        """
        try:
            return CalibrationReader(calib_dir, preprocessing_func, model_path)
        except Exception as error:
            logger.error(f"Failed to initialize CalibrationReader: {error}")
            sys.exit(1)

    def _run_quantization(
        self, args: Namespace, data_reader: "CalibrationReaderType"
    ) -> None:
        """Execute the QDQ quantization and report results.

        Args:
            args: Parsed command-line arguments.
            data_reader: Configured calibration data reader.

        Raises:
            SystemExit: If the quantization fails.
        """
        logger.info("Starting QDQ static quantization")
        try:
            quantize_qdq(
                model_in=args.input,
                model_out=args.output,
                data_reader=data_reader,
                verbose=args.verbose,
            )
            logger.success("Quantization complete!")
            logger.info(f"Quantized model saved to: {args.output}")
        except Exception:
            logger.exception("QDQ quantization pipeline failed")
            sys.exit(1)
