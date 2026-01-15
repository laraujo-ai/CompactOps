import time
import io
import contextlib
from loguru import logger
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType

def quantize_qdq(model_in, model_out, data_reader, verbose: bool = False):
    """Run static QDQ quantization with optional verbosity."""
    if verbose:
        logger.info("Verbose mode enabled for quantization.")
        logger.debug(f"Quantization config: model_in={model_in}, model_out={model_out}, "
                     f"quant_format={QuantFormat.QDQ}, activation_type={QuantType.QUInt8}, "
                     f"weight_type={QuantType.QInt8}, per_channel=True, op_types_to_quantize=['Conv','MatMul','Gemm']")

    start = time.perf_counter()

    # capture any prints from internal libs (redirect stdout/stderr into a buffer)
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            quantize_static(
                model_input=model_in,
                model_output=model_out,
                calibration_data_reader=data_reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=['Conv', 'MatMul', 'Gemm']
            )
    except Exception as exc:
        # always log captured output on exception for debugging
        stdout_val = stdout_buf.getvalue().strip()
        stderr_val = stderr_buf.getvalue().strip()
        if stdout_val:
            logger.debug("Captured stdout during quantize_static:\n" + stdout_val)
        if stderr_val:
            logger.debug("Captured stderr during quantize_static:\n" + stderr_val)
        logger.exception("quantize_static failed")
        raise

    elapsed = time.perf_counter() - start
    logger.info(f"Quantization finished in {elapsed:.2f}s; output saved to {model_out}")

    # show debug dumps of any captured output (only if verbose)
    if verbose:
        stdout_val = stdout_buf.getvalue().strip()
        stderr_val = stderr_buf.getvalue().strip()
        if stdout_val:
            logger.debug("Captured stdout during quantize_static:\n" + stdout_val)
        if stderr_val:
            logger.debug("Captured stderr during quantize_static:\n" + stderr_val)
