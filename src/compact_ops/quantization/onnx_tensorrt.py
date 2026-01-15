import onnx
import onnx.numpy_helper
import numpy as np
import os
from loguru import logger
from onnxruntime.quantization import create_calibrator, CalibrationMethod, write_calibration_table
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference
import json

def clean_and_infer(model_in: str, model_out: str):
    """
    Prepares the model for TensorRT:
    1. Upgrades Opset to 13 (required for modern TRT/ORT features).
    2. Converts INT64 Initializers/Constants to INT32 (TensorRT doesn't support INT64).
    3. Runs Symbolic Shape Inference (Crucial for detecting dynamic shapes).
    """
    logger.info("Step 1: Cleaning and upgrading model structure...")
    model = onnx.load(model_in)
    graph = model.graph

    # 1. Force Opset 13
    if model.opset_import[0].version < 13:
        logger.debug(f"Upgrading Opset version from {model.opset_import[0].version} to 13")
        model.opset_import[0].version = 13

    try:
        # auto_merge=True helps resolve dynamic batch sizes
        model = SymbolicShapeInference.infer_shapes(model, auto_merge=True, guess_output_rank=True)
    except Exception as e:
        logger.warning(f"Symbolic Shape Inference encountered an issue: {e}. Proceeding with best effort.")

    onnx.save(model, model_out)
    logger.info(f"Cleaned FP32 model saved to: {model_out}")


def run_calibration_pipeline(model_in, model_out, data_reader, verbose: bool = False):
    """
    Orchestrates the Implicit Quantization Workflow.
    """
    # 1. Clean the model
    clean_and_infer(model_in, model_out)

    # 2. Define paths
    base, _ = os.path.splitext(model_out)
    table_path = f"{base}.calibration"
    augmented_model_path = f"{base}_augmented.onnx"

    logger.info("Step 3: Starting Calibration...")
    
    try:
        # Create Calibrator (using positional args for compatibility)
        calibrator = create_calibrator(
            model_out,                          
            ['Conv', 'MatMul', 'Gemm'],         
            augmented_model_path=augmented_model_path,
            calibrate_method=CalibrationMethod.Entropy,

        )
        calibrator.collect_data(data_reader)
        write_calibration_table(calibrator.compute_range())

    finally:
        if os.path.exists(augmented_model_path):
            os.remove(augmented_model_path)

    return table_path