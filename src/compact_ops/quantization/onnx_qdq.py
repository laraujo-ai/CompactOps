import onnx
from typing import List
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader
import cv2
import numpy as np
import glob

def quantize_qdq(model_in, model_out, data_reader):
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

