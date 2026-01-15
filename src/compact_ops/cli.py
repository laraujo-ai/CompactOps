import argparse
import sys
from pathlib import Path
from loguru import logger

from compact_ops.utils import load_user_preprocessing_func
from compact_ops.quantization import quantize_qdq, CalibrationDataReader

def optimize_pipeline(args):
    logger.info(f"Initializing optimization pipeline for : {args.input}")
    
    if not Path(args.input).exists():
        logger.error("Model file not found!")
        sys.exit(1)

    logger.info("Executing Calibration and QDQ quantization...")
    
    preprocessing_func = load_user_preprocessing_func(args.exp_file)
    data_reader = CalibrationDataReader(args.calib_dir, preprocessing_func)
    quantize_qdq(args.input, args.output, data_reader)

    logger.success(f"Model saved to: {args.output}")

def main():
    parser = argparse.ArgumentParser(description="CompactOps CLI - Ferramenta de Otimização de Modelos")
    
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")

    parser_opt = subparsers.add_parser("optimize", help="Roda a pipeline de quantização para TensorRT")
    parser_opt.add_argument("-i", "--input", required=True, help="Caminho do modelo ONNX (FP32)")
    parser_opt.add_argument("-o", "--output", required=True, help="Caminho de saída para o ONNX Quantizado")
    parser_opt.add_argument("--calib-dir", required=True, help="Pasta com imagens para calibração")
    parser_opt.add_argument("--target", choices=["orin", "xavier", "desktop"], default="orin", help="Target de hardware")
    parser_opt.add_argument("--exp_file", required=True, help="A path to a file that holds your preprocessing function for the model")
    
    args = parser.parse_args()

    if args.command == "optimize":
        optimize_pipeline(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()