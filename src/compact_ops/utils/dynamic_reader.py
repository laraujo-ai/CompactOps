import importlib.util
import sys
from pathlib import Path
from loguru import logger

def load_user_preprocessing_func(file_path: str, func_name: str = "preprocessing"):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de preprocessamento não encontrado: {file_path}")

    spec = importlib.util.spec_from_file_location("user_module", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível ler o arquivo: {file_path}")
        
    user_module = importlib.util.module_from_spec(spec)
    sys.modules["user_module"] = user_module
    spec.loader.exec_module(user_module)

    if not hasattr(user_module, func_name):
        raise AttributeError(f"A função '{func_name}' não foi encontrada em {file_path}. Verifique o contrato.")
        
    logger.success(f"Função de preprocessamento '{func_name}' carregada com sucesso!")
    return getattr(user_module, func_name)