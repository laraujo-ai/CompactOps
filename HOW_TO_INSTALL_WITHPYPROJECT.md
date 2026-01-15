# Crie um venv
python3 -m venv .venv
source .venv/bin/activate

# Instale em modo editável com as deps de dev
pip install -e ".[dev,gpu]"