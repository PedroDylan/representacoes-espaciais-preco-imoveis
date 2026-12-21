"""Compatibilidade entre Colab, Jupyter e execução pela linha de comando."""

import subprocess
import sys


try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)


PACOTES_GRAFOS = ["torch_geometric", "rustworkx", "optuna==3.6.1", "schedulefree", "category_encoders", "osmnx"]


def instalar_dependencias_grafos():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACOTES_GRAFOS], check=True)
