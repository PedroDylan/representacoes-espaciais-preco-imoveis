"""Executa o experimento: python rodar.py --modo fumaca --sem-grafos"""
import argparse

from ic_geoai.pipeline import executar


def main():
    ap = argparse.ArgumentParser(description="Comparação de representações espaciais na previsão de preços de imóveis.")
    ap.add_argument("--modo", choices=["fumaca", "completo"], help="fumaca: teste rápido do fluxo; completo: protocolo inteiro")
    ap.add_argument("--cidade", choices=["demo", "melbourne", "fortaleza"], help="perfil e base de dados")
    ap.add_argument("--sem-grafos", action="store_true", help="pula a seção 9 (as GNNs exigem GPU)")
    a = ap.parse_args()
    sobrescritas = {}
    if a.modo:
        sobrescritas["modo"] = a.modo
    if a.cidade:
        sobrescritas["cidade"] = a.cidade
    if a.sem_grafos:
        sobrescritas["rodar_grafos"] = False
    executar(sobrescritas)


if __name__ == "__main__":
    main()
