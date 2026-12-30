"""Executa o experimento: python rodar.py --modo fumaca --sem-grafos
Fase confirmatória do PROTOCOLO.md: python rodar.py --modo completo --fase confirmatorio"""
import argparse

from ic_geoai.pipeline import executar


def main():
    ap = argparse.ArgumentParser(description="Comparação de representações espaciais na previsão de preços de imóveis.")
    ap.add_argument("--modo", choices=["fumaca", "completo"], help="fumaca: teste rápido do fluxo; completo: protocolo inteiro")
    ap.add_argument("--cidade", choices=["demo", "melbourne", "fortaleza"], help="perfil e base de dados")
    ap.add_argument("--sem-grafos", action="store_true", help="pula a seção 9 (as GNNs exigem GPU)")
    ap.add_argument("--fase", choices=["exploratorio", "confirmatorio"],
                    help="confirmatorio: só as GNNs e a referência tabular, com as janelas, as sementes e a análise H1 a H3 do protocolo")
    a = ap.parse_args()
    sobrescritas = {}
    if a.modo:
        sobrescritas["modo"] = a.modo
    if a.cidade:
        sobrescritas["cidade"] = a.cidade
    if a.sem_grafos:
        sobrescritas["rodar_grafos"] = False
    if a.fase:
        sobrescritas["fase"] = a.fase
    executar(sobrescritas)


if __name__ == "__main__":
    main()
