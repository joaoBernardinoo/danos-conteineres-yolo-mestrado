"""
E0 · Passo 5: teste do grid 7x7 do YOLOv1.

No YOLOv1, cada objeto pertence à célula da grade S x S onde cai o centro da sua caixa, e cada
célula guarda no máximo B = 2 caixas e UMA classe. Na implementação que usamos no E1
(tanjeffreyz/yolo-v1, data.py) isso é literal ao montar o alvo de treino:
    - se a célula já tem uma classe diferente, a nova caixa é descartada;
    - se a célula já tem B caixas, a próxima é descartada.
Este script aplica exatamente essa regra às anotações (sem treinar nada) e conta quantas caixas
o YOLOv1 não consegue representar. Esse número é um TETO para o recall do YOLOv1: nenhuma
quantidade de treino faz ele detectar essas caixas.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import CLASSES, ler_csv, ler_lista, ler_rotulos, salvar_csv


def aplicar_regra_da_grade(rotulos, S: int = 7, B: int = 2):
    """Devolve uma lista com o destino de cada caixa: 'ok', 'classe_diferente' ou 'excesso'."""
    classe_da_celula, caixas_na_celula, destino = {}, {}, []
    for cls, cx, cy, _, _ in rotulos:
        col = min(int(cx * S), S - 1)
        lin = min(int(cy * S), S - 1)
        cel = (lin, col)
        if cel in classe_da_celula and classe_da_celula[cel] != int(cls):
            destino.append("classe_diferente")
            continue
        classe_da_celula[cel] = int(cls)
        n = caixas_na_celula.get(cel, 0)
        if n >= B:
            destino.append("excesso")
            continue
        caixas_na_celula[cel] = n + 1
        destino.append("ok")
    return destino


def testar(pasta_dados: str | Path, nomes: list[str] | None = None, S: int = 7, B: int = 2,
           saida: str | Path | None = None) -> dict:
    pasta_dados = Path(pasta_dados)
    if nomes is None:
        nomes = [l["imagem"] for l in ler_csv(pasta_dados / "inventario.csv") if int(l["n_caixas"]) > 0]
    tot = {c: 0 for c in CLASSES}
    perdidas = {c: 0 for c in CLASSES}
    motivos = {"classe_diferente": 0, "excesso": 0}
    imgs_com_perda = n_imgs = 0
    for nome in nomes:
        r = ler_rotulos(pasta_dados / "labels" / (Path(nome).stem + ".txt"))
        if not len(r):
            continue
        n_imgs += 1
        destino = aplicar_regra_da_grade(r, S, B)
        if any(d != "ok" for d in destino):
            imgs_com_perda += 1
        for (cls, *_), d in zip(r, destino):
            c = CLASSES[int(cls)]
            tot[c] += 1
            if d != "ok":
                perdidas[c] += 1
                motivos[d] += 1

    n_tot, n_perd = sum(tot.values()), sum(perdidas.values())
    res = {"S": S, "B": B, "imagens": n_imgs, "caixas": n_tot, "caixas_perdidas": n_perd,
           "%_perdidas": round(100 * n_perd / max(n_tot, 1), 1),
           "teto_recall_%": round(100 * (1 - n_perd / max(n_tot, 1)), 1),
           "%_imagens_com_perda": round(100 * imgs_com_perda / max(n_imgs, 1), 1),
           "perdidas_por_classe_diferente": motivos["classe_diferente"],
           "perdidas_por_excesso": motivos["excesso"]}
    for c in CLASSES:
        res[f"%_perdidas_{c}"] = round(100 * perdidas[c] / max(tot[c], 1), 1)
    print(f"Grade {S}x{S}, B={B}: {n_perd} de {n_tot} caixas ({res['%_perdidas']}%) não podem ser "
          f"representadas pelo YOLOv1 -> teto de recall de {res['teto_recall_%']}%.")
    print("Por classe: " + ", ".join(f"{c} {res[f'%_perdidas_{c}']}%" for c in CLASSES)
          + f" | motivos: {motivos['classe_diferente']} por classe diferente na célula, "
            f"{motivos['excesso']} por mais de {B} caixas na célula.")
    if saida:
        salvar_csv([res], saida)
    return res


def testar_completo(pasta_dados: str | Path, nomes: list[str] | None = None, S: int = 7,
                    saida: str | Path | None = None, n_perm: int = 50, seed: int = 42) -> list[dict]:
    """Roda o teste do grid para B=1 (canônico Redmon et al., 2016) e B=2 (implementação E1),
    além de verificar sensibilidade à ordem das linhas nos .txt via permutações aleatórias."""
    import numpy as np
    pasta_dados = Path(pasta_dados)
    if nomes is None:
        nomes = [l["imagem"] for l in ler_csv(pasta_dados / "inventario.csv") if int(l["n_caixas"]) > 0]
    resultados = []
    for B in (1, 2):
        res = testar(pasta_dados, nomes, S=S, B=B)
        res["modo"] = f"arquivo_B{B}"
        # média sob permutações aleatórias (elimina viés de ordenação por classe no .txt)
        rng = np.random.default_rng(seed)
        perdas_perm = {c: [] for c in CLASSES}
        perdas_tot_perm = []
        for _ in range(n_perm):
            tot_p, perd_p = {c: 0 for c in CLASSES}, {c: 0 for c in CLASSES}
            for nome in nomes:
                r = ler_rotulos(pasta_dados / "labels" / (Path(nome).stem + ".txt"))
                if not len(r):
                    continue
                idx = rng.permutation(len(r))
                r_shuf = r[idx]
                dest = aplicar_regra_da_grade(r_shuf, S, B)
                for (cls, *_), d in zip(r_shuf, dest):
                    c = CLASSES[int(cls)]
                    tot_p[c] += 1
                    if d != "ok":
                        perd_p[c] += 1
            perdas_tot_perm.append(100 * sum(perd_p.values()) / max(sum(tot_p.values()), 1))
            for c in CLASSES:
                perdas_perm[c].append(100 * perd_p[c] / max(tot_p[c], 1))
        res["%_perdidas_perm_media"] = round(float(np.mean(perdas_tot_perm)), 1)
        for c in CLASSES:
            res[f"%_perdidas_{c}_perm_media"] = round(float(np.mean(perdas_perm[c])), 1)
        resultados.append(res)
    if saida:
        salvar_csv(resultados, saida)
    return resultados


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--lista", default=None, help="opcional: lista de imagens (ex.: splits/test.txt)")
    ap.add_argument("--S", type=int, default=7)
    ap.add_argument("--B", type=int, default=2)
    a = ap.parse_args()
    nomes = ler_lista(a.lista) if a.lista else None
    testar(a.dados, nomes, a.S, a.B)
