"""
E0 · Passo 3: dividir em treino (70%), validação (15%) e teste (15%).

Decisões e porquês:
- Seed fixa (padrão 42): o sorteio sai sempre igual, então qualquer pessoa (e o Grupo 2)
  reproduz exatamente os mesmos conjuntos.
- Estratificação iterativa (Sechidis, Tsoumakas e Vlahavas, ECML PKDD 2011): cada imagem tem
  várias classes ao mesmo tempo, então não dá para estratificar por "a classe da imagem".
  O algoritmo distribui primeiro as imagens da classe mais rara (Hole) e vai preenchendo cada
  conjunto de acordo com o quanto ainda falta de cada classe nele.
- Imagens sem dano: na validação e no teste entra o mesmo número de imagens sem dano que de
  imagens com dano (1:1), para medir falsos positivos. As demais formam um "banco" que só é usado
  no treino da ablação E3.2.
- Duplicatas (removidas.txt) são excluídas antes de dividir.

Saídas (em splits/), com NOMES de arquivo, para poderem ser compartilhadas com o Grupo 2:
    train.txt          treino base (só imagens com dano)              -> E1, E2, E3.1, E3.3, E3.4
    train_bg10.txt     treino + imagens sem dano (10% do total)       -> E3.2
    train_bgall.txt    treino + todo o banco de imagens sem dano      -> E3.2 (variação opcional)
    val.txt, test.txt  com dano + sem dano (1:1)
    resumo_split.csv   contagem de imagens e caixas por classe em cada conjunto
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from common import CLASSES, ler_csv, ler_lista, salvar_csv, salvar_lista

PROPORCOES = (0.70, 0.15, 0.15)
NOMES_CONJ = ("train", "val", "test")


def estratificacao_iterativa(Y: np.ndarray, proporcoes=PROPORCOES, seed: int = 42) -> np.ndarray:
    """Algoritmo de Sechidis et al. (2011) para dados multirrótulo.

    Y: matriz (n_amostras, n_classes) com 1 se a imagem tem pelo menos uma caixa da classe.
    Devolve um vetor com o índice do conjunto (0, 1, 2) de cada amostra.
    """
    rng = random.Random(seed)
    n, k = Y.shape
    proporcoes = np.asarray(proporcoes, dtype=float)
    falta_total = proporcoes * n                       # quantas amostras cada conjunto ainda quer
    falta_classe = np.outer(proporcoes, Y.sum(0))      # (conjuntos, classes)
    destino = -np.ones(n, dtype=int)
    restantes = set(range(n))

    while True:
        com_rotulo = [i for i in restantes if Y[i].any()]
        if not com_rotulo:
            break
        # classe com MENOS exemplos restantes (a mais rara primeiro)
        contagem = Y[com_rotulo].sum(0).astype(float)
        contagem[contagem == 0] = np.inf
        c = int(np.argmin(contagem))
        amostras = [i for i in com_rotulo if Y[i, c]]
        rng.shuffle(amostras)
        for i in amostras:
            # conjunto que mais precisa dessa classe; empate -> o que mais precisa no total;
            # empate -> sorteio
            melhor = falta_classe[:, c]
            cand = np.flatnonzero(melhor == melhor.max())
            if len(cand) > 1:
                tot = falta_total[cand]
                cand = cand[tot == tot.max()]
            s = int(rng.choice(list(cand)))
            destino[i] = s
            restantes.discard(i)
            falta_classe[s] -= Y[i]
            falta_total[s] -= 1

    for i in sorted(restantes):  # amostras sem nenhuma classe (não deve acontecer aqui)
        s = int(np.argmax(falta_total))
        destino[i] = s
        falta_total[s] -= 1
    return destino


def dividir(pasta_dados: str | Path, saida: str | Path | None = None, seed: int = 42,
            frac_bg_treino: float = 0.10, removidas: str | Path | None = None) -> list[dict]:
    pasta_dados = Path(pasta_dados)
    saida = Path(saida) if saida else pasta_dados.parent / "splits"
    removidas = Path(removidas) if removidas else pasta_dados / "duplicatas" / "removidas.txt"
    excluir = set(ler_lista(removidas)) if removidas.exists() and removidas.stat().st_size else set()

    inv = [l for l in ler_csv(pasta_dados / "inventario.csv") if l["imagem"] not in excluir]
    com_dano = sorted([l for l in inv if int(l["n_caixas"]) > 0], key=lambda l: l["imagem"])
    sem_dano = sorted([l for l in inv if int(l["n_caixas"]) == 0], key=lambda l: l["imagem"])
    print(f"{len(excluir)} duplicatas excluídas | {len(com_dano)} imagens com dano | "
          f"{len(sem_dano)} sem dano")

    # 1) imagens com dano: estratificação iterativa
    Y = np.array([[int(l["n_dent"]) > 0, int(l["n_hole"]) > 0, int(l["n_rust"]) > 0]
                  for l in com_dano], dtype=int)
    destino = estratificacao_iterativa(Y, PROPORCOES, seed)
    conj = {n: [com_dano[i]["imagem"] for i in np.flatnonzero(destino == s)]
            for s, n in enumerate(NOMES_CONJ)}

    # 2) imagens sem dano: 1:1 na validação e no teste; o resto vira o banco do treino
    rng = random.Random(seed)
    bg = sorted(l["imagem"] for l in sem_dano)
    rng.shuffle(bg)
    n_val, n_test = len(conj["val"]), len(conj["test"])
    bg_val, bg_test, bg_banco = bg[:n_val], bg[n_val:n_val + n_test], bg[n_val + n_test:]
    n_bg10 = min(len(bg_banco), round(frac_bg_treino / (1 - frac_bg_treino) * len(conj["train"])))

    listas = {
        "train": sorted(conj["train"]),
        "train_bg10": sorted(conj["train"] + bg_banco[:n_bg10]),
        "train_bgall": sorted(conj["train"] + bg_banco),
        "val": sorted(conj["val"] + bg_val),
        "test": sorted(conj["test"] + bg_test),
        "test_dmg": sorted(conj["test"]),
    }
    assert set(listas["train_bgall"]).isdisjoint(listas["val"]), "Vazamento entre train e val!"
    assert set(listas["train_bgall"]).isdisjoint(listas["test"]), "Vazamento entre train e test!"
    assert set(listas["val"]).isdisjoint(listas["test"]), "Vazamento entre val e test!"
    for nome, itens in listas.items():
        salvar_lista(itens, saida / f"{nome}.txt")

    # 3) resumo para conferir o equilíbrio
    por_nome = {l["imagem"]: l for l in inv}
    total_cls = {c: sum(int(l[f"n_{c.lower()}"]) for l in com_dano) for c in CLASSES}
    resumo = []
    for nome, itens in listas.items():
        ls = [por_nome[i] for i in itens]
        linha = {"conjunto": nome, "imagens": len(ls),
                 "com_dano": sum(int(l["n_caixas"]) > 0 for l in ls),
                 "sem_dano": sum(int(l["n_caixas"]) == 0 for l in ls),
                 "caixas": sum(int(l["n_caixas"]) for l in ls)}
        for c in CLASSES:
            n_c = sum(int(l[f"n_{c.lower()}"]) for l in ls)
            linha[f"caixas_{c}"] = n_c
            linha[f"%_do_total_{c}"] = round(100 * n_c / max(total_cls[c], 1), 1)
        resumo.append(linha)
    salvar_csv(resumo, saida / "resumo_split.csv")
    (saida / "LEIA-ME.txt").write_text(
        f"Split gerado com seed={seed}, proporções {PROPORCOES}, estratificação iterativa.\n"
        f"Duplicatas excluídas: {len(excluir)}. Imagens sem dano em val/test: 1:1 com as imagens com dano.\n"
        f"train_bg10: {n_bg10} imagens sem dano ({frac_bg_treino:.0%} do treino). "
        f"train_bgall: {len(bg_banco)} imagens sem dano.\n")
    for l in resumo:
        print({k: v for k, v in l.items() if not k.startswith("%")})
    print(f"Listas salvas em {saida}")
    return resumo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--saida", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac_bg_treino", type=float, default=0.10)
    a = ap.parse_args()
    dividir(a.dados, a.saida, a.seed, a.frac_bg_treino)
