"""
E0 · Passo 2: encontrar e remover imagens duplicadas.

Por quê: o dataset junta vários repositórios do Roboflow. Se a mesma foto cair no treino e no
teste, o modelo é avaliado numa imagem que já viu e o resultado fica inflado (vazamento de dados).

Como: hash perceptual (pHash). Cada imagem vira uma "impressão digital" de 64 bits que quase não
muda com redimensionamento, recompressão ou ajuste de brilho. Comparamos todas as imagens entre si
pela distância de Hamming (nº de bits diferentes):
    0 bits      -> mesma imagem
    poucos bits -> quase certamente a mesma foto (redimensionada/recomprimida)
    ~32 bits    -> imagens sem relação (o que se espera por acaso)
O pHash não reconhece foto espelhada, então também comparamos cada imagem com o espelho das outras.

Os pares suspeitos são agrupados (se A~B e B~C, então {A, B, C} é um grupo). De cada grupo fica
uma imagem e as outras vão para removidas.txt. Antes de seguir, CONFIRA a folha de contato
(duplicatas_amostra.jpg) e edite removidas.txt se algum par não for duplicata de verdade.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from common import ler_csv, salvar_csv, salvar_lista

LIMIAR_PADRAO = 6  # distância de Hamming máxima (de 64 bits) para considerar duplicata


def _hash_bits(img: Image.Image) -> np.ndarray:
    return imagehash.phash(img, hash_size=8).hash.flatten().astype(np.uint8)  # 64 bits


def calcular_hashes(pasta_imagens: Path, nomes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Devolve (hashes, hashes_espelhados), cada um com shape (N, 64) de 0/1."""
    h, he = [], []
    for nome in nomes:
        with Image.open(pasta_imagens / nome) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            h.append(_hash_bits(im))
            he.append(_hash_bits(ImageOps.mirror(im)))
    return np.array(h), np.array(he)


def _distancias(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matriz (N, N) de distâncias de Hamming entre as linhas de a e de b."""
    a = a.astype(np.int16)
    b = b.astype(np.int16)
    # nº de bits diferentes = sum(a) + sum(b) - 2 * (a · b) para vetores 0/1
    return a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (a @ b.T)


class _UniaoBusca:
    def __init__(self, n):
        self.pai = list(range(n))

    def achar(self, i):
        while self.pai[i] != i:
            self.pai[i] = self.pai[self.pai[i]]
            i = self.pai[i]
        return i

    def unir(self, i, j):
        self.pai[self.achar(i)] = self.achar(j)


def encontrar_duplicatas(pasta_dados: str | Path, limiar: int = LIMIAR_PADRAO,
                         saida: str | Path | None = None) -> dict:
    pasta_dados = Path(pasta_dados)
    saida = Path(saida) if saida else pasta_dados / "duplicatas"
    saida.mkdir(parents=True, exist_ok=True)
    inv = ler_csv(pasta_dados / "inventario.csv")
    nomes = [l["imagem"] for l in inv]
    info = {l["imagem"]: l for l in inv}

    print(f"Calculando pHash de {len(nomes)} imagens...")
    h, he = calcular_hashes(pasta_dados / "images", nomes)
    d_normal = _distancias(h, h)
    d_espelho = _distancias(h, he)
    d = np.minimum(d_normal, d_espelho)
    np.fill_diagonal(d, 99)

    # pares i<j abaixo do limiar
    ii, jj = np.where(np.triu(d <= limiar, k=1))
    pares = []
    uf = _UniaoBusca(len(nomes))
    for i, j in zip(ii, jj):
        espelhada = d_espelho[i, j] < d_normal[i, j]
        pares.append({"imagem_a": nomes[i], "imagem_b": nomes[j], "distancia": int(d[i, j]),
                      "espelhada": bool(espelhada),
                      "subconjuntos": f"{info[nomes[i]]['subconjunto']}|{info[nomes[j]]['subconjunto']}"})
        uf.unir(i, j)
    pares.sort(key=lambda p: p["distancia"])

    # grupos e escolha de quem fica
    grupos: dict[int, list[int]] = {}
    for i, j in zip(ii, jj):
        for k in (i, j):
            grupos.setdefault(uf.achar(k), [])
    for k in range(len(nomes)):
        r = uf.achar(k)
        if r in grupos:
            grupos[r].append(k)

    def prioridade(k):
        l = info[nomes[k]]
        # 1) imagem com dano antes de sem dano (se a mesma foto aparece nos dois, é conflito
        #    de rótulo: ficamos com a anotada); 2) mais caixas; 3) maior resolução; 4) nome
        return (l["subconjunto"] != "bbox_dmg_mc", -int(l["n_caixas"]),
                -int(l["largura"]) * int(l["altura"]), nomes[k])

    linhas_grupos, removidas, conflitos = [], [], 0
    for gid, membros in enumerate(grupos.values()):
        membros = sorted(set(membros), key=prioridade)
        fica = membros[0]
        subs = {info[nomes[k]]["subconjunto"] for k in membros}
        if len(subs) > 1:
            conflitos += 1
        caixas = {int(info[nomes[k]]["n_caixas"]) for k in membros if info[nomes[k]]["subconjunto"] == "bbox_dmg_mc"}
        for k in membros:
            linhas_grupos.append({"grupo": gid, "imagem": nomes[k], "fica": k == fica,
                                  "subconjunto": info[nomes[k]]["subconjunto"],
                                  "n_caixas": info[nomes[k]]["n_caixas"],
                                  "rotulos_diferentes": len(caixas) > 1})
            if k != fica:
                removidas.append(nomes[k])

    salvar_csv(pares, saida / "duplicatas_pares.csv")
    salvar_csv(linhas_grupos, saida / "duplicatas_grupos.csv")
    salvar_lista(sorted(removidas), saida / "removidas.txt")
    folha_de_contato(pasta_dados / "images", pares, saida / "duplicatas_amostra.jpg")

    resumo = {"imagens": len(nomes), "pares_suspeitos": len(pares), "grupos": len(grupos),
              "removidas": len(removidas), "grupos_com_e_sem_dano": conflitos, "limiar": limiar}
    print(f"Pares suspeitos: {len(pares)} | grupos: {len(grupos)} | imagens a remover: {len(removidas)}"
          f" | grupos misturando 'com dano' e 'sem dano': {conflitos}")
    print(f"Confira {saida/'duplicatas_amostra.jpg'} e edite {saida/'removidas.txt'} se precisar.")
    return resumo


def folha_de_contato(pasta_imagens: Path, pares: list[dict], destino: Path, max_pares: int = 24,
                     lado: int = 160) -> None:
    """Monta uma imagem com os pares suspeitos lado a lado, para conferência visual."""
    if not pares:
        Image.new("RGB", (400, 60), "white").save(destino)
        return
    # Mostra casos limítrofes (maiores distâncias) + amostra distribuída para auditoria rigorosa
    pares_ord = sorted(pares, key=lambda p: -p["distancia"])
    if len(pares_ord) <= max_pares:
        sel = pares_ord
    else:
        idx = np.linspace(0, len(pares_ord) - 1, max_pares, dtype=int)
        sel = [pares_ord[i] for i in idx]
    folha = Image.new("RGB", (2 * lado + 10, len(sel) * (lado + 22)), "white")
    desenho = ImageDraw.Draw(folha)
    for r, p in enumerate(sel):
        y = r * (lado + 22)
        for c, chave in enumerate(("imagem_a", "imagem_b")):
            with Image.open(pasta_imagens / p[chave]) as im:
                im = ImageOps.contain(im.convert("RGB"), (lado, lado))
                folha.paste(im, (c * (lado + 10), y + 20))
        txt = f"dist={p['distancia']}{' (espelhada)' if p['espelhada'] else ''}"
        desenho.text((2, y + 4), txt, fill="black")
    folha.save(destino, quality=90)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dados", required=True)
    ap.add_argument("--limiar", type=int, default=LIMIAR_PADRAO)
    a = ap.parse_args()
    encontrar_duplicatas(a.dados, a.limiar)
