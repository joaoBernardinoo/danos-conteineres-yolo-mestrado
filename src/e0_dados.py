"""
E0 · Passo 1: baixar e organizar o dataset.

O repositório Guztavu/container-damage (Hugging Face) tem três zips na raiz:
    bbox_dmg_mc.zip  -> detecção multiclasse (449 imagens, 2.895 caixas)  <- usamos
    bbox_nodmg.zip   -> contêineres sem dano (791 imagens, rótulos vazios) <- usamos
    mask_dmg_mc.zip  -> segmentação (fora do escopo)

Este script extrai os zips e junta tudo numa estrutura única, que o YOLOv1 e o YOLOv12 entendem:
    dados/images/dmg_<nome>.jpg     dados/labels/dmg_<nome>.txt
    dados/images/nodmg_<nome>.jpg   dados/labels/nodmg_<nome>.txt  (vazio)
e escreve dados/inventario.csv com uma linha por imagem.

Como não sabemos a organização interna dos zips (pode ter pastas train/valid/test do Roboflow),
a busca é recursiva: para cada imagem, o rótulo é procurado em .../labels/<nome>.txt ou
na mesma pasta. A divisão original do Roboflow é ignorada; fazemos a nossa no e0_split.py.
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from common import (IMG_EXTS, PREFIXO_DANO, PREFIXO_SEM_DANO, garantir_pasta, ler_rotulos,
                    salvar_csv, tamanho_imagem)

REPO_HF = "Guztavu/container-damage"
ZIPS = {"bbox_dmg_mc": "bbox_dmg_mc.zip", "bbox_nodmg": "bbox_nodmg.zip"}


def baixar_do_hugging_face(pasta_bruta: str | Path, token: str | None = None) -> list[Path]:
    """Baixa os dois zips. O dataset é restrito: antes, aceite as condições na página do
    dataset (logado) e faça login no Colab com huggingface_hub.login()."""
    from huggingface_hub import hf_hub_download

    pasta_bruta = garantir_pasta(pasta_bruta)
    baixados = []
    for arquivo in ZIPS.values():
        destino = pasta_bruta / arquivo
        if destino.exists():
            print(f"[ok] {arquivo} já existe, pulando download")
        else:
            print(f"[baixando] {arquivo} ...")
            p = hf_hub_download(REPO_HF, arquivo, repo_type="dataset", token=token,
                                local_dir=str(pasta_bruta))
            destino = Path(p)
        baixados.append(destino)
    return baixados


def _extrair(zip_path: Path, destino: Path) -> Path:
    alvo = destino / zip_path.stem
    if alvo.exists() and any(alvo.rglob("*")):
        print(f"[ok] {zip_path.name} já extraído")
        return alvo
    print(f"[extraindo] {zip_path.name}")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(alvo)
    return alvo


def _ignorar(p: Path) -> bool:
    return any(parte.startswith(".") or parte == "__MACOSX" for parte in p.parts)


def encontrar_pares(raiz: Path) -> list[tuple[Path, Path | None]]:
    """Encontra (imagem, rótulo) recursivamente. Rótulo pode ser None (imagem sem .txt)."""
    imagens = sorted(p for p in raiz.rglob("*") if p.suffix.lower() in IMG_EXTS and not _ignorar(p))
    txts = [p for p in raiz.rglob("*.txt") if not _ignorar(p)]
    por_stem: dict[str, list[Path]] = {}
    for t in txts:
        por_stem.setdefault(t.stem, []).append(t)

    pares = []
    for img in imagens:
        candidatos = []
        # 1) estrutura .../images/x.jpg -> .../labels/x.txt
        if "images" in img.parts:
            partes = list(img.parts)
            i = len(partes) - 1 - partes[::-1].index("images")
            partes[i] = "labels"
            candidatos.append(Path(*partes).with_suffix(".txt"))
        # 2) mesma pasta
        candidatos.append(img.with_suffix(".txt"))
        rotulo = next((c for c in candidatos if c.exists()), None)
        # 3) último recurso: único .txt com o mesmo nome em qualquer lugar
        if rotulo is None and len(por_stem.get(img.stem, [])) == 1:
            rotulo = por_stem[img.stem][0]
        pares.append((img, rotulo))
    return pares


def organizar(pasta_bruta: str | Path, pasta_dados: str | Path) -> list[dict]:
    """Extrai os zips e copia tudo para pasta_dados/images e pasta_dados/labels."""
    pasta_bruta, pasta_dados = Path(pasta_bruta), Path(pasta_dados)
    dir_img = garantir_pasta(pasta_dados / "images")
    dir_lbl = garantir_pasta(pasta_dados / "labels")
    dir_ext = garantir_pasta(pasta_bruta / "extraido")

    inventario, usados = [], set()
    for subconjunto, arquivo in ZIPS.items():
        zip_path = pasta_bruta / arquivo
        if not zip_path.exists():
            if subconjunto == "bbox_nodmg":
                print(f"[aviso] {zip_path.name} não encontrado; seguindo apenas com imagens com dano.")
                continue
            raise FileNotFoundError(f"Não encontrei {zip_path}. Rode baixar_do_hugging_face() antes.")
        raiz = _extrair(zip_path, dir_ext)
        prefixo = PREFIXO_DANO if subconjunto == "bbox_dmg_mc" else PREFIXO_SEM_DANO
        pares = encontrar_pares(raiz)
        sem_rotulo = 0
        for img, rotulo in pares:
            nome = f"{prefixo}{img.stem}"
            # evita colisão de nomes (ex.: mesma foto em train/ e valid/ do Roboflow)
            base, k = nome, 1
            while nome in usados:
                nome = f"{base}_{k}"
                k += 1
            usados.add(nome)
            destino_img = dir_img / f"{nome}{img.suffix.lower()}"
            destino_lbl = dir_lbl / f"{nome}.txt"
            if not destino_img.exists():
                shutil.copy2(img, destino_img)
            if subconjunto == "bbox_nodmg":
                destino_lbl.write_text("")            # sem dano = rótulo vazio
            elif rotulo is not None:
                shutil.copy2(rotulo, destino_lbl)
            else:
                destino_lbl.write_text("")
                sem_rotulo += 1
            caixas = ler_rotulos(destino_lbl)
            w, h = tamanho_imagem(destino_img)
            cont = Counter(int(c) for c in caixas[:, 0]) if len(caixas) else Counter()
            inventario.append({
                "imagem": destino_img.name,
                "subconjunto": subconjunto,
                "origem": str(img.relative_to(raiz)),
                "largura": w, "altura": h,
                "n_caixas": len(caixas),
                "n_dent": cont.get(0, 0), "n_hole": cont.get(1, 0), "n_rust": cont.get(2, 0),
            })
        print(f"[{subconjunto}] {len(pares)} imagens organizadas"
              + (f" ({sem_rotulo} sem arquivo de rótulo!)" if sem_rotulo else ""))

    salvar_csv(inventario, pasta_dados / "inventario.csv")
    total_caixas = sum(l["n_caixas"] for l in inventario)
    print(f"Total: {len(inventario)} imagens, {total_caixas} caixas -> {pasta_dados/'inventario.csv'}")
    return inventario


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bruto", required=True, help="pasta com os zips (ou onde baixá-los)")
    ap.add_argument("--dados", required=True, help="pasta de saída organizada")
    ap.add_argument("--baixar", action="store_true", help="baixar do Hugging Face antes")
    a = ap.parse_args()
    if a.baixar:
        baixar_do_hugging_face(a.bruto)
    organizar(a.bruto, a.dados)
