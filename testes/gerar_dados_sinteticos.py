"""
Gera zips falsos com a mesma cara dos do Hugging Face, para testar o código sem baixar o dataset.
Não serve para resultados: as imagens são retângulos coloridos.

    bbox_dmg_mc.zip : train/images, train/labels, valid/images, valid/labels (estilo Roboflow)
    bbox_nodmg.zip  : images/ (sem rótulos)

Inclui duplicatas plantadas para testar o e0_duplicatas.py:
    - uma cópia redimensionada e recomprimida de uma imagem com dano
    - uma cópia espelhada (com rótulos espelhados)
    - uma cópia exata de uma imagem sem dano
"""
import argparse
import io
import random
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps


def imagem_conteiner(rng, W=640, H=480):
    base = rng.choice([(150, 40, 40), (40, 80, 150), (60, 120, 60), (170, 170, 170)])
    arr = np.zeros((H, W, 3), np.uint8) + np.array(base, np.uint8)
    # nervuras verticais e ruído para dar textura
    for x in range(0, W, 24):
        arr[:, x:x + 6] = np.clip(arr[:, x:x + 6].astype(int) - 25, 0, 255)
    ruido = np.random.default_rng(rng.randint(0, 10**6)).integers(-12, 12, arr.shape)
    arr = np.clip(arr.astype(int) + ruido, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def desenhar_danos(img, rng, n):
    W, H = img.size
    d = ImageDraw.Draw(img)
    linhas = []
    for _ in range(n):
        cls = rng.choices([0, 1, 2], weights=[36, 13, 51])[0]
        if cls == 1:      # furo: pequeno e escuro
            w = h = rng.randint(10, 30)
        elif cls == 0:    # amassado: médio
            w, h = rng.randint(40, 140), rng.randint(40, 120)
        else:             # ferrugem: manchas de tamanhos variados
            w, h = rng.randint(20, 160), rng.randint(15, 120)
        x1, y1 = rng.randint(0, W - w - 1), rng.randint(0, H - h - 1)
        x2, y2 = x1 + w, y1 + h
        if cls == 1:
            d.ellipse([x1, y1, x2, y2], fill=(10, 10, 10))
        elif cls == 0:
            d.ellipse([x1, y1, x2, y2], outline=(230, 230, 230), width=4)
        else:
            for _ in range(8):
                rx, ry = rng.randint(x1, x2 - 5), rng.randint(y1, y2 - 5)
                d.ellipse([rx, ry, rx + rng.randint(4, 20), ry + rng.randint(4, 20)], fill=(180, 90, 20))
        linhas.append(f"{cls} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {w/W:.6f} {h/H:.6f}")
    return img.filter(ImageFilter.SMOOTH), linhas


def jpg_bytes(img, q=92):
    b = io.BytesIO()
    img.save(b, "JPEG", quality=q)
    return b.getvalue()


def gerar(saida, n_dano=60, n_sem=50, seed=0):
    rng = random.Random(seed)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(saida / "bbox_dmg_mc.zip", "w") as z:
        guardadas = []
        for i in range(n_dano):
            img, linhas = desenhar_danos(imagem_conteiner(rng), rng, rng.randint(1, 12))
            pasta = "train" if i < int(n_dano * 0.8) else "valid"
            z.writestr(f"{pasta}/images/cont_{i:04d}.jpg", jpg_bytes(img))
            z.writestr(f"{pasta}/labels/cont_{i:04d}.txt", "\n".join(linhas) + "\n")
            guardadas.append((img, linhas))
        # duplicata 1: redimensionada + recomprimida
        img, linhas = guardadas[3]
        z.writestr("valid/images/copia_redim.jpg", jpg_bytes(img.resize((480, 360)), q=60))
        z.writestr("valid/labels/copia_redim.txt", "\n".join(linhas) + "\n")
        # duplicata 2: espelhada
        img, linhas = guardadas[7]
        esp = [f"{l.split()[0]} {1-float(l.split()[1]):.6f} {' '.join(l.split()[2:])}" for l in linhas]
        z.writestr("valid/images/copia_espelhada.jpg", jpg_bytes(ImageOps.mirror(img)))
        z.writestr("valid/labels/copia_espelhada.txt", "\n".join(esp) + "\n")
    with zipfile.ZipFile(saida / "bbox_nodmg.zip", "w") as z:
        primeira = None
        for i in range(n_sem):
            img = imagem_conteiner(rng)
            z.writestr(f"images/ok_{i:04d}.jpg", jpg_bytes(img))
            primeira = primeira or img
        z.writestr("images/ok_copia_exata.jpg", jpg_bytes(primeira))
    print(f"Zips sintéticos em {saida}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", required=True)
    ap.add_argument("--n_dano", type=int, default=60)
    ap.add_argument("--n_sem", type=int, default=50)
    a = ap.parse_args()
    gerar(a.saida, a.n_dano, a.n_sem)
