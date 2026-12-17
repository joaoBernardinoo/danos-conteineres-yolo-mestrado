"""
E2 · YOLOv12 (estado da arte) e E3 · ablações.

Usamos o repositório oficial dos autores (sunsmarterjie/yolov12), que é construído sobre a
biblioteca Ultralytics (versão 8.3.63). Os autores recomendam o repositório deles em vez da
implementação do YOLOv12 da própria Ultralytics (mais memória e treino menos estável).

Decisões do E2:
    - Ajuste fino a partir dos pesos do COCO (versão "turbo", a padrão do repositório): com 449
      imagens não dá para treinar do zero (os autores treinam no COCO com 600 épocas e batch 256).
    - Tamanhos N e S: cabem na GPU T4 do Colab, decoram menos um dataset pequeno e são os
      indicados para tempo real.
    - Configuração de partida de Vasileiadis et al. (FedCSIS 2025), que aplicaram o YOLOv12 a
      danos em contêineres num porto: 80 épocas, 1024 px, batch 24. Os ajustes de cor que eles
      escolheram (hsv_s = 0,7 e hsv_v = 0,4) já são os padrões da Ultralytics.
E3 (sempre com o YOLOv12-N do E2 como base, mudando UM fator por vez):
    E3.1  resolução 640 em vez de 1024
    E3.2  treino com imagens sem dano (10% do treino; variação opcional com todas)
    E3.3  tarefa binária: dano / sem dano (single_cls=True)
    E3.4  YOLO11-N, antecessor majoritariamente convolucional, no mesmo setup (opcional)
"""
from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np

from common import CLASSES, ler_lista, salvar_json, salvar_lista, selecionar_dispositivo

# Compatibilidade: a Ultralytics 8.3.63 (usada pelo YOLOv12 oficial) chama np.trapz, que foi
# removido nas versões recentes do NumPy (2.x). Sem isso, a validação quebra no fim da 1ª época.
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

URL_PESOS = {
    "yolov12n.pt": "https://github.com/sunsmarterjie/yolov12/releases/download/turbo/yolov12n.pt",
    "yolov12s.pt": "https://github.com/sunsmarterjie/yolov12/releases/download/turbo/yolov12s.pt",
}

# Políticas de Data Augmentation (E4) e Otimizações (E5)
AUG_DESLIGADA = dict(
    mosaic=0.0, mixup=0.0, fliplr=0.0, flipud=0.0,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    translate=0.0, scale=0.0, degrees=0.0, erasing=0.0,
    auto_augment=None, close_mosaic=0,
)
AUG_DOMINIO = dict(
    hsv_h=0.005, hsv_s=0.25, hsv_v=0.35,
    scale=0.3, degrees=5.0, translate=0.1,
    fliplr=0.5, flipud=0.0, erasing=0.0,
    mosaic=1.0, close_mosaic=20,
)

# Cada experimento muda só o que está escrito; o resto vem de PADRAO.
PADRAO = dict(pesos="yolov12n.pt", imgsz=1024, treino="train", single_cls=False, train_kwargs={})
EXPERIMENTOS = {
    "E2_yolov12n":                  dict(),
    "E2_yolov12s":                  dict(pesos="yolov12s.pt"),
    "E3.1_yolov12n_640":            dict(imgsz=640),
    "E3.2_yolov12n_bg10":           dict(treino="train_bg10"),
    "E3.2b_yolov12n_bgall":         dict(treino="train_bgall"),   # opcional
    "E3.3_yolov12n_binario":        dict(single_cls=True),
    "E3.4_yolo11n":                 dict(pesos="yolo11n.pt"),     # controle CNN
    # E4 · Ablação controlada de Data Augmentation ("Data Augmentation ajuda?")
    "E4.0_yolov12n_noaug":          dict(train_kwargs=AUG_DESLIGADA),
    "E4.1_yolov12n_domaug":         dict(train_kwargs=AUG_DOMINIO),
    "E4.2_yolov12n_domaug_mixup":   dict(train_kwargs=AUG_DOMINIO | dict(mixup=0.15)),
    # E5 · Otimizações de treino (otimizador + cosine LR sobre melhor aug)
    "E5.1a_yolov12n_adamw_cos":     dict(train_kwargs=AUG_DOMINIO | dict(optimizer="AdamW", lr0=0.001, weight_decay=0.01, cos_lr=True)),
    "E5.1b_yolov12n_sgd_cos":       dict(train_kwargs=AUG_DOMINIO | dict(optimizer="SGD", lr0=0.01, momentum=0.937, cos_lr=True)),
    "E5.2_yolov12s_opt":            dict(pesos="yolov12s.pt", train_kwargs=AUG_DOMINIO | dict(optimizer="AdamW", lr0=0.001, weight_decay=0.01, cos_lr=True)),
}


def config_experimento(nome: str) -> dict:
    return PADRAO | EXPERIMENTOS[nome]


def baixar_pesos(nome: str, pasta_pesos: str | Path) -> str:
    """Pesos do YOLOv12 vêm da página de releases do repositório oficial. Os do YOLO11 a
    própria Ultralytics baixa sozinha."""
    if nome not in URL_PESOS:
        return nome
    destino = Path(pasta_pesos) / nome
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando {nome} ...")
        urllib.request.urlretrieve(URL_PESOS[nome], destino)
    return str(destino)


def escrever_yaml(pasta_dados, pasta_splits, pasta_trabalho, treino: str = "train") -> Path:
    """As listas do split guardam só os NOMES das imagens (para serem portáveis). Aqui criamos
    listas com caminhos absolutos desta máquina e o .yaml que a Ultralytics lê."""
    pasta_dados, pasta_splits = Path(pasta_dados).resolve(), Path(pasta_splits)
    listas = Path(pasta_trabalho) / "listas"
    for conj in {treino, "val", "test"}:
        nomes = ler_lista(pasta_splits / f"{conj}.txt")
        salvar_lista([pasta_dados / "images" / n for n in nomes], listas / f"{conj}.txt")
    yaml = Path(pasta_trabalho) / f"dados_{treino}.yaml"
    nomes_cls = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    yaml.write_text(f"train: {(listas / f'{treino}.txt').resolve()}\n"
                    f"val: {(listas / 'val.txt').resolve()}\n"
                    f"test: {(listas / 'test.txt').resolve()}\n"
                    f"names:\n{nomes_cls}\n")
    return yaml


def treinar(nome_exp, pasta_dados, pasta_splits, pasta_runs, pasta_pesos, epochs=80, batch=16,
            workers=0, seed=42, device=None, imgsz=None, **extra):
    """Treina um experimento de EXPERIMENTOS e devolve o caminho do best.pt.
    `extra` repassa qualquer argumento do model.train() da Ultralytics (ex.: patience=20)."""
    from ultralytics import YOLO, settings
    settings.update({"sync": False})  # não enviar estatísticas de uso

    dev = selecionar_dispositivo(device)
    cfg = config_experimento(nome_exp)
    if imgsz:  # só para testes rápidos; nos experimentos vale o imgsz de EXPERIMENTOS
        cfg["imgsz"] = imgsz
    yaml = escrever_yaml(pasta_dados, pasta_splits, Path(pasta_runs) / "_dados", cfg["treino"])
    modelo = YOLO(baixar_pesos(cfg["pesos"], pasta_pesos))
    kwargs = dict(cfg.get("train_kwargs", {}))
    kwargs.update(extra)
    # Apple Silicon (MPS): deterministic=True falha em ops de backward e AMP/FP16 pode causar NaN na AAttn
    if dev == "mps":
        kwargs.setdefault("deterministic", False)
        kwargs.setdefault("amp", False)
    else:
        kwargs.setdefault("deterministic", True)
    print(f"[{nome_exp}] device={dev} pesos={cfg['pesos']} imgsz={cfg['imgsz']} treino={cfg['treino']} "
          f"single_cls={cfg['single_cls']} epochs={epochs} batch={batch} extra={kwargs}")
    modelo.train(data=str(yaml), epochs=epochs, imgsz=cfg["imgsz"], batch=batch,
                 single_cls=cfg["single_cls"], seed=seed, workers=workers,
                 project=str(Path(pasta_runs).resolve()), name=nome_exp, exist_ok=True,
                 device=dev, plots=True, **kwargs)
    return Path(pasta_runs) / nome_exp / "weights" / "best.pt"


def prever(pesos, pasta_dados, lista, saida_json, imgsz=1024, conf=0.001, iou=0.7, max_det=300,
           device=None, nome_modelo=None, lote=16, augment=False):
    """Gera o JSON de previsões no formato comum (ver avaliacao.py).

    Usamos a PRÓPRIA rotina de validação da Ultralytics (model.val com save_json=True) em vez do
    model.predict, porque a validação usa NMS "multirrótulo": uma caixa pode sair para mais de uma
    classe, cada uma com seu score. É assim que a Ultralytics (e o artigo do YOLOv12) calcula o mAP,
    e é como o nosso YOLOv1 também exporta (cada caixa x cada classe). Parâmetros iguais aos da
    validação: conf=0,001 (o mAP precisa da curva inteira; o limiar "de uso" é escolhido depois, na
    validação), iou=0,7 e max_det=300.
    Devolve o mAP calculado pela Ultralytics nessas mesmas imagens, para conferência."""
    import json
    import shutil

    from ultralytics import YOLO

    dev = selecionar_dispositivo(device)
    modelo = YOLO(str(pesos))
    binario = eh_binario(modelo)
    nomes = ler_lista(lista)
    tmp = (Path(saida_json).parent / "_tmp" / Path(saida_json).stem).resolve()
    salvar_lista([Path(pasta_dados).resolve() / "images" / n for n in nomes], tmp / "lista.txt")
    nomes_cls = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (tmp / "dados.yaml").write_text(f"train: {tmp/'lista.txt'}\nval: {tmp/'lista.txt'}\nnames:\n{nomes_cls}\n")
    m = modelo.val(data=str(tmp / "dados.yaml"), split="val", imgsz=imgsz, conf=conf, iou=iou,
                   max_det=max_det, batch=lote, device=dev, single_cls=binario, save_json=True,
                   plots=False, verbose=False, project=str(tmp), name="val", exist_ok=True,
                   augment=augment, half=False)
    arq = Path(m.save_dir) / "predictions.json"
    brutas = json.loads(arq.read_text()) if arq.exists() else []
    por_stem = {Path(n).stem: n for n in nomes}
    deteccoes = [{"imagem": por_stem[str(p["image_id"])],
                  "classe": 0 if binario else int(p["category_id"]) - 1,
                  "bbox": p["bbox"], "score": float(p["score"])} for p in brutas]
    conferencia = {"mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)}
    salvar_json({"modelo": nome_modelo or Path(pesos).parent.parent.name, "binario": binario,
                 "tamanho_entrada": imgsz, "iou_nms": iou, "augment": augment,
                 "map_ultralytics": conferencia, "deteccoes": deteccoes},
                saida_json)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{len(deteccoes)} detecções em {len(nomes)} imagens -> {saida_json} | "
          f"mAP pela Ultralytics: {conferencia}")
    return conferencia


def eh_binario(modelo) -> bool:
    """Na Ultralytics 8.3.63, treinar com single_cls=True NÃO muda o nº de saídas do modelo
    (continua com 3 classes); a opção fica guardada nos argumentos do checkpoint."""
    return bool(modelo.overrides.get("single_cls")) or len(modelo.names) == 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experimento", choices=list(EXPERIMENTOS))
    ap.add_argument("--dados", required=True); ap.add_argument("--splits", required=True)
    ap.add_argument("--runs", required=True); ap.add_argument("--pesos", required=True)
    ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    best = treinar(a.experimento, a.dados, a.splits, a.runs, a.pesos, a.epochs, a.batch)
    imgsz = config_experimento(a.experimento)["imgsz"]
    for conj in ("val", "test"):
        prever(best, a.dados, Path(a.splits) / f"{conj}.txt",
               Path(a.runs) / "previsoes" / f"{a.experimento}_{conj}.json", imgsz=imgsz)
