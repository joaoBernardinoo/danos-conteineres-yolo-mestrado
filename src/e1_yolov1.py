"""
E1 · YOLOv1 como linha de base.

Usamos o repositório tanjeffreyz/yolo-v1 (PyTorch) sem alterar os arquivos dele:
    - models.py -> DetectionNet (4 convoluções + 2 camadas totalmente conectadas, como no artigo)
    - loss.py   -> SumSquaredErrorLoss (erro quadrático com λcoord = 5 e λnoobj = 0,5)
O que este arquivo acrescenta (as adaptações descritas no slide 15):
    1. C = 3 classes -> saída 7 x 7 x (2·5 + 3) = 7 x 7 x 13 (C = 1 no modo binário do E3.3).
    2. Leitura das anotações no formato YOLO (o original lê o PASCAL VOC).
    3. Validação a cada época, com parada antecipada, e sem descartar imagens na validação
       (o train.py original usa drop_last=True e augmentation também no conjunto de teste).
    4. Decodificação das previsões + NMS, e exportação no formato comum da avaliação.
Mantemos do original: entrada 448 x 448, ResNet50 pré-treinada no ImageNet no lugar da Darknet
(congelada por padrão), Adam com taxa 1e-4 e a mesma regra de montagem do alvo (célula com
no máximo 2 caixas e 1 classe).
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import batched_nms

from common import CLASSES, ler_lista, ler_rotulos, salvar_csv, salvar_json, selecionar_dispositivo

S, B, TAM = 7, 2, 448
MEDIA, DESVIO = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # normalização do ImageNet


# ----------------------------------------------------------------------------
# Importação do repositório original com a configuração ajustada
# ----------------------------------------------------------------------------
def importar_repo(pasta_repo: str | Path, C: int, batch: int, device=None):
    """Importa models.py e loss.py do repositório original, ajustando o config.py em memória."""
    pasta_repo = str(Path(pasta_repo).resolve())
    if pasta_repo not in sys.path:
        sys.path.insert(0, pasta_repo)
    import config  # config.py do repositório
    config.C, config.S, config.B = C, S, B
    config.IMAGE_SIZE = (TAM, TAM)
    config.BATCH_SIZE = batch  # a perda original divide por config.BATCH_SIZE
    if device is not None and hasattr(config, "DEVICE"):
        config.DEVICE = device
    from loss import SumSquaredErrorLoss
    from models import DetectionNet, Reshape
    return config, DetectionNet, Reshape, SumSquaredErrorLoss


class YOLOv1ResNet(nn.Module):
    """Mesma arquitetura do YOLOv1ResNet do repositório, com duas opções a mais:
    usar ou não os pesos do ImageNet e quanto da ResNet50 descongelar."""

    def __init__(self, DetectionNet, Reshape, pretrained: bool = True, descongelar: str = "nenhum"):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        backbone.avgpool = nn.Identity()
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(Reshape(2048, 14, 14), DetectionNet(2048))
        self.descongelar = descongelar
        for nome, p in self.backbone.named_parameters():
            p.requires_grad = (descongelar == "tudo") or (descongelar == "layer4" and nome.startswith("layer4"))

    def train(self, mode: bool = True):
        # Partes congeladas ficam em modo eval: assim a BatchNorm não altera as estatísticas
        # aprendidas no ImageNet (no original elas mudavam mesmo com a rede congelada).
        super().train(mode)
        if mode and self.descongelar == "nenhum":
            self.backbone.eval()
        elif mode and self.descongelar == "layer4":
            self.backbone.eval()
            self.backbone.layer4.train()
        return self

    def forward(self, x):
        return self.head(self.backbone(x))


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
def montar_alvo(rotulos: np.ndarray, C: int) -> torch.Tensor:
    """Tensor (S, S, C + 5B) com a mesma convenção do data.py original:
    [probabilidades das classes | x, y, w, h, conf da caixa 1 | ... caixa 2], onde x e y são o
    deslocamento do centro em relação ao canto da célula, normalizados pelo tamanho da imagem."""
    alvo = torch.zeros(S, S, C + 5 * B)
    classe_cel, n_cel = {}, {}
    for cls, cx, cy, w, h in rotulos:
        col, lin = min(int(cx * S), S - 1), min(int(cy * S), S - 1)
        cel, cls = (lin, col), int(cls)
        if cel in classe_cel and classe_cel[cel] != cls:
            continue                              # célula já tem outra classe: caixa descartada
        classe_cel[cel] = cls
        alvo[lin, col, :C] = 0
        alvo[lin, col, cls] = 1
        k = n_cel.get(cel, 0)
        if k < B:                                 # no máximo B caixas por célula
            caixa = torch.tensor([cx - col / S, cy - lin / S, w, h, 1.0])
            alvo[lin, col, C + 5 * k:] = caixa.repeat(B - k)
            n_cel[cel] = k + 1
    return alvo


def _aumentar(img: torch.Tensor, r: np.ndarray):
    """Mesmas transformações do original: escala até +20%, deslocamento de até ±10%,
    variação de matiz e saturação; mais espelhamento horizontal."""
    r = r.copy()
    if random.random() < 0.5:
        img = TF.hflip(img)
        r[:, 1] = 1 - r[:, 1]
    s = 1 + 0.2 * random.random()
    tx_px, ty_px = int((0.2 * random.random() - 0.1) * TAM), int((0.2 * random.random() - 0.1) * TAM)
    img = TF.affine(img, angle=0.0, translate=[tx_px, ty_px], scale=s, shear=[0.0, 0.0])
    if len(r):
        tx, ty = tx_px / TAM, ty_px / TAM
        x1 = ((r[:, 1] - r[:, 3] / 2) - 0.5) * s + 0.5 + tx
        x2 = ((r[:, 1] + r[:, 3] / 2) - 0.5) * s + 0.5 + tx
        y1 = ((r[:, 2] - r[:, 4] / 2) - 0.5) * s + 0.5 + ty
        y2 = ((r[:, 2] + r[:, 4] / 2) - 0.5) * s + 0.5 + ty
        area_antes = (x2 - x1) * (y2 - y1)
        x1, x2, y1, y2 = [np.clip(v, 0, 1) for v in (x1, x2, y1, y2)]
        area_depois = (x2 - x1) * (y2 - y1)
        manter = (area_depois > 0.3 * area_antes) & (x2 - x1 > 0.002) & (y2 - y1 > 0.002)
        r = np.stack([r[:, 0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1)[manter]
    img = TF.adjust_hue(img, 0.2 * random.random() - 0.1)
    img = TF.adjust_saturation(img, 0.2 * random.random() + 0.9)
    return img, r.astype(np.float32)


class DatasetYOLO(Dataset):
    def __init__(self, pasta_dados, nomes, C=3, aumentar=False, binario=False):
        self.pasta = Path(pasta_dados)
        self.nomes, self.C, self.aumentar, self.binario = list(nomes), C, aumentar, binario

    def __len__(self):
        return len(self.nomes)

    def __getitem__(self, i):
        nome = self.nomes[i]
        with Image.open(self.pasta / "images" / nome) as im:
            img = TF.to_tensor(im.convert("RGB"))
        img = TF.resize(img, [TAM, TAM], antialias=True)
        r = ler_rotulos(self.pasta / "labels" / (Path(nome).stem + ".txt"))
        if self.binario and len(r):
            r[:, 0] = 0
        if self.aumentar:
            img, r = _aumentar(img, r)
        img = TF.normalize(img, MEDIA, DESVIO)
        return img, montar_alvo(r, self.C), i


def _semente(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# ----------------------------------------------------------------------------
# Treino
# ----------------------------------------------------------------------------
def treinar(pasta_repo, pasta_dados, lista_treino, lista_val, saida, epocas=150, batch=16, lr=1e-4,
            paciencia=20, descongelar="nenhum", pretrained=True, binario=False, workers=0, seed=42,
            device=None, max_lotes=None, aumentar=True):
    """Treina e salva saida/best.pt (menor perda na validação) e saida/historico.csv."""
    _semente(seed)
    device = torch.device(selecionar_dispositivo(device))
    C = 1 if binario else len(CLASSES)
    config, DetectionNet, Reshape, Perda = importar_repo(pasta_repo, C, batch, device=device)
    modelo = YOLOv1ResNet(DetectionNet, Reshape, pretrained, descongelar).to(device)
    perda_fn = Perda()
    treinaveis = [p for p in modelo.parameters() if p.requires_grad]
    print(f"Parâmetros: {sum(p.numel() for p in modelo.parameters())/1e6:.1f} M no total, "
          f"{sum(p.numel() for p in treinaveis)/1e6:.1f} M treináveis | dispositivo: {device}")
    otimizador = torch.optim.Adam(treinaveis, lr=lr)

    ds_tr = DatasetYOLO(pasta_dados, ler_lista(lista_treino), C, aumentar=aumentar, binario=binario)
    ds_val = DatasetYOLO(pasta_dados, ler_lista(lista_val), C, aumentar=False, binario=binario)
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(ds_tr, batch, shuffle=True, drop_last=len(ds_tr) > batch, num_workers=workers,
                       generator=g, pin_memory=device.type == "cuda")
    dl_val = DataLoader(ds_val, batch, shuffle=False, drop_last=False, num_workers=workers)

    saida = Path(saida); saida.mkdir(parents=True, exist_ok=True)
    historico, melhor, sem_melhora = [], float("inf"), 0
    # O checkpoint tem ~1,1 GB (a camada totalmente conectada sozinha tem 205 M de parâmetros).
    # Para não gravar no Drive a cada melhora, guardamos o melhor estado na RAM e gravamos no
    # disco a cada `salvar_a_cada` épocas e no final.
    melhor_estado, melhor_ep, gravado_ep = None, 0, 0
    salvar_a_cada = 10

    def gravar():
        torch.save({"modelo": melhor_estado, "C": C, "binario": binario,
                    "descongelar": descongelar, "epoca": melhor_ep}, saida / "best.pt")

    for ep in range(1, epocas + 1):
        t0 = time.time()
        modelo.train()
        soma, n = 0.0, 0
        for k, (x, y, _) in enumerate(dl_tr):
            if max_lotes and k >= max_lotes:
                break
            x, y = x.to(device), y.to(device)
            perda = perda_fn(modelo(x), y)
            otimizador.zero_grad()
            perda.backward()
            if descongelar != "nenhum":
                torch.nn.utils.clip_grad_norm_(treinaveis, 10.0)
            otimizador.step()
            soma += perda.item() * config.BATCH_SIZE
            n += x.size(0)
        perda_tr = soma / max(n, 1)

        modelo.eval()
        soma, n = 0.0, 0
        with torch.no_grad():
            for k, (x, y, _) in enumerate(dl_val):
                if max_lotes and k >= max_lotes:
                    break
                x, y = x.to(device), y.to(device)
                soma += perda_fn(modelo(x), y).item() * config.BATCH_SIZE
                n += x.size(0)
        perda_val = soma / max(n, 1)

        historico.append({"epoca": ep, "perda_treino": round(perda_tr, 4), "perda_val": round(perda_val, 4),
                          "segundos": round(time.time() - t0, 1)})
        marca = ""
        if perda_val < melhor:
            melhor, sem_melhora, marca, melhor_ep = perda_val, 0, "  <- melhor", ep
            melhor_estado = {k: v.detach().to("cpu", copy=True) for k, v in modelo.state_dict().items()}
        else:
            sem_melhora += 1
        print(f"época {ep:3d} | perda treino {perda_tr:8.3f} | perda val {perda_val:8.3f} | "
              f"{historico[-1]['segundos']:.0f}s{marca}")
        salvar_csv(historico, saida / "historico.csv")
        if ep % salvar_a_cada == 0 and melhor_ep > gravado_ep:
            gravar(); gravado_ep = melhor_ep
        if sem_melhora >= paciencia:
            print(f"Parada antecipada: {paciencia} épocas sem melhorar na validação.")
            break
    if melhor_ep > gravado_ep:
        gravar()
    print(f"Melhor época: {melhor_ep} (perda val {melhor:.3f}) -> {saida/'best.pt'}")
    _grafico_perda(historico, saida / "curva_perda.png")
    return saida / "best.pt"


def _grafico_perda(historico, destino):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ep = [h["epoca"] for h in historico]
    ax.plot(ep, [h["perda_treino"] for h in historico], label="treino")
    ax.plot(ep, [h["perda_val"] for h in historico], label="validação")
    ax.set_xlabel("época"); ax.set_ylabel("perda por imagem"); ax.set_yscale("log")
    ax.set_title("YOLOv1: curva de perda"); ax.legend()
    fig.tight_layout(); fig.savefig(destino, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# Previsão
# ----------------------------------------------------------------------------
def carregar_modelo(pasta_repo, pesos, device=None):
    device = torch.device(selecionar_dispositivo(device))
    ck = torch.load(pesos, map_location="cpu", weights_only=False)
    _, DetectionNet, Reshape, _ = importar_repo(pasta_repo, ck["C"], 1, device=device)
    modelo = YOLOv1ResNet(DetectionNet, Reshape, pretrained=False, descongelar=ck["descongelar"])
    modelo.load_state_dict(ck["modelo"])
    return modelo.to(device).eval(), ck


def decodificar(saida: torch.Tensor, C: int, conf_min=0.001, iou_nms=0.5, max_det=300):
    """Converte a saída (S, S, C+5B) em caixas (x1, y1, x2, y2 normalizados), scores e classes.
    Score de cada classe = confiança da caixa x probabilidade da classe (como no artigo)."""
    lin, col = torch.meshgrid(torch.arange(S), torch.arange(S), indexing="ij")
    p_cls = saida[..., :C].clamp(0, 1)
    caixas, scores = [], []
    for b in range(B):
        x, y, w, h, conf = (saida[..., C + 5 * b + k] for k in range(5))
        cx, cy = col / S + x, lin / S + y
        w, h = w.clamp(min=1e-6), h.clamp(min=1e-6)
        caixas.append(torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).reshape(-1, 4))
        scores.append((conf.clamp(0, 1)[..., None] * p_cls).reshape(-1, C))
    caixas = torch.cat(caixas).clamp(0, 1)                   # (S*S*B, 4)
    scores = torch.cat(scores)                                # (S*S*B, C)
    caixas = caixas[:, None, :].expand(-1, C, -1).reshape(-1, 4)
    classes = torch.arange(C).repeat(scores.shape[0])
    scores = scores.reshape(-1)
    m = scores >= conf_min
    caixas, scores, classes = caixas[m], scores[m], classes[m]
    manter = batched_nms(caixas, scores, classes, iou_nms)[:max_det]
    return caixas[manter], scores[manter], classes[manter]


@torch.no_grad()
def prever(pasta_repo, pasta_dados, lista, pesos, saida_json, conf_min=0.001, iou_nms=0.5,
           max_det=300, batch=8, device=None, nome_modelo="E1_yolov1"):
    """Gera o JSON de previsões no formato comum (ver avaliacao.py)."""
    modelo, ck = carregar_modelo(pasta_repo, pesos, device)
    dev = next(modelo.parameters()).device
    nomes = ler_lista(lista)
    ds = DatasetYOLO(pasta_dados, nomes, ck["C"], aumentar=False, binario=ck["binario"])
    dl = DataLoader(ds, batch, shuffle=False)
    deteccoes = []
    for x, _, idx in dl:
        out = modelo(x.to(dev)).float().cpu()
        for j, i in enumerate(idx.tolist()):
            nome = nomes[i]
            with Image.open(Path(pasta_dados) / "images" / nome) as im:
                W, H = im.size
            cx, sc, cl = decodificar(out[j], ck["C"], conf_min, iou_nms, max_det)
            for (x1, y1, x2, y2), s, c in zip(cx.tolist(), sc.tolist(), cl.tolist()):
                deteccoes.append({"imagem": nome, "classe": int(c),
                                  "bbox": [x1 * W, y1 * H, (x2 - x1) * W, (y2 - y1) * H],
                                  "score": float(s)})
    salvar_json({"modelo": nome_modelo, "binario": ck["binario"], "tamanho_entrada": TAM,
                 "deteccoes": deteccoes}, saida_json)
    print(f"{len(deteccoes)} detecções em {len(nomes)} imagens -> {saida_json}")
    return saida_json


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("treinar")
    t.add_argument("--repo", required=True); t.add_argument("--dados", required=True)
    t.add_argument("--treino", required=True); t.add_argument("--val", required=True)
    t.add_argument("--saida", required=True)
    t.add_argument("--epocas", type=int, default=150); t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--paciencia", type=int, default=20)
    t.add_argument("--descongelar", choices=["nenhum", "layer4", "tudo"], default="nenhum")
    t.add_argument("--sem_pretreino", action="store_true"); t.add_argument("--binario", action="store_true")
    t.add_argument("--workers", type=int, default=2); t.add_argument("--max_lotes", type=int, default=None)
    p = sub.add_parser("prever")
    p.add_argument("--repo", required=True); p.add_argument("--dados", required=True)
    p.add_argument("--lista", required=True); p.add_argument("--pesos", required=True)
    p.add_argument("--saida_json", required=True)
    a = ap.parse_args()
    if a.cmd == "treinar":
        treinar(a.repo, a.dados, a.treino, a.val, a.saida, a.epocas, a.batch, a.lr, a.paciencia,
                a.descongelar, not a.sem_pretreino, a.binario, a.workers, max_lotes=a.max_lotes)
    else:
        prever(a.repo, a.dados, a.lista, a.pesos, a.saida_json)
