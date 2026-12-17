"""
Teste local do E1 sem GPU (a máquina de teste não tem memória para treinar os 279 M de parâmetros).
1) forward + perda com a arquitetura REAL (DetectionNet original), sem backward;
2) laço de treino/salvamento/previsão com uma DetectionNet reduzida (só para o teste);
3) decodificação: um "modelo perfeito" (saída = alvo) precisa devolver as caixas originais.
Uso: python teste_e1_local.py <repo yolo-v1> <pasta dados> <pasta splits> <pasta saída>
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import e1_yolov1 as e1  # noqa: E402
from common import ler_lista, ler_rotulos  # noqa: E402

repo, dados, splits, saida = (Path(a) for a in sys.argv[1:5])

# 1) arquitetura real
config, DetectionNet, Reshape, Perda = e1.importar_repo(repo, 3, 2)
m = e1.YOLOv1ResNet(DetectionNet, Reshape, pretrained=False).eval()
ds = e1.DatasetYOLO(dados, ler_lista(splits / "train.txt")[:2], 3, aumentar=True)
x = torch.stack([ds[0][0], ds[1][0]]); y = torch.stack([ds[0][1], ds[1][1]])
with torch.no_grad():
    out = m(x)
perda = Perda()(out, y)
print("1) saída real:", tuple(out.shape), "| perda:", round(perda.item(), 2),
      "| parâmetros:", round(sum(p.numel() for p in m.parameters()) / 1e6, 1), "M")
assert out.shape == (2, 7, 7, 13) and torch.isfinite(perda)
del m, out

# 2) laço de treino com cabeça reduzida
import models  # noqa: E402  (models.py do repositório, já no sys.path)


class DetectionNetPequena(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        prof = 5 * config.B + config.C
        self.model = nn.Sequential(nn.Conv2d(in_channels, 32, 3, 2, 1), nn.LeakyReLU(0.1), nn.Flatten(),
                                   nn.Linear(7 * 7 * 32, 256), nn.LeakyReLU(0.1),
                                   nn.Linear(256, config.S * config.S * prof))

    def forward(self, x):
        return torch.reshape(self.model(x), (-1, config.S, config.S, 5 * config.B + config.C))


models.DetectionNet = DetectionNetPequena
pesos = e1.treinar(repo, dados, splits / "train.txt", splits / "val.txt", saida / "E1_teste", epocas=3,
                   batch=4, workers=0, pretrained=False, max_lotes=3, paciencia=5)
e1.prever(repo, dados, splits / "test.txt", pesos, saida / "previsoes" / "E1_teste_test.json", batch=4)
e1.prever(repo, dados, splits / "val.txt", pesos, saida / "previsoes" / "E1_teste_val.json", batch=4)
print("2) treino + previsão ok")

# 3) decodificação de uma saída "perfeita"
nome = next(n for n in ler_lista(splits / "train.txt") if len(ler_rotulos(dados / "labels" / (Path(n).stem + ".txt"))) > 3)
r = ler_rotulos(dados / "labels" / (Path(nome).stem + ".txt"))
alvo = e1.montar_alvo(r, 3)
cx, sc, cl = e1.decodificar(alvo, 3, conf_min=0.5)
gt = np.stack([r[:, 1] - r[:, 3] / 2, r[:, 2] - r[:, 4] / 2, r[:, 1] + r[:, 3] / 2, r[:, 2] + r[:, 4] / 2], 1)
dist = np.abs(cx.numpy()[:, None, :] - gt[None]).max(-1).min(1)
print(f"3) {len(cx)} caixas decodificadas de {len(r)} anotadas; maior erro de coordenada: {dist.max():.2e}")
assert dist.max() < 1e-4
print("TODOS OS TESTES DO E1 PASSARAM")
