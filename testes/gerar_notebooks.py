"""Gera os 4 notebooks do Colab a partir das células abaixo (assim o conteúdo fica versionável)."""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

CONFIG = '''# ---- Configuração (igual em todos os notebooks) ----
import os, sys, shutil
from pathlib import Path

NO_COLAB = "google.colab" in sys.modules
if NO_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

# Pasta do projeto no Google Drive. Tudo que importa (dados, splits, pesos, resultados) fica aqui,
# para não se perder quando a sessão do Colab cai.
BASE = Path(os.environ.get("BASE_PROJETO", "/content/drive/MyDrive/danos_conteineres"))
CODIGO = Path(os.environ.get("CODIGO_PROJETO", BASE / "projeto_danos_conteineres"))
sys.path.insert(0, str(CODIGO / "src"))

BRUTO, DADOS, SPLITS = BASE / "bruto", BASE / "dados", BASE / "splits"
RUNS, PREVISOES, RESULTADOS = BASE / "runs", BASE / "previsoes", BASE / "resultados"
for p in (BRUTO, RUNS, PREVISOES, RESULTADOS):
    p.mkdir(parents=True, exist_ok=True)
assert (CODIGO / "src" / "common.py").exists(), f"Não achei o código em {CODIGO}. Veja o README."
print("Projeto em", BASE)'''

COPIA_LOCAL = '''# Ler imagens direto do Drive deixa o treino lento. Copiamos os dados para o disco da sessão.
if NO_COLAB:
    DADOS_LOCAL = Path("/content/dados")
    if not DADOS_LOCAL.exists():
        shutil.copytree(DADOS, DADOS_LOCAL)
else:
    DADOS_LOCAL = DADOS
print(len(list((DADOS_LOCAL / "images").iterdir())), "imagens em", DADOS_LOCAL)'''

GPU = '''import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nenhuma (Ambiente de execução > Alterar o tipo > T4)")'''

INSTALA_V12 = '''# YOLOv12 oficial (sunsmarterjie/yolov12). ATENÇÃO: NÃO rode "pip install -r requirements.txt"
# desse repositório: ele força torch 2.2.2 e um arquivo do flash-attn que não existe no Colab.
# Na T4 o FlashAttention nem é usado (o código só ativa em GPUs Ampere ou mais novas).
if NO_COLAB and not Path("/content/yolov12").exists():
    !git clone -q https://github.com/sunsmarterjie/yolov12 /content/yolov12
    !pip install -q -e /content/yolov12
if NO_COLAB:
    sys.path.insert(0, "/content/yolov12")
import ultralytics
print("ultralytics", ultralytics.__version__, "de", Path(ultralytics.__file__).parent)'''


def nb00():
    return [
        md("# E0 · Preparação e análise dos dados\n\n"
           "Este notebook faz o **E0** do slide 14, na ordem:\n\n"
           "1. **Baixar** os zips do Hugging Face (`Guztavu/container-damage`) e **organizar** numa pasta única.\n"
           "2. **Remover duplicatas** com hash perceptual (o dataset junta vários repositórios do Roboflow).\n"
           "3. **Dividir** em 70/15/15 com seed fixa e estratificação iterativa.\n"
           "4. **Análise exploratória** (classes, danos por imagem, tamanho dos danos).\n"
           "5. **Teste do grid 7×7** do YOLOv1.\n\n"
           "Rode uma vez. Os outros notebooks usam o que este gera no Google Drive."),
        code(CONFIG),
        code('if NO_COLAB:\n    !pip install -q imagehash pycocotools'),
        md("## 1. Baixar e organizar\n\n"
           "O dataset é **restrito**. Antes de rodar:\n"
           "1. Entre em https://huggingface.co/datasets/Guztavu/container-damage logado e aceite as condições.\n"
           "2. Crie um token de leitura em https://huggingface.co/settings/tokens.\n"
           "3. Rode a célula abaixo e cole o token quando pedir."),
        code('''from e0_dados import ZIPS, baixar_do_hugging_face, organizar

if not all((BRUTO / z).exists() for z in ZIPS.values()):
    from huggingface_hub import login
    login()
    baixar_do_hugging_face(BRUTO)

if not (DADOS / "inventario.csv").exists():
    organizar(BRUTO, DADOS)
else:
    print("Dados já organizados em", DADOS)'''),
        md("## 2. Duplicatas\n\n"
           "Cada imagem vira uma \"impressão digital\" de 64 bits (pHash) que quase não muda com "
           "redimensionamento ou recompressão. Pares com até 6 bits de diferença (de 64) são suspeitos. "
           "Também comparamos com o espelho de cada imagem, porque o pHash não reconhece foto espelhada.\n\n"
           "**Confira a folha de contato abaixo.** Se algum par não for duplicata de verdade, apague o nome "
           "correspondente em `dados/duplicatas/removidas.txt` (no Drive) antes de seguir."),
        code('''from e0_duplicatas import encontrar_duplicatas
from IPython.display import Image as Img, display
import pandas as pd

resumo_dup = encontrar_duplicatas(DADOS, limiar=6)
display(pd.read_csv(DADOS / "duplicatas" / "duplicatas_pares.csv").head(20))
display(Img(str(DADOS / "duplicatas" / "duplicatas_amostra.jpg")))'''),
        md("## 3. Split 70/15/15\n\n"
           "- **Seed fixa (42):** qualquer pessoa reproduz os mesmos conjuntos.\n"
           "- **Estratificação iterativa** (Sechidis et al., 2011): começa pela classe mais rara (Hole) e mantém a "
           "proporção de cada classe nos três conjuntos.\n"
           "- **Imagens sem dano:** na validação e no teste entram tantas quanto as imagens com dano (1:1), para medir "
           "alarmes falsos. As outras ficam num banco usado só no E3.2.\n\n"
           "Compartilhe a pasta `splits/` com o Grupo 2: as listas têm só nomes de arquivo."),
        code('''from e0_split import dividir

resumo_split = dividir(DADOS, SPLITS, seed=42, frac_bg_treino=0.10)
pd.DataFrame(resumo_split)'''),
        md("## 4. Análise exploratória"),
        code('''from e0_eda import analisar

eda = analisar(DADOS, BASE / "eda", SPLITS)
display(pd.DataFrame(eda).set_index("conjunto").astype(str).T)
for f in ("eda_classes", "eda_caixas_por_imagem", "eda_tamanho_caixas", "eda_pequenos_640_vs_1024"):
    display(Img(str(BASE / "eda" / f"{f}.png"), width=520))'''),
        md("## 5. Teste do grid 7×7\n\n"
           "Aplica às anotações a mesma regra que o YOLOv1 usa para montar o alvo: cada célula guarda no máximo "
           "**2 caixas** e **1 classe**. O resultado é a porcentagem de danos que o YOLOv1 não consegue representar, "
           "ou seja, um **teto para o recall** dele. É o número do slide 7."),
        code('''from e0_teste_grid import testar
from common import ler_lista

grid_todas = testar(DADOS, ler_lista(SPLITS / "train.txt") + ler_lista(SPLITS / "val.txt") + ler_lista(SPLITS / "test.txt"),
                    saida=RESULTADOS / "teste_grid.csv")
grid_teste = testar(DADOS, ler_lista(SPLITS / "test.txt"))'''),
        md("Pronto. Próximo: `01_E1_yolov1.ipynb`."),
    ]


def nb01():
    return [
        md("# E1 · YOLOv1 (linha de base)\n\n"
           "Implementação em PyTorch [tanjeffreyz/yolo-v1](https://github.com/tanjeffreyz/yolo-v1), usada sem alterar "
           "os arquivos dela. O que adaptamos (em `src/e1_yolov1.py`):\n\n"
           "| Item | Original | Aqui | Por quê |\n|---|---|---|---|\n"
           "| Classes | 20 (PASCAL VOC) | 3 → saída 7×7×13 | nossas classes: Dent, Hole, Rust |\n"
           "| Leitura dos dados | PASCAL VOC | formato YOLO | formato do nosso dataset |\n"
           "| Backbone | ResNet50 do ImageNet, congelada | igual | não há pesos da Darknet em PyTorch e 449 imagens não bastam para treinar do zero |\n"
           "| Entrada | 448×448 | igual | amarrada às camadas totalmente conectadas |\n"
           "| Otimizador | Adam, taxa 1e-4 | igual | |\n"
           "| Batch / épocas | 64 / 135 | 16 / até 150 com parada antecipada | com ~314 imagens, batch 64 daria só 4 passos por época |\n"
           "| Validação | `drop_last` e augmentation no teste | sem descartar imagens, sem augmentation | avaliação correta |\n\n"
           "**Ambiente de execução > Alterar o tipo > GPU T4.**"),
        code(CONFIG),
        code(GPU),
        code(COPIA_LOCAL),
        code('''REPO_V1 = Path("/content/yolo-v1") if NO_COLAB else BASE / "yolo-v1"
if not REPO_V1.exists():
    !git clone -q https://github.com/tanjeffreyz/yolo-v1 {REPO_V1}
!git -C {REPO_V1} log -1 --format="commit usado: %h (%ci)"'''),
        md("## Treino\n\n"
           "Guarda o melhor modelo (menor perda na validação) em `runs/E1_yolov1/best.pt` (~1,1 GB, porque a camada "
           "totalmente conectada sozinha tem 205 milhões de parâmetros). Para se a perda de validação não melhorar "
           "em 20 épocas."),
        code('''from e1_yolov1 import treinar, prever

EXP = "E1_yolov1"
pesos_v1 = treinar(REPO_V1, DADOS_LOCAL, SPLITS / "train.txt", SPLITS / "val.txt", RUNS / EXP,
                   epocas=150, batch=16, lr=1e-4, paciencia=20, descongelar="nenhum")'''),
        code('''from IPython.display import Image as Img, display
display(Img(str(RUNS / EXP / "curva_perda.png"), width=520))'''),
        md("## Previsões na validação e no teste\n\n"
           "Exporta as detecções no formato comum (`previsoes/E1_yolov1_val.json` e `_test.json`). A validação serve "
           "para escolher o limiar de confiança; o teste, para a nota final."),
        code('''for conj in ("val", "test"):
    prever(REPO_V1, DADOS_LOCAL, SPLITS / f"{conj}.txt", RUNS / EXP / "best.pt",
           PREVISOES / f"{EXP}_{conj}.json", nome_modelo=EXP)'''),
        md("### Variação opcional: descongelar a ResNet50\n\n"
           "Com a última parte da ResNet50 (`layer4`) treinando junto, o YOLOv1 fica mais parecido com o ajuste fino do "
           "YOLOv12 (em que todos os pesos treinam). Linha de base mais forte = comparação mais honesta. "
           "Use uma taxa menor para não destruir o pré-treino."),
        code('''RODAR_VARIACAO = False
if RODAR_VARIACAO:
    EXP_B = "E1b_yolov1_layer4"
    treinar(REPO_V1, DADOS_LOCAL, SPLITS / "train.txt", SPLITS / "val.txt", RUNS / EXP_B,
            epocas=150, batch=16, lr=5e-5, paciencia=20, descongelar="layer4")
    for conj in ("val", "test"):
        prever(REPO_V1, DADOS_LOCAL, SPLITS / f"{conj}.txt", RUNS / EXP_B / "best.pt",
               PREVISOES / f"{EXP_B}_{conj}.json", nome_modelo=EXP_B)'''),
        md("Pronto. Próximo: `02_E2_E3_yolov12.ipynb`."),
    ]


def nb02():
    return [
        md("# E2 · YOLOv12 e E3 · ablações\n\n"
           "Repositório oficial [sunsmarterjie/yolov12](https://github.com/sunsmarterjie/yolov12) (base Ultralytics 8.3.63).\n\n"
           "| Experimento | Muda o quê | Pergunta |\n|---|---|---|\n"
           "| **E2_yolov12n** | base: YOLOv12-N, 1024 px, treino só com danos | estado da arte (tamanho N) |\n"
           "| **E2_yolov12s** | tamanho S | estado da arte (tamanho S) |\n"
           "| **E3.1_yolov12n_640** | 640 px | quanto a resolução ajuda nos furos? |\n"
           "| **E3.2_yolov12n_bg10** | +10% de imagens sem dano no treino | reduz alarmes falsos? |\n"
           "| E3.2b_yolov12n_bgall (opcional) | + todas as imagens sem dano | e se forem muitas? |\n"
           "| **E3.3_yolov12n_binario** | dano / sem dano | quanto se ganha simplificando? |\n"
           "| E3.4_yolo11n (opcional) | YOLO11-N no lugar do YOLOv12-N | qual o efeito da atenção? |\n\n"
           "Todos: ajuste fino a partir dos pesos do COCO, 80 épocas, batch 24, seed 42 (configuração de Vasileiadis et al., "
           "FedCSIS 2025). As ablações usam o YOLOv12-N do E2 como base e mudam **um fator por vez**.\n\n"
           "**Ambiente de execução > Alterar o tipo > GPU T4.** Rode **um experimento por vez**; tudo fica salvo no Drive."),
        code(CONFIG),
        code(GPU),
        code(COPIA_LOCAL),
        code(INSTALA_V12),
        code('''import torch
from e2_yolov12 import EXPERIMENTOS, config_experimento, treinar, prever

PESOS = BASE / "pesos"

def rodar(exp, epochs=80, batch=24, **extra):
    """Treina e exporta as previsões (val e teste) no formato comum."""
    try:
        best = treinar(exp, DADOS_LOCAL, SPLITS, RUNS, PESOS, epochs=epochs, batch=batch, **extra)
    except torch.cuda.OutOfMemoryError:
        print("Sem memória na GPU com batch", batch, "-> tentando batch automático (batch=-1)")
        torch.cuda.empty_cache()
        best = treinar(exp, DADOS_LOCAL, SPLITS, RUNS, PESOS, epochs=epochs, batch=-1, **extra)
    imgsz = config_experimento(exp)["imgsz"]
    for conj in ("val", "test"):
        prever(best, DADOS_LOCAL, SPLITS / f"{conj}.txt", PREVISOES / f"{exp}_{conj}.json", imgsz=imgsz, nome_modelo=exp)
    return best

print("Experimentos disponíveis:", list(EXPERIMENTOS))'''),
        md("## E2 · YOLOv12-N e YOLOv12-S"),
        code('rodar("E2_yolov12n")'),
        code('rodar("E2_yolov12s")'),
        md("## E3 · Ablações (base: YOLOv12-N)"),
        code('rodar("E3.1_yolov12n_640")'),
        code('rodar("E3.2_yolov12n_bg10")'),
        code('rodar("E3.3_yolov12n_binario")'),
        md("### Opcionais"),
        code('# rodar("E3.2b_yolov12n_bgall")\n# rodar("E3.4_yolo11n")'),
        md("### Se a sessão cair no meio de um treino\n\n"
           "A Ultralytics salva `last.pt` a cada época. Para continuar de onde parou (troque o nome do experimento):\n\n"
           "```python\n"
           "from ultralytics import YOLO\n"
           "YOLO(RUNS / \"E2_yolov12s\" / \"weights\" / \"last.pt\").train(resume=True)\n"
           "```\n"
           "Depois rode só a parte de previsão: `prever(...)` como dentro de `rodar()`."),
        md("Pronto. Próximo: `03_avaliacao.ipynb`."),
    ]


def nb03():
    return [
        md("# Avaliação comum\n\n"
           "Mesmo script e mesmo conjunto de teste para todos os modelos (`src/avaliacao.py`):\n\n"
           "- **mAP50, mAP50-95 e AP por classe** com a `pycocotools` (ferramenta oficial do COCO).\n"
           "- **Precisão, recall e F1** num limiar de confiança **escolhido na validação** (o que maximiza o F1) e aplicado ao teste.\n"
           "- **Matriz de confusão** com linha/coluna *fundo* (dano perdido / alarme falso).\n"
           "- **Alarmes falsos** nas imagens sem dano do teste.\n"
           "- **Eficiência** na mesma GPU: latência, FPS, parâmetros e FLOPs (`src/benchmark.py`).\n\n"
           "**Ambiente de execução > Alterar o tipo > GPU T4** (para a parte de eficiência)."),
        code(CONFIG),
        code(GPU),
        code(COPIA_LOCAL),
        code('if NO_COLAB:\n    !pip install -q pycocotools'),
        md("## Qualidade da detecção"),
        code('''import pandas as pd
from IPython.display import Image as Img, display
from avaliacao import avaliar, desenhar_exemplos, tabela

experimentos = sorted(p.name[:-len("_test.json")] for p in PREVISOES.glob("*_test.json"))
print("Experimentos com previsões:", experimentos)

linhas = []
for exp in experimentos:
    linhas.append(avaliar(DADOS_LOCAL, SPLITS / "test.txt", PREVISOES / f"{exp}_test.json",
                          SPLITS / "val.txt", PREVISOES / f"{exp}_val.json", saida=RESULTADOS, nome=exp))
qualidade = tabela(linhas, RESULTADOS / "qualidade.csv")
cols = ["experimento", "tarefa", "entrada_px", "mAP50", "mAP50-95", "AP50_Dent", "AP50_Hole", "AP50_Rust",
        "precisao", "recall", "F1", "limiar_conf", "%_sem_dano_com_alarme"]
qualidade[[c for c in cols if c in qualidade.columns]]'''),
        md("### Conferência com a Ultralytics\n\n"
           "Para os YOLOs, o mAP do nosso script deve ficar **próximo** do calculado pela própria Ultralytics nas mesmas "
           "previsões (diferença de décimos de ponto, por causa da interpolação da curva). Se bater, o script está validado."),
        code('''import json
conf = []
for exp in experimentos:
    u = json.load(open(PREVISOES / f"{exp}_test.json")).get("map_ultralytics")
    if u:
        q = qualidade.set_index("experimento").loc[exp]
        conf.append({"experimento": exp, "mAP50 (nosso)": q["mAP50"], "mAP50 (Ultralytics)": u["mAP50"],
                     "mAP50-95 (nosso)": q["mAP50-95"], "mAP50-95 (Ultralytics)": u["mAP50-95"]})
pd.DataFrame(conf)'''),
        md("### Matrizes de confusão e exemplos"),
        code('''for exp in experimentos:
    display(Img(str(RESULTADOS / f"confusao_{exp}.png"), width=380))'''),
        code('''for exp in experimentos:
    limiar = qualidade.set_index("experimento").loc[exp, "limiar_conf"]
    destino = desenhar_exemplos(DADOS_LOCAL, SPLITS / "test.txt", PREVISOES / f"{exp}_test.json", limiar,
                                RESULTADOS / f"exemplos_{exp}.jpg")
    print(exp, "(verde = real, vermelho = previsto)")
    display(Img(str(destino), width=800))'''),
        md("## Eficiência (mesma GPU, batch 1, só a rede)"),
        code(INSTALA_V12),
        code('''from benchmark import avaliar_eficiencia, modelo_ultralytics, modelo_yolov1
from e2_yolov12 import config_experimento

REPO_V1 = Path("/content/yolo-v1") if NO_COLAB else BASE / "yolo-v1"
if not REPO_V1.exists():
    !git clone -q https://github.com/tanjeffreyz/yolo-v1 {REPO_V1}

eficiencia = []
for exp in experimentos:
    if exp.startswith("E1"):
        modelo, tam = modelo_yolov1(REPO_V1, RUNS / exp / "best.pt")
    else:
        modelo, tam = modelo_ultralytics(RUNS / exp / "weights" / "best.pt", config_experimento(exp)["imgsz"])
    eficiencia.append(avaliar_eficiencia(exp, modelo, tam))
    del modelo; torch.cuda.empty_cache()
eficiencia = tabela(eficiencia, RESULTADOS / "eficiencia.csv")
eficiencia'''),
        md("## Tabela final e hipóteses"),
        code('''final = qualidade.merge(eficiencia.drop(columns=["entrada_px"]), on="experimento", how="left")
final.to_csv(RESULTADOS / "tabela_final.csv", index=False)
cols = ["experimento", "entrada_px", "mAP50", "mAP50-95", "AP50_Hole", "recall", "F1",
        "%_sem_dano_com_alarme", "parametros_M", "GFLOPs", "latencia_ms", "FPS"]
final[[c for c in cols if c in final.columns]]'''),
        code('''q = qualidade.set_index("experimento")
def v(exp, col):
    if exp not in q.index or col not in q.columns:
        return None
    x = q.loc[exp, col]
    return round(float(x), 3) if isinstance(x, (int, float)) or hasattr(x, "item") else x

print("H1 · YOLOv12 supera o YOLOv1 (mAP50 e AP50 por classe)")
for col in ("mAP50", "AP50_Dent", "AP50_Hole", "AP50_Rust"):
    print(f"   {col:10s} YOLOv1 = {v('E1_yolov1', col)} | YOLOv12-N = {v('E2_yolov12n', col)} | YOLOv12-S = {v('E2_yolov12s', col)}")
if "E2_yolov12n" in q.index:
    aps = {c: v("E2_yolov12n", f"AP50_{c}") for c in ("Dent", "Hole", "Rust")}
    print("H2 · Classe mais difícil no YOLOv12-N:", min(aps, key=aps.get), aps)
print("H3 · AP50 de Hole: 1024 px =", v("E2_yolov12n", "AP50_Hole"), "| 640 px =", v("E3.1_yolov12n_640", "AP50_Hole"))
print("H4 · % de imagens sem dano com alarme: sem =", v("E2_yolov12n", "%_sem_dano_com_alarme"),
      "| com 10% =", v("E3.2_yolov12n_bg10", "%_sem_dano_com_alarme"),
      "| recall sem =", v("E2_yolov12n", "recall"), "| com 10% =", v("E3.2_yolov12n_bg10", "recall"))
print("Referência: Vasileiadis et al. (outro dataset) mAP50 ≈ 0,69 multiclasse e 0,79 binário.")'''),
        md("Tudo fica salvo em `resultados/` no Drive: `tabela_final.csv`, matrizes de confusão, curvas de F1 e exemplos."),
    ]


for nome, celulas in [("00_E0_preparacao_dos_dados", nb00()), ("01_E1_yolov1", nb01()),
                      ("02_E2_E3_yolov12", nb02()), ("03_avaliacao", nb03())]:
    nb = nbf.v4.new_notebook()
    nb.cells = celulas
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}, "accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"}}
    destino = RAIZ / "notebooks" / f"{nome}.ipynb"
    destino.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, destino)
    print("ok", destino)
