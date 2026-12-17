# HANDOFF — Continuidade do Projeto de Mestrado (Smart Ports / DCC-IC-UFBA)

> **Para o próximo agente:** Leia este arquivo inteiro antes de agir. O usuário migrou de um Mac (Apple M5 MPS) para uma máquina com **GPU NVIDIA RTX 2050 (4 GB VRAM)** para acelerar o treinamento. O objetivo final (`/goal`) é entregar o **resultado completo em nível de Mestrado** (experimentos reais executados, avaliação estatística rigorosa, gráficos 300 dpi, relatório técnico/artigo completo e atualização dos notebooks).

---

## 1. Contexto Acadêmico
- **Disciplina:** Reconhecimento, Classificação e Reconstrução 3D no contexto de Smart Ports — Prof. Antonio L. Apolinário Júnior (DCC/IC/UFBA).
- **Grupo:** Grupo 1 (QA2) — João, Amanda, Felipe, Gabriel.
- **Título:** *Detecção de danos em contêineres: do YOLOv1 ao YOLOv12*.
- **Classes:** `0: Dent` (amassado), `1: Hole` (furo), `2: Rust` (ferrugem).
- **Referências-chave:** Redmon et al. (CVPR 2016 — YOLOv1), Tian, Ye & Doermann (NeurIPS 2025 — YOLOv12), Vasileiadis et al. (FedCSIS 2025 — YOLOv12 em contêineres no porto, referência `mAP50 ≈ 0,685` multiclasse / `0,79` binário), Sechidis et al. (ECML PKDD 2011 — estratificação iterativa).

---

## 2. O que JÁ FOI FEITO (Checkpoint validado)

### 2.1. Etapa E0 — Concluída sobre o dataset real (`bruto/bbox_dmg_mc.zip`)
- **Fonte:** Export `Container Damage - Multiclass Detection (v1i, YOLOv12, CC BY 4.0)` da Roboflow Universe (`531` imagens brutas, `2.882` caixas, sem imagens `nodmg`).
  - *Nota:* Caso o usuário forneça depois o `bbox_nodmg.zip` (791 imagens sem dano do Hugging Face `Guztavu/container-damage`), basta colocar em `bruto/bbox_nodmg.zip`, re-executar E0 e ativar `E3.2_yolov12n_bg10`. Enquanto não houver `bbox_nodmg.zip`, documentar claramente no relatório que E3.2 e FP em `nodmg` ficaram preparados no código, porém não executados por indisponibilidade de `bbox_nodmg`.
- **Deduplicação (`e0_duplicatas.py`):** pHash 64-bit + espelhamento horizontal + `ImageOps.exif_transpose` + Union-Find (`limiar=6`).
  - Resultado: **89 duplicatas removidas** (`531 → 442` imagens únicas, `2.643` caixas — `Dent: 1.032 [39,0%]`, `Hole: 518 [19,6%]`, `Rust: 1.093 [41,4%]`).
- **Split estratificado iterativo 70/15/15 (`seed=42`, já salvo em `splits/`):**
  - `train.txt`: 310 imagens (`1.747` caixas: Dent 703, Hole 312, Rust 732)
  - `val.txt`: 64 imagens (`402` caixas: Dent 173, Hole 91, Rust 138)
  - `test.txt` / `test_dmg.txt`: 68 imagens (`494` caixas: Dent 156, Hole 115, Rust 223)
  - **NÃO regere `splits/`** a menos que `bbox_nodmg.zip` seja adicionado — preserve exatamente os arquivos em `splits/` para reprodutibilidade.
- **EDA (`eda/eda_resumo.csv` e figuras em `eda/`):**
  - Média `5,98` danos/imagem (máx. `72`).
  - Objetos pequenos (`<32×32 px`, critério COCO): **38,6% em 640 px** vs **14,7% em 1024 px** (também calculado para `448 px` do YOLOv1 em `eda/eda_resumo.csv`).
- **Teste do Grid 7×7 do YOLOv1 (`eda/teste_grid_completo.csv` e `eda/teste_grid_test.csv`):**
  - Regra canônica (`B=1`, Redmon et al., 2016): **29,8%** perdidas no dataset completo (teto de recall **70,2%**) e **32,6%** no teste (teto **67,4%**).
  - Implementação (`B=2`, `tanjeffreyz/yolo-v1`): **17,0%** perdidas no dataset completo (teto de recall **83,0%**) e **20,2%** no teste (teto **79,8%**).
  - Preenche oficialmente o `[a preencher]%` do slide 07 da apresentação original.

### 2.2. Pipeline de Código Atualizado (`src/`)
Todo o código já foi revisado e estendido com rigor de Mestrado:
- `src/common.py`: sanitização de rótulos `[0, 1]`, `selecionar_dispositivo()` (`cuda → mps → cpu`) e `sincronizar_dispositivo()`.
- `src/e1_yolov1.py`: suporte a CUDA/MPS/CPU, `config.DEVICE`, gradient clipping (`10.0`) ao descongelar `layer4` (evita NaN na `SumSquaredErrorLoss`).
- `src/e2_yolov12.py`: experimentos E2, E3, E4 (Data Augmentation) e E5 (Otimizações) definidos em `EXPERIMENTOS`; compatibilidade NumPy 2.x (`np.trapz`), PyTorch (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`), `augment` (TTA) e `iou` em `prever()`.
- `src/avaliacao.py`: `mAP50`, `mAP50-95`, `AP50` por classe, `AP50_S/M/L` (COCO), `AP50_tercil_P/M/G` (tercis de área do teste), `AR10/AR300`, `F1_macro`, **calibração de limiar por classe na validação (`F1_macro_limiar_cls`, E5.4)**, **decomposição de erros TIDE** (`Loc`, `Cls`, `Dup`, `Bkg`, `Miss`), **Bootstrap 95% CI (1.000× por imagem)** e **bootstrap pareado (`bootstrap_pareado`)**.
- `src/benchmark.py`: `#Params (M)`, `GFLOPs`, `peso_MB`, latência média/desvio/`p50`/`p95` e `FPS` com sincronização CUDA/MPS.
- `src/graficos.py`: gera figuras 300 dpi (PNG + PDF) com paleta colorblind-safe (Okabe-Ito): comparativo principal com IC 95%, curvas Precision–Recall 1×4, gráfico de ablação ($\Delta\text{mAP}_{50}$ e $\Delta\text{AP}_{50,\text{Hole}}$ com significância `*`), AP por tercil de tamanho, fronteira de Pareto (Latência & GFLOPs), TIDE, matrizes de confusão lado a lado e grade qualitativa curada 4×4.

---

## 3. O que FALTA FAZER (Passo a passo para o próximo agente)

### Passo 1 — Setup do ambiente na RTX 2050 (4 GB VRAM)
1. Rodar `bash setup_linux_mac.sh` (Linux/WSL2) ou `.\setup_windows.ps1` (Windows PowerShell).
   - Isso cria `.venv` com `torch==2.5.1` + CUDA 12.1 (evita bug `weights_only=True` do PyTorch 2.6 na Ultralytics 8.3.63), clona `tanjeffreyz/yolo-v1` e `sunsmarterjie/yolov12`, instala YOLOv12 com `--no-deps -e repos/yolov12` e extrai `bruto/bbox_dmg_mc.zip` → `dados/`.
2. Verificar GPU: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.

### Passo 2 — Rodar a Bateria Experimental (`rodar_experimentos.py`)
O script é **resumível** (pula experimentos com `previsoes/<exp>_val.json` e `_test.json` já prontos) e ajusta `batch` automaticamente para 4 GB VRAM (`batch=4` @ 1024px, `batch=8` @ 640px, `batch=2` no YOLOv12-S; `nbs=64` mantém batch efetivo = 64 via acumulação de gradientes).

Executar em ordem (pode rodar `python rodar_experimentos.py all` ou por bloco):
1. **E1 (Baseline clássico + fine-tuning parcial):**
   - `E1_yolov1` (ResNet50 congelada, 448 px, 100 ep, paciência 20)
   - `E1b_yolov1_layer4` (`descongelar="layer4"`, `lr=5e-5` — isola features congeladas vs limitação do grid 7×7)
2. **E2 (Estado da arte — YOLOv12):**
   - `E2_yolov12n` (baseline 1024 px, 80 ep, aug padrão Ultralytics)
   - `E2_yolov12s` (1024 px, 80 ep)
3. **E3 (Ablações arquiteturais e de tarefa):**
   - `E3.1_yolov12n_640` (resolução 640 vs 1024 px — testa H3 em objetos pequenos / `Hole`)
   - `E3.3_yolov12n_binario` (`single_cls=True` — dano vs sem dano)
   - `E3.4_yolo11n` (`yolo11n.pt`, 1024 px — controle CNN-centric vs atenção do YOLOv12)
4. **E4 (Estudo controlado de Data Augmentation — *"Data Augmentation ajuda?"*):**
   - `E4.0_yolov12n_noaug` (sem augmentation — controle negativo)
   - `E4.1_yolov12n_domaug` (domínio portuário: `hsv_h=0.005, hsv_s=0.25, hsv_v=0.35, scale=0.3, degrees=5.0, erasing=0.0, close_mosaic=20`)
   - `E4.2_yolov12n_domaug_mixup` (`domaug` + `mixup=0.15`)
5. **E5 (Otimizações de treino e inferência):**
   - `E5.1a_yolov12n_adamw_cos` (`AdamW`, `lr0=0.001`, `cos_lr=True` + `domaug`)
   - `E5.1b_yolov12n_sgd_cos` (`SGD`, `lr0=0.01`, `cos_lr=True` + `domaug`)
   - **E5.5 (pós-processamento sem retreino sobre o melhor modelo):** testar `e2_yolov12.prever(..., iou=0.55)` e `augment=True` (TTA) na validação/teste e registrar se há ganho real.

*Atenção RTX 2050 (4 GB VRAM):* Se algum treino 1024 px der `CUDA out of memory`, basta reduzir `batch` em `rodar_experimentos.py` para `2` (ou `1` no `E2_yolov12s`) — o `nbs=64` garante convergência equivalente.

### Passo 3 — Avaliação Unificada, Bootstrap CI, Benchmark e Gráficos
```bash
python rodar_avaliacao_final.py
```
Isso gera em `resultados/`:
- `tabela_final.csv` (todas as métricas + IC 95% + TIDE + F1 limiar global vs por classe)
- `bootstrap_pareado_vs_E2.json` (deltas, IC 95% e p-valores pareados para todas as comparações)
- `eficiencia.csv` (Parâmetros, GFLOPs, peso MB, Latência média/p50/p95, FPS na RTX 2050)
- `figuras/*.png` e `*.pdf` (300 dpi, prontas para relatório/LaTeX e slides).

### Passo 4 — Entrega Final de Mestrado (Escrever o Relatório Técnico/Artigo)
Com os números reais de `resultados/tabela_final.csv`, `bootstrap_pareado_vs_E2.json`, `eficiencia.csv` e `eda/`, redigir o documento final completo em `ENTREGA_FINAL_MESTRADO.md` (e, se o usuário quiser, versão `.tex` SBC/IEEE) contendo:
1. **Resumo / Abstract**
2. **Introdução & Hipóteses (H1–H4 + H5 Data Augmentation + H6 Otimizações)**
3. **Fundamentação Teórica e Trabalhos Relacionados** (YOLOv1 → YOLOv12 Area Attention/R-ELAN + Vasileiadis et al., FedCSIS 2025)
4. **Metodologia** (curadoria E0, deduplicação pHash, split Sechidis 70/15/15, teste do grid 7×7 `B=1` vs `B=2`, protocolos E1–E5, avaliação comum com `pycocotools`, bootstrap pareado 1.000× e TIDE)
5. **Resultados Experimentais e Ablações** (tabelas completas com IC 95%, resposta direta à pergunta *"Data Augmentation ajuda?"*, impacto de resolução 640 vs 1024, YOLOv12 vs YOLO11, binário vs multiclasse, otimizações de treino e inferência, trade-off Precisão × Eficiência na RTX 2050)
6. **Análise de Erros** (TIDE, matrizes de confusão, AP por tercil de área e análise qualitativa visual)
7. **Discussão Crítica** (confronto metodológico com Vasileiadis et al. 2025, ameaças à validade interna/externa/construto/conclusão e conexão com Reconstrução 3D / norma IICL em Smart Ports)
8. **Conclusão e Trabalhos Futuros** (inclusão de `bbox_nodmg` / E3.2, validação cruzada 5-fold, segmentação `mask_dmg_mc` e integração 3D).

Ao concluir, fazer commit e push de `previsoes/`, `resultados/` e `ENTREGA_FINAL_MESTRADO.md` de volta para o repositório GitHub (mantendo `runs/` e `*.pt` no `.gitignore`).
