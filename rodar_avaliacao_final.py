"""
Avaliação final unificada, testes estatísticos (bootstrap pareado), benchmark de eficiência
e geração de todos os gráficos científicos (300 dpi, PNG + PDF) para o relatório de Mestrado.
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

import avaliacao
import benchmark
import graficos
from common import CLASSES, ler_lista, salvar_csv, salvar_json

DADOS = RAIZ / "dados"
SPLITS = RAIZ / "splits"
RUNS = RAIZ / "runs"
PREVS = RAIZ / "previsoes"
RES = RAIZ / "resultados"
REPO_V1 = RAIZ / "repos" / "yolo-v1"

NOMES_CURTOS = {
    "E1_yolov1": "YOLOv1 (frozen)",
    "E1b_yolov1_layer4": "YOLOv1 (layer4)",
    "E2_yolov12n": "YOLOv12-N (base)",
    "E2_yolov12s": "YOLOv12-S",
    "E3.1_yolov12n_640": "YOLOv12-N 640px",
    "E3.3_yolov12n_binario": "YOLOv12-N binário",
    "E3.4_yolo11n": "YOLO11-N (CNN)",
    "E4.0_yolov12n_noaug": "YOLOv12-N sem Aug",
    "E4.1_yolov12n_domaug": "YOLOv12-N DomAug",
    "E4.2_yolov12n_domaug_mixup": "YOLOv12-N DomAug+MixUp",
    "E5.1a_yolov12n_adamw_cos": "YOLOv12-N AdamW+Cos",
    "E5.1b_yolov12n_sgd_cos": "YOLOv12-N SGD+Cos",
}


def main():
    RES.mkdir(parents=True, exist_ok=True)
    test_jsons = sorted(PREVS.glob("*_test.json"))
    if not test_jsons:
        print("Nenhuma previsão encontrada em previsoes/. Rode rodar_experimentos.py primeiro.")
        return

    # 1) Avaliar todos os modelos no mesmo protocolo
    linhas = []
    por_nome = {}
    for tj in test_jsons:
        nome = tj.stem.removesuffix("_test")
        vj = PREVS / f"{nome}_val.json"
        print(f"\n--- Avaliando {nome} ---")
        linha = avaliacao.avaliar(
            DADOS, SPLITS / "test.txt", tj,
            lista_val=SPLITS / "val.txt" if vj.exists() else None,
            prev_val=vj if vj.exists() else None,
            saida=RES, nome=nome,
        )
        linhas.append(linha)
        por_nome[nome] = linha
        print(f"  mAP50={linha['mAP50']:.4f} [{linha.get('mAP50_ic95_inf')}, {linha.get('mAP50_ic95_sup')}] | "
              f"mAP50-95={linha['mAP50-95']:.4f} | F1_macro={linha['F1_macro']:.4f} "
              f"(limiar/cls={linha['F1_macro_limiar_cls']:.4f})")

    avaliacao.tabela(linhas, destino=RES / "tabela_final.csv")

    # 2) Testes pareados (bootstrap 1000x) contra o baseline E2_yolov12n
    pareados = {}
    if "E2_yolov12n" in por_nome:
        nomes_t = ler_lista(SPLITS / "test.txt")
        gt_t = avaliacao.carregar_gt(DADOS, nomes_t, binario=False)
        _, p_base = avaliacao.carregar_previsoes(PREVS / "E2_yolov12n_test.json", nomes_t)
        for nome, linha in por_nome.items():
            if nome == "E2_yolov12n" or linha["tarefa"] != "3 classes":
                continue
            _, p_cand = avaliacao.carregar_previsoes(PREVS / f"{nome}_test.json", nomes_t)
            pareados[nome] = avaliacao.bootstrap_pareado(gt_t, p_cand, p_base, CLASSES, n_boot=1000, seed=42)
        salvar_json(pareados, RES / "bootstrap_pareado_vs_E2.json")

    # 3) Benchmark de eficiência (mesmo hardware)
    linhas_ef = []
    for nome in ("E1_yolov1", "E3.1_yolov12n_640", "E3.4_yolo11n", "E2_yolov12n", "E2_yolov12s"):
        if nome not in por_nome:
            continue
        if nome.startswith("E1"):
            p = RUNS / nome / "best.pt"
            if not p.exists():
                continue
            m, tam = benchmark.modelo_yolov1(REPO_V1, p)
        else:
            p = RUNS / nome / "weights" / "best.pt"
            if not p.exists():
                continue
            tam = int(por_nome[nome]["entrada_px"] or 1024)
            m, tam = benchmark.modelo_ultralytics(p, tam)
        ef = benchmark.avaliar_eficiencia(nome, m, tam, n_medir=100, caminho_pesos=p)
        ef["mAP50"] = por_nome[nome]["mAP50"]
        ef["mAP50-95"] = por_nome[nome]["mAP50-95"]
        linhas_ef.append(ef)
    if linhas_ef:
        salvar_csv(linhas_ef, RES / "eficiencia.csv")

    # 4) Gráficos científicos (300 dpi, PNG + PDF)
    figs = RES / "figuras"
    multiclasse = [l for l in linhas if l["tarefa"] == "3 classes"]
    # Selecionar os principais modelos para os comparativos limpos
    principais_ids = [n for n in ("E1_yolov1", "E3.4_yolo11n", "E2_yolov12n", "E2_yolov12s") if n in por_nome]
    # Incluir o melhor modelo otimizado (E4/E5)
    otims = [l for l in multiclasse if l["experimento"].startswith(("E4.", "E5."))]
    melhor_opt = max(otims, key=lambda l: l["mAP50"]) if otims else None
    if melhor_opt and melhor_opt["experimento"] not in principais_ids:
        principais_ids.append(melhor_opt["experimento"])

    if principais_ids:
        graficos.plot_comparativo_principal(
            [por_nome[n] for n in principais_ids], NOMES_CURTOS, figs / "fig2_comparativo_principal"
        )
        graficos.plot_curvas_pr(
            [RES / f"metricas_{n}.json" for n in principais_ids], NOMES_CURTOS, figs / "fig3_curvas_pr"
        )
        graficos.plot_por_tamanho(
            [por_nome[n] for n in principais_ids + (["E3.1_yolov12n_640"] if "E3.1_yolov12n_640" in por_nome else [])],
            NOMES_CURTOS, figs / "fig5_ap_por_tamanho"
        )
        graficos.plot_tide_erros(
            [por_nome[n] for n in principais_ids], NOMES_CURTOS, figs / "fig7a_tide_erros"
        )
        conf_ids = [n for n in ("E1_yolov1", "E2_yolov12n", melhor_opt["experimento"] if melhor_opt else "E2_yolov12s") if n in por_nome]
        if conf_ids:
            graficos.plot_confusao_comparativa(
                [RES / f"metricas_{n}.json" for n in dict.fromkeys(conf_ids)], NOMES_CURTOS, figs / "fig7b_confusao_comparativa"
            )
            graficos.plot_qualitativo_comparativo(
                DADOS, SPLITS / "test.txt",
                [(NOMES_CURTOS.get(n, n), PREVS / f"{n}_test.json", por_nome[n]["limiar_conf"]) for n in dict.fromkeys(conf_ids)],
                figs / "fig9_qualitativo_comparativo", n_imgs=4,
            )

    if "E2_yolov12n" in por_nome:
        comp = []
        for n in ("E3.1_yolov12n_640", "E3.4_yolo11n", "E2_yolov12s",
                  "E4.0_yolov12n_noaug", "E4.1_yolov12n_domaug", "E4.2_yolov12n_domaug_mixup",
                  "E5.1a_yolov12n_adamw_cos", "E5.1b_yolov12n_sgd_cos"):
            if n in por_nome:
                comp.append((NOMES_CURTOS.get(n, n), por_nome[n], pareados.get(n)))
        if comp:
            graficos.plot_ablacao_deltas(por_nome["E2_yolov12n"], comp, figs / "fig4_ablacoes_deltas")

    if len(linhas_ef) >= 2:
        graficos.plot_pareto(linhas_ef, NOMES_CURTOS, figs / "fig6_pareto_eficiencia")

    print(f"\n=== AVALIAÇÃO FINAL CONCLUÍDA! Resultados e gráficos (300 dpi) em: {RES} ===")


if __name__ == "__main__":
    main()
