# Bitácora de experimentos — Few-shot bus classification

Métrica: macro-F1 (5 clases). Baseline organizador (ResNet18, 15 imgs): ~0.51.
LOO = leave-one-out sobre las 15 etiquetas (muy ruidoso: 1 acierto = 0.067 de accuracy).

## Hallazgos de EDA (2026-11-19)
- Conteos OK: train 15 (3/clase), test 3,986, extra 3,971. ids únicos, sin solape, todo RGB.
- Las imágenes NO tienen fondo enmascarado: son recortes con fondo visible (carretera, otros autos).
  La "máscara" son rectángulos negros pequeños (privacidad) -> se excluyen píxeles con max(RGB) <= 12.
- Tamaños muy variables (w 56–2785 px, h 62–920 px); aspect ratio mediano ~2.4 (rango 0.3–5).
  -> además de letterbox/squash 224 se prueba entrada ancha 448x196 para DINOv2.
- Señal visual en train: RTP verde, CONGEsa amarillo+verde, corredor morado, bus_generic variado
  (gris, rojo, amarillo), not_bus = taxis / vans.
- Hardware local: AMD A8-7410 (4 núcleos), 7.4 GB RAM, sin GPU CUDA.

## Modelos / datos externos usados
| Modelo | Fuente | Licencia |
|---|---|---|
| DINOv2 ViT-B/L/g (timm `*.lvd142m`) | facebookresearch/dinov2 vía timm/HF | Apache-2.0 |
| CLIP ViT-L/14 `openai`, `datacomp_xl_s13b_b90k` | open_clip | MIT |
| SigLIP SO400M-14-384 `webli` | open_clip / google | Apache-2.0 |

## Experimentos LOO

### 2026-11-19 — solo color (features/color.npy, 676-d, Hellinger, 4 regiones)
Centrado transductivo + L2. LOO inductivo (exp_baselines.py) y transductivo (exp_transductive.py):

| Método | acc | mF1 | Dist. test [not_bus, generic, RTP, CONGEsa, corredor] |
|---|---|---|---|
| proto | 0.733 | 0.657 | 723 / 1051 / 804 / 690 / 718 |
| 1-NN | 0.600 | 0.563 | 355 / 1629 / 822 / 558 / 622 |
| logreg C=1 | 0.400 | 0.414 | 406 / 1875 / 660 / 522 / 523 |
| soft k-means τ=30 (sin balance / EM) | 0.733 | 0.655 | ~250 / 1500 / 850 / 660 / 720 |
| soft k-means + Sinkhorn uniforme | 0.600 | 0.491 | casi uniforme |
| label spreading k=10 / k=30 | 0.733 | 0.655 | ~355 / 1950 / 520 / 600 / 545 |

Conclusión: LOO no discrimina entre métodos (ruido de ±0.07). Forzar distribución uniforme empeora.
Label spreading predice ~48% bus_generic, coherente con "clase mayoritaria".

### 2026-11-19 — features profundas (Kaggle GPU, 11 extracciones, hflip TTA). Detalle: notes/exp_baselines_all.txt
LOO inductivo por bloque: DINOv2 0.80–0.93 acc (mejor: dinov2_b_letterbox_cls y dinov2_l_wide_cls 1-NN = 0.93/0.93),
SigLIP 0.73, CLIP-datacomp 0.73, CLIP-openai 0.47, color 0.73. Logreg siempre malo (0.33–0.60).
Fusión con color no cambia el LOO de forma apreciable.

Errores por ejemplo (38 corridas proto/1-NN): bus_generic concentra casi todo el error
(bus amarillo bus_v882 falla 100% -> confundido con CONGEsa; bus_v38 84%). RTP/CONGEsa/corredor/not_bus casi perfectos.
=> bus_generic es una clase heterogénea "cajón de sastre", no un cúmulo compacto.

LOO transductivo, ensambles (fuse con pesos iguales salvo indicado):
- ENS-A = dinov2_{b_wide,l_wide,l_letterbox,g_wide}_cls + dinov2_b_reg_wide_patch + dinov2_l_wide_patch + siglip + clip_datacomp + color:2
- ENS-B = dinov2_{b_wide,l_wide,l_letterbox,g_wide}_cls + dinov2_b_reg_wide_patch + color

| Método | ENS-A acc/mF1 | ENS-B acc/mF1 | Dist. test ENS-B |
|---|---|---|---|
| proto | 0.800 / 0.714 | 0.800 / 0.714 | 806/1390/668/549/573 |
| skm τ30 sin balance | 0.867 / 0.843 | 0.800 / 0.781 | 986/1389/479/490/642 |
| skm τ30 EM priors | 0.867 / 0.843 | 0.867 / 0.843 | 730/1705/481/492/578 |
| skm + Sinkhorn uniforme | 0.53 / 0.45 | 0.67 / 0.60 | ~uniforme |
| lspread k=10 | 0.800 / 0.783 | 0.800 / 0.806 | 382/2131/496/449/528 |
| lspread k=30 | 0.867 / 0.843 | **0.933 / 0.931** | 495/1935/559/443/554 |

Transductivo > inductivo; forzar uniformidad perjudica. Diferencias entre los mejores = 1 ejemplo (ruido).

### 2026-11-19 — cluster-then-label sobre ENS-B (notes/exp_cluster_ensB.txt)
k-means K clusters sobre las 7,972 imágenes; cada cluster toma la clase de la semilla más cercana a su centroide.
| Variante | acc / mF1 | Dist. test |
|---|---|---|
| 1-NN, sin rechazo, K=20/40/80/150 | 0.933 / 0.931 (todos los K) | ~510–585 / 1700–1825 / 615–760 / ~470 / ~545 |
| prototipo, sin rechazo | 0.867 / 0.843 | más not_bus, menos generic |
| rechazo a bus_generic (umbral q=0 / q=0.25 de similitudes de semillas) | 0.40–0.81 | generic inflado a 2200–3600 |
Conclusión: 1-NN por cluster tan bueno como lspread k30 y estable en K. El rechazo con umbral estimado de 2–3 semillas es
demasiado agresivo -> descartado por ahora. corredor (~550) y CONGEsa (~445–480) son estables entre métodos.

### 2026-11-19 — consenso (voto) de 5 métodos transductivos sobre ENS-B
Métodos: lspread k30, skm τ30 EM, clu K40/K80/K150 1-NN. Acuerdo por pares en test 0.88–0.94; unanimidad 82.4%.
Voto: LOO 0.933 / 0.931. Dist. test 539/1802/614/474/557. Acuerdo con sub02: 0.921.

## Envíos
| Fecha | Archivo | Método | LOO F1 | Distribución predicha | Público |
|---|---|---|---|---|---|
| (pendiente) | sub01_color_lspread30.csv | color + lspread k30 | 0.655 | 352/1918/520/643/553 | |
| 2026-11-19 | sub02_ensB_lspread30.csv | ENS-B + lspread k30 | 0.931 | 495/1935/559/443/554 | **0.917** |
| 2026-11-19 | sub03_ensB_vote5.csv | ENS-B voto 5 métodos | 0.931 | 539/1802/614/474/557 | 0.892 |
| 2026-11-20 | sub04_ensB_pseudo_f06_C03.csv | ENS-B lspread30 + self-training (frac .6, C .3) | 0.931 | 417/2062/496/451/560 | 0.964 |
| 2026-11-20 | sub05_ft_ensemble.csv | Fine-tuning 2-fold OOF DINOv2-L + DINOv2-B (448x196) sobre pseudo-labels sub04 (top 70%/clase) | — | 386/2133/478/454/535 | **0.984** |
| 2026-11-21 | sub06_ft_l_ensB_tiebreak.csv | Blend 0.50 ft_dinov2_l + 0.35 ft_dinov2_b + 0.15 sub04 (maestro pseudo_sub05.csv) | — | 385/2126/478/453/544 | 0.984 |
| 2026-11-21 | sub07_ft_r2_ensemble.csv | Fine-tuning R2 2-fold OOF (dinov2_l_reg4 .425 + dinov2_l .425 + dinov2_b_reg4 .15, KEEP_FRAC .85) | — | 381/2131/476/457/541 | **0.985** |
| 2026-11-21 | sub09_r2_lreg_mega_blend.csv | Blend 0.50 r2_l_reg + 0.25 r2_l + 0.25 mega_logreg (infló RTP/CONGEsa a costa de bus_generic) | — | 378/2116/484/464/544 | 0.982 |
| 2026-11-21 | sub10_5model_ft_consensus.csv | Consenso 5 modelos GPU (.30 r2_l + .20 r2_b_reg + .20 r2_l_reg + .20 r1_l + .10 r1_b) | — | 382/2133/477/456/538 | **0.988** |
| 2026-11-21 | sub12_ft_8model_grand_ensemble.csv | Blend 0.55 R3 (518x224 4-fold) + 0.45 sub10 (subió peso reg4 a .48 y revirtió 5 de los 11 cambios de sub10) | — | 378/2134/480/454/540 | 0.987 |

### 2026-11-20 — auto-entrenamiento (src/pseudo.py, notes/exp_pseudo_ensB.txt)
lspread k30 (ENS-B) -> por clase predicha, top `frac` más confiables de test+extra como pseudo-etiquetas ->
logreg sobre PCA-256 (no supervisado) con semillas peso 5 -> re-predicción.
| Variante | acc / mF1 | acuerdo con sub02 | Dist. test |
|---|---|---|---|
| frac 0.3 / 0.6 / 0.9, C 0.3 o 3.0, blend, 2 rondas | 0.933 / 0.931 (casi todas) | 0.93–0.97 | not_bus 390–485, generic 1990–2110 |
LOO saturado: el único error es bus_generic amarillo (bus_v882) -> CONGEsa, en todos los métodos.
Dirección consistente vs sub02: menos not_bus/RTP, más bus_generic (sub03 se movió al revés y bajó a 0.892).
sub04 = frac 0.6, C 0.3. Cambios vs sub02: 99 not_bus->generic, 51 RTP->generic, 27 RTP->CONGEsa.

Nota sub03 (0.892) < sub02 (0.917): el voto con 3 variantes de cluster-then-label (errores correlacionados,
asignan clusters completos) empeora frente a label spreading solo. Mismo LOO (0.931) -> el LOO no distingue;
priorizar lspread como base. Ideas siguientes: pseudo-etiquetado desde lspread, y revisar no sobre-asignar RTP/not_bus
(sub03 tenía +55 RTP, +44 not_bus y -133 bus_generic respecto a sub02).
