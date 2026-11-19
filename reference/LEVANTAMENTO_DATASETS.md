# Bases de escrita dinâmica para os minimapas do VISAPP

Levantamento verificado em 13 de novembro de 2026. A planilha `Levantamento_Bases_de_Dados.xlsx` orientou a triagem inicial. As seções 2 e 3 de `VISAPP_Munif_Owner-2.pdf` definiram os sinais usados pelo método.

O PaHaW registra posição X/Y, timestamp, estado de contato, azimute, altitude e pressão por amostra. A velocidade é calculada a partir de X/Y e tempo. As nove variantes do artigo exigem os canais completos. As bases com apenas X/Y e tempo permitem testar a versão estática e a versão de velocidade, desde que se preservem os limites dos traços. A extensão SVC, por si só, não fixa a ordem dos eixos, as unidades ou a convenção dos ângulos.

## Downloads da planilha

| Base | Arquivo local | Conteúdo e compatibilidade |
| --- | --- | --- |
| ParkinsonHW | [ParkinsonHW-UCI395.zip](ParkinsonHW-UCI395.zip) | 77 TXT de trajetória, 62 Parkinson e 15 controles. O ZIP documenta `X;Y;Z;Pressure;GripAngle;Timestamp;Test ID`. O artigo de reutilização menciona azimute e altitude, mas o dicionário da UCI não estabelece uma correspondência para os dois ângulos ou para o contato. Use X/Y, tempo e pressão. O uso de pressão positiva para estimar contato é uma hipótese a validar. O ID de teste permite separar as espirais estática e dinâmica do movimento circular. [UCI 395](https://archive.ics.uci.edu/dataset/395/parkinson%2Bdisease%2Bspiral%2Bdrawings%2Busing%2Bdigitized%2Bgraphics%2Btablet) · [Artigo que utiliza a base](https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/) |
| Drotár–Dobeš | [Drotar-Dobes-Dysgraphia.zip](Drotar-Dobes-Dysgraphia.zip) | 121 SVC brutos em 120 pastas de participantes, com sete valores por amostra e contatos explícitos. O repositório inclui `dataSciRep_public.zip` e `data2_SciRep_pub.xlsx`, com IDs e diagnóstico. A gravação bruta pode abranger várias tarefas, então os limites das tarefas precisam ser verificados para reproduzir a análise por tarefa. Coorte de 57 crianças com disgrafia e 63 controles. [Artigo e declaração de dados](https://www.nature.com/articles/s41598-020-78611-9#Sec10) · [Repositório dos autores](https://github.com/peet292929/Dysgraphia-detection-through-machine-learning) |
| NewHandPD, extensão pública da linha HandPD Smart Pen | [Controles](NewHandPD-HealthySignals.zip) e [Parkinson](NewHandPD-PatientSignals.zip) | 420 sinais de 35 controles e 372 de 31 pacientes, contados sem os metadados auxiliares do macOS. São seis canais de sensores da caneta por linha e taxa de 1.000 Hz no cabeçalho inspecionado. A captura não fornece X/Y da ponta na superfície como o PaHaW. Os arquivos servem como dados dinâmicos complementares. A edição pública de 66 participantes difere da amostra inicial de 35 mencionada na planilha. [UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/) |

## Downloads encontrados na busca externa

| Base | Arquivo local | Conteúdo e compatibilidade |
| --- | --- | --- |
| DiaGraMo v2 | [DiaGraMo-Zenodo-21236910.zip](DiaGraMo-Zenodo-21236910.zip) | 4.000 SVC brutos em 16 tarefas da coorte de 276 crianças. O JSON confirma a ordem X, Y, tempo, contato, azimute, inclinação, pressão. Conferir as unidades do dispositivo antes de reutilizar o leitor PaHaW. Rótulos de dificuldades de escrita/disgrafia. MD5 conferido com o Zenodo. [Zenodo, edição de julho de 2026](https://zenodo.org/records/21236910) |
| Zhu et al. 2025, desenho com o dedo em smartphone | [Zhu-2025-Parkinson-desenho-smartphone.zip](Zhu-2025-Parkinson-desenho-smartphone.zip) | Suplemento S2 com 116 trajetórias TXT delimitadas por vírgulas, duas tarefas por participante. São 28 pacientes com Parkinson e 30 controles. Inclui X/Y em pixels, tempo em milissegundos e velocidades, acelerações e jerk derivados. Traz amostras de toque, sem pressão ou ângulos. Permite os minimapas estático e de velocidade. [Artigo](https://doi.org/10.1371/journal.pone.0327733) · [Suplemento S2](https://doi.org/10.1371/journal.pone.0327733.s002) |
| SVC2004 Task 2 | [SVC2004-HKUST-Task2.zip](SVC2004-HKUST-Task2.zip) | 1.600 assinaturas TXT com a contagem de pontos na primeira linha e sete campos por ponto. A documentação identifica X, Y, tempo, status, azimute, altitude e pressão. Adequado para verificar a leitura dos canais e a renderização. Os rótulos são de assinatura genuína/forjada. Uso de pesquisa segundo o distribuidor, com uso comercial vedado. [Download oficial](https://cse.hkust.edu.hk/svc2004/download.html) · [Especificação](https://cse.hkust.edu.hk/svc2004/instructions.pdf) |
| Improved Spiral Test, edição UCI 358 da mesma coleta do ParkinsonHW | [ParkinsonHW-UCI358-edicao-anterior.zip](ParkinsonHW-UCI358-edicao-anterior.zip) | 40 TXT de trajetória. Destes, 35 são idênticos aos da UCI 395. Os outros cinco correspondem a controles com o mesmo início de gravação e diferenças entre edições. Os pares são `Healthy (1)`/ `C_0001`, `(2)`/ `C_0002`, `(5)`/ `C_0005`, `(6)`/ `C_0006` e `(7)`/ `C_0007`. Trate as edições como uma mesma coorte em avaliações por participante. [UCI 358](https://archive.ics.uci.edu/dataset/358/improved%2Bspiral%2Btest%2Busing%2Bdigitized%2Bgraphics%2Btablet%2Bfor%2Bmon) |

## Demais entradas da planilha

| Entrada | Resultado da verificação |
| --- | --- |
| PaHaW | Base de referência já utilizada no artigo. [Artigo da base](https://arxiv.org/abs/2411.03044) |
| DARWIN | O CSV público do UCI fornece atributos extraídos por tarefa. A versão pública consultada não fornece as trajetórias usadas para recriar o minimapa. [UCI](https://archive.ics.uci.edu/dataset/732/darwin) |
| Kahindo et al. | O artigo descreve X/Y, pressão, tempo e movimentos no ar. Não localizei o arquivo bruto para download público. [Artigo](https://www.fondation-maif.fr/up/pj/IEEESignalProcessingLetters-2018.pdf) |
| ALWRITE | O artigo declara que a base privada de espirais tem restrições éticas e legais para compartilhamento público. [Artigo](https://doi.org/10.3390/bioengineering9080375) |
| Huzhou / Alzheimer | Os autores declaram que disponibilizam os dados brutos. O suplemento do artigo é um DOCX, sem um link identificado para os sinais ponto a ponto. [Artigo](https://doi.org/10.3389/fnagi.2023.1117250) |
| IRCCS Neuromed | O estudo trabalha com imagens estáticas da escrita. [Artigo](https://doi.org/10.3389/fnagi.2022.889930) |
| Anoto/Elian | A declaração de dados orienta solicitação ao autor correspondente. [Artigo](https://pmc.ncbi.nlm.nih.gov/articles/PMC9955141/#sec18-children-10-00305) |
| MCI dot-matrix | Disponibilidade mediante solicitação ao autor correspondente. [Artigo](https://www.wjgnet.com/2220-3206/full/v15/i9/109478.htm) |
| Delazer et al. | Não localizei arquivo público com as séries de escrita. [Artigo](https://doi.org/10.3233/JAD-210279) |
| Parkinson Spiral, Zham et al. | Não localizei as trajetórias brutas das espirais guiadas. Esta coleta é distinta do ParkinsonHW. [Artigo](https://doi.org/10.3389/fneur.2017.00435) |
| HandPDMultiMC | O artigo anuncia a intenção de disponibilizar os dados de 42 participantes. Não localizei o arquivo público de trajetórias. [Artigo](https://doi.org/10.1007/s12065-020-00470-0) |
| EMOTHAW | O artigo documenta os sete canais em SVC. O endereço publicado para a base redirecionou para a tela de login do Google e não disponibilizou o arquivo nesta consulta. [Artigo](https://arxiv.org/abs/2202.12245) · [Endereço publicado da base](https://sites.google.com/site/becogsys/emothaw) |
| CSVD | Dados mediante solicitação ao autor correspondente. As assinaturas são citadas na restrição de publicação. [Artigo](https://doi.org/10.31083/j.jin2302036) |
| Tsukuba AD/LBD/CN | Não localizei o arquivo público com as séries brutas das cinco tarefas. [Artigo](https://doi.org/10.3233/JAD-220546) |
| Graphomotor Performance – Alzheimer | Os autores condicionam o acesso aos dados desidentificados a solicitação e aprovação ética. [Artigo](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1900444/full) |
| Broca Hospital ES-AD/MCI/HC | Não localizei as trajetórias públicas da cópia de texto para essa coorte. [Artigo](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Semi-global%20Parameterization%20of%20Online%20Handwriting%20Features%20for%20Characterizing%20Early-Stage%20Alzheimer%20and%20Mild%20Cognitive%20Impairment) |

Na busca externa, o [artigo do HandPD37](https://doi.org/10.1038/s41598-026-63031-y) condiciona o acesso a solicitação ao autor correspondente. Também inspecionei os arquivos públicos de [OpenHandWrite/Xu](https://doi.org/10.3758/s13428-026-03001-4) e [dados grafomotores de demência do Zenodo](https://zenodo.org/records/19498305). Os arquivos verificados continham estímulos, código ou medidas agregadas, sem as séries de pontos necessárias.

## Integridade dos arquivos

Os ZIPs foram abertos e inspecionados. O DiaGraMo confere com o MD5 publicado no Zenodo. Os demais passaram pela checagem de CRC do ZIP. Os hashes abaixo identificam as cópias locais.

```text
68c28f89b40dc29c6fc59baf1f7b67c4a46569d17c29fb52d09afd00b2712e08  DiaGraMo-Zenodo-21236910.zip
75173fb7c0fed5a42b962d046d03f0570ee484e368b0c938f77b81dfaa0e349a  Drotar-Dobes-Dysgraphia.zip
f278f12f0eae53ab031824bdd884a9804c1fa3f0b1512ae9e10c389deff44289  NewHandPD-HealthySignals.zip
51dad3fb56e0a72342091454f5ab80863a3733474ada43073f678ec24bf03517  NewHandPD-PatientSignals.zip
ff43fcfc3050a9cd400144557aa45f5d60445f3aa76975a562c98e116aaafe53  ParkinsonHW-UCI358-edicao-anterior.zip
4181243d64c29382a0035a9bca3ebcf446079b65c70a0b343fe7975372dc92e6  ParkinsonHW-UCI395.zip
121c6c375c61de76348a598a3988122f61b65cea29d10d39a56394a00cbdf23f  SVC2004-HKUST-Task2.zip
51c2d5c8fdb28d0e1085854aab492f3bafe0c2fc66b808d052ce32617672e906  Zhu-2025-Parkinson-desenho-smartphone.zip
```
