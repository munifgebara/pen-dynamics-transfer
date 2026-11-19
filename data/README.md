# data/ — onde extrair as bases

Nada nesta pasta vai para o git, só este README.

Os ZIPs originais estão em `C:\Users\munif\doutorado\Datasets\`, alcançável de dentro do projeto
como **`../datasets/`** (um vínculo do tipo junction, criado em 2026-11-19). Esse caminho é
**somente leitura**: leia e extraia de lá para cá, e não escreva, mova nem apague nada através
dele — do outro lado está a coleção original, com os SHA-256 registrados em
`../reference/LEVANTAMENTO_DATASETS.md`. O vínculo não é protegido pelo sistema de arquivos; a
regra é de disciplina, e uma escrita através dele atinge a pasta real.

Extraia cada base em sua própria subpasta, sem misturar, e sem rodar nada de dentro delas:

```
data/
├── parkinsonhw395/     <- ParkinsonHW-UCI395.zip
├── parkinsonhw358/     <- ParkinsonHW-UCI358-edicao-anterior.zip   (conferência apenas)
├── zhu2025/            <- Zhu-2025-Parkinson-desenho-smartphone.zip
├── diagramo/           <- DiaGraMo-Zenodo-21236910.zip
├── drotar/             <- Drotar-Dobes-Dysgraphia.zip, e o ZIP interno em drotar/raw/
├── newhandpd/          <- NewHandPD-HealthySignals.zip + NewHandPD-PatientSignals.zip
└── svc2004/            <- SVC2004-HKUST-Task2.zip
```

Esses são os nomes que `scripts/common.py` espera. O Drotár–Dobeš tem um ZIP dentro do ZIP:
extraia `dataSciRep_public.zip` em `data/drotar/raw/`, de modo que exista
`data/drotar/raw/dataSciRep_public/user00006/session00001/…svc`.

A edição UCI 358 do ParkinsonHW é extraída só para a conferência de duplicatas registrada em
`protocols/PROTOCOL-parkinsonhw.md`; **ela não entra em nenhuma coorte** (35 dos seus 40
arquivos são idênticos byte a byte aos da edição 395).

O estudo anterior do DiaGraMo esperava o caminho
`data/DiaGraMo-project/data/raw_data/handwriting_data/data_SVC/`; se for reaproveitar aqueles
scripts sem alterar, mantenha essa forma dentro de `data/diagramo/`.

O PaHaW, base do artigo original, fica em `C:\Users\munif\Searches\datasets\PaHaW` e serve de
controle: qualquer mudança no pipeline deve continuar reproduzindo os números do artigo nele.
