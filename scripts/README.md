# scripts/ — runners por base

Convenção herdada do estudo do DiaGraMo (`../reference/diagramo/scripts/`): um script por etapa,
prefixado pela base e numerado na ordem de execução, lendo de `data/` e escrevendo em `runs/`.

```
h1_<base>_inventory.py     inventário e auditoria dos arquivos brutos (contagens, SHA-256, canais)
h2_<base>_render.py         renderiza as variantes de minimapa que a base permite
h3_<base>_lpq_svm.py        LPQ + SVM com CV aninhada separada por participante
h4_<base>_kinematic.py      linha de base cinemática/pressão
h5_<base>_transfer.py       features ResNet18 congelado (e CNN, se for o caso)
h6_<base>_fusion.py         fusão por participante e métricas finais
h7_<base>_analyze.py        tabelas, intervalos bootstrap, testes de randomização
```

Cada etapa com escolha de projeto grava um `config.json` e um `DECISION.md` ao lado da saída.
Nenhum script decide nada olhando métrica de teste.
