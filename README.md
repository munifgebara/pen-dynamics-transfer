# PDM2 — Pseudodynamic minimaps beyond PaHaW

Extensão experimental do artigo de minimapas pseudodinâmicos (VISAPP 2027) para outras bases de
escrita manual dinâmica: ParkinsonHW, Zhu et al., DiaGraMo, Drotár–Dobeš, NewHandPD e SVC2004.

A mesma construção de imagem, o mesmo descritor LPQ, o mesmo protocolo separado por participante
e as mesmas linhas de base neurais do artigo, aplicados a coortes independentes — que é exatamente
o que os pareceristas do VISAPP pediram e o que a seção de trabalhos futuros promete.

**Comece pelos protocolos em protocols/**.

- Método e parâmetros fixos: [docs/01-metodo-minimapas.md](docs/01-metodo-minimapas.md)
- Protocolo de avaliação: [docs/02-protocolo-avaliacao.md](docs/02-protocolo-avaliacao.md)
- Bases, caminhos locais e ressalvas: [docs/03-bases.md](docs/03-bases.md)
- Plano de trabalho: [docs/05-plano-de-trabalho.md](docs/05-plano-de-trabalho.md)

## O que já foi rodado

- **Resultados**: [RESULTS.md](RESULTS.md) — a resposta à pergunta do projeto, coorte a coorte,
  com as tabelas numéricas em [RESULTS-tables.md](RESULTS-tables.md).
- **Protocolos**, fixados antes de qualquer métrica: [protocols/](protocols/) — um comum e um
  por base, com os adendos escritos quando o rumo mudou.
- **Runners**, numerados na ordem de execução: [scripts/README.md](scripts/README.md).

Resumo de uma linha: o método **transfere** em Parkinson com tarefa de desenho restrita
(Zhu et al. e a sub-coorte limpa do ParkinsonHW), **não transfere** em escrita livre de
crianças (Drotár–Dobeš, confirmando o DiaGraMo), e o ParkinsonHW como distribuído carrega um
marcador de aquisição que sozinho chega a 0,97 de macro F1 em parte da coorte.

Os dados não estão aqui. `data/` traz as instruções de extração de cada base.
