# Dynamic handwriting corpora for the minimap method: the dataset survey

Survey verified on 13 November 2026. An initial spreadsheet of candidate corpora guided the first
screening, and sections 2 and 3 of the VISAPP 2027 paper defined the signals the method uses.

PaHaW records X/Y position, timestamp, contact state, azimuth, altitude and pressure for every
sample; speed is computed from X/Y and time. The paper's nine encodings need all channels. Corpora
with only X/Y and time allow the static and speed encodings, provided stroke boundaries are kept.
The SVC extension by itself does not fix the axis order, the units or the angle convention.

## Downloads from the initial spreadsheet

| Corpus | Archive | Contents and compatibility |
| --- | --- | --- |
| ParkinsonHW | `ParkinsonHW-UCI395.zip` | 77 trajectory TXT files, 62 Parkinson and 15 controls. The ZIP documents `X;Y;Z;Pressure;GripAngle;Timestamp;Test ID`. The reuse paper mentions azimuth and altitude, but the UCI dictionary does not map the two angles or contact. Use X/Y, time and pressure; using positive pressure as contact is a hypothesis to validate. The test ID separates the static and dynamic spirals from the circular movement. [UCI 395](https://archive.ics.uci.edu/dataset/395/parkinson%2Bdisease%2Bspiral%2Bdrawings%2Busing%2Bdigitized%2Bgraphics%2Btablet) · [Paper using the corpus](https://pmc.ncbi.nlm.nih.gov/articles/PMC8533717/) |
| Drotár–Dobeš | `Drotar-Dobes-Dysgraphia.zip` | 121 raw SVC files in 120 participant folders, seven values per sample and explicit contacts. The repository includes `dataSciRep_public.zip` and `data2_SciRep_pub.xlsx`, with IDs and diagnosis. A raw recording may span several tasks, so task boundaries must be checked to reproduce a per-task analysis. Cohort of 57 children with dysgraphia and 63 controls. [Paper and data statement](https://www.nature.com/articles/s41598-020-78611-9#Sec10) · [Authors' repository](https://github.com/peet292929/Dysgraphia-detection-through-machine-learning) |
| NewHandPD, public extension of the HandPD Smart Pen line | `NewHandPD-HealthySignals.zip` and `NewHandPD-PatientSignals.zip` | 420 signals from 35 controls and 372 from 31 patients, counted without macOS auxiliary metadata. Six pen-sensor channels per line, 1,000 Hz in the header inspected. The capture does not give the tip's X/Y on the surface as PaHaW does; the files serve as complementary dynamic data. The public 66-participant edition differs from the initial 35-participant sample in the spreadsheet. [UNESP](https://wwwp.fc.unesp.br/~papa/pub/datasets/Handpd/) |

## Downloads found in the external search

| Corpus | Archive | Contents and compatibility |
| --- | --- | --- |
| DiaGraMo v2 | `DiaGraMo-Zenodo-21236910.zip` | 4,000 raw SVC files over 16 tasks from a cohort of 276 children. The JSON confirms the order X, Y, time, contact, azimuth, tilt, pressure. Check the device units before reusing the PaHaW reader. Labels of writing difficulty/dysgraphia. MD5 checked against Zenodo. [Zenodo, July 2026 edition](https://zenodo.org/records/21236910) |
| Zhu et al. 2025, finger drawing on a smartphone | `Zhu-2025-Parkinson-desenho-smartphone.zip` | Supplement S2 with 116 comma-delimited TXT trajectories, two tasks per participant: 28 Parkinson patients and 30 controls. X/Y in pixels, time in milliseconds and derived speeds, accelerations and jerk. Touch samples, no pressure or angles. Allows the static and speed minimaps. [Paper](https://doi.org/10.1371/journal.pone.0327733) · [Supplement S2](https://doi.org/10.1371/journal.pone.0327733.s002) |
| SVC2004 Task 2 | `SVC2004-HKUST-Task2.zip` | 1,600 TXT signatures with the point count on the first line and seven fields per point. The documentation identifies X, Y, time, status, azimuth, altitude and pressure. Suitable for verifying channel reading and rendering. Labels are genuine/forged signature. Research use per the distributor, commercial use excluded. [Official download](https://cse.hkust.edu.hk/svc2004/download.html) · [Specification](https://cse.hkust.edu.hk/svc2004/instructions.pdf) |
| Improved Spiral Test, UCI 358 edition of the same ParkinsonHW collection | `ParkinsonHW-UCI358-edicao-anterior.zip` | 40 trajectory TXT files, 35 identical to UCI 395. The other five are controls with the same recording start and differences between editions: `Healthy (1)`/`C_0001`, `(2)`/`C_0002`, `(5)`/`C_0005`, `(6)`/`C_0006` and `(7)`/`C_0007`. Treat the editions as one cohort in participant-level evaluations. [UCI 358](https://archive.ics.uci.edu/dataset/358/improved%2Bspiral%2Btest%2Busing%2Bdigitized%2Bgraphics%2Btablet%2Bfor%2Bmon) |

## Other entries of the spreadsheet

| Entry | Result of the check |
| --- | --- |
| PaHaW | Reference corpus already used in the paper, obtained from its authors under their licence agreement. [Corpus paper](https://arxiv.org/abs/2411.03044) |
| DARWIN | The public UCI CSV gives per-task extracted attributes; the public version does not give the trajectories needed to render the minimap. [UCI](https://archive.ics.uci.edu/dataset/732/darwin) |
| Kahindo et al. | The paper describes X/Y, pressure, time and in-air movements; no public raw file was located. [Paper](https://www.fondation-maif.fr/up/pj/IEEESignalProcessingLetters-2018.pdf) |
| ALWRITE | The paper states that the private spiral corpus has ethical and legal restrictions on public sharing. [Paper](https://doi.org/10.3390/bioengineering9080375) |
| Huzhou / Alzheimer | The authors state that raw data are available; the supplement is a DOCX with no link to the point-by-point signals. [Paper](https://doi.org/10.3389/fnagi.2023.1117250) |
| IRCCS Neuromed | The study works with static images of handwriting. [Paper](https://doi.org/10.3389/fnagi.2022.889930) |
| Anoto/Elian | The data statement directs requests to the corresponding author. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9955141/#sec18-children-10-00305) |
| MCI dot-matrix | Available on request to the corresponding author. [Paper](https://www.wjgnet.com/2220-3206/full/v15/i9/109478.htm) |
| Delazer et al. | No public file with the handwriting series was located. [Paper](https://doi.org/10.3233/JAD-210279) |
| Parkinson Spiral, Zham et al. | The raw trajectories of the guided spirals were not located; this collection is distinct from ParkinsonHW. [Paper](https://doi.org/10.3389/fneur.2017.00435) |
| HandPDMultiMC | The paper announces the intention to release data from 42 participants; no public trajectory file was located. [Paper](https://doi.org/10.1007/s12065-020-00470-0) |
| EMOTHAW | The paper documents the seven SVC channels. The published address of the corpus redirected to a Google sign-in page and gave no file in this check. [Paper](https://arxiv.org/abs/2202.12245) · [Published address](https://sites.google.com/site/becogsys/emothaw) |
| CSVD | Data on request to the corresponding author; signatures are cited in the publication restriction. [Paper](https://doi.org/10.31083/j.jin2302036) |
| Tsukuba AD/LBD/CN | No public file with the raw series of the five tasks was located. [Paper](https://doi.org/10.3233/JAD-220546) |
| Graphomotor Performance – Alzheimer | The authors make access to de-identified data conditional on request and ethics approval. [Paper](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1900444/full) |
| Broca Hospital ES-AD/MCI/HC | No public trajectories of the text-copy task were located for this cohort. [Paper](https://ieeexplore.ieee.org/search/searchresult.jsp?queryText=Semi-global%20Parameterization%20of%20Online%20Handwriting%20Features%20for%20Characterizing%20Early-Stage%20Alzheimer%20and%20Mild%20Cognitive%20Impairment) |

In the external search, the [HandPD37 paper](https://doi.org/10.1038/s41598-026-63031-y) makes access conditional on a request to the corresponding author. The public files of [OpenHandWrite/Xu](https://doi.org/10.3758/s13428-026-03001-4) and of the [Zenodo dementia graphomotor data](https://zenodo.org/records/19498305) were also inspected; they held stimuli, code or aggregate measures, without the point series needed.

## File integrity

The ZIPs were opened and inspected. DiaGraMo matches the MD5 published on Zenodo; the others passed the ZIP CRC check. The hashes below identify the copies analysed.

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
