# Neural_Max_Checkers

Jogo de damas em Python com busca adversarial (minimax, negamax, negascout,
alpha-beta) e uma estrategia propria, **`neural_max`**, em que uma rede neural
(Keras no treino, NumPy na inferencia) **escolhe e ordena** os lances candidatos
dentro de uma busca com poda alpha-beta.

O experimento central do projeto: *a rede reduz a arvore o suficiente para pagar
o custo da inferencia?* A resposta medida (12 posicoes + partidas com orcamento
de tempo igual) esta em [Etapa 1.5](#etapa-15-fechamento-do-experimento):
**4x-5x menos tempo na mesma profundidade** e **~+1,5 ply no mesmo tempo**.

```
Checkers.py     jogo (pygame) + regras + buscas
NN.py           rede neural: treino, inferencia e codificacao de jogadas
DataBase.py     dataset: partidas (PGN) -> tensores, leitura/gravacao
Controlador.py  treino das redes (training_1/ e training_2/)
Profiler.py     benchmark/profiler das partes quentes
Arena.py        partidas headless (forca, tempo e orcamento igual)
Benchmark.py    suite fixa de 12 posicoes: calibra neural_depth e k
legacy.py       a implementacao ORIGINAL do neural_max (referencia historica)
tests/          testes das regras, coordenadas, rede e arena
```

## Requisitos

* **Python 3.10** (o TensorFlow 2.10 nao suporta versoes mais novas)
* As dependencias de `requirements.txt`

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

O TensorFlow e **opcional para jogar**: a inferencia usa o forward em NumPy
(`NN.NumpyModel`), entao o jogo roda com `numpy` + `h5py` + `pygame`. O
TensorFlow so e necessario para treinar (`Controlador.py`); sem ele e sem os
pesos, a estrategia `neural_max` cai para `alpha-beta` automaticamente.

## Jogar

```powershell
.\.venv\Scripts\python.exe Checkers.py
```

| Tecla | Acao |
|-------|------|
| `F1` / `F2` | aumenta / diminui a profundidade de busca das **pretas** (`neural_max`) |
| `F3` / `F4` | aumenta / diminui a profundidade de busca das **brancas** (`minimax`) |
| `F5` | brancas passam a ser humanas (clique para selecionar e mover) |
| `F6` | brancas voltam a ser a CPU (`minimax`) |

Capturas sao obrigatorias e a cadeia de capturas continua no mesmo turno.
O placar e as profundidades atuais aparecem no centro do tabuleiro.

## Dataset e treino

Os arquivos `data_input_i.txt` / `data_output_i.txt` tem `i` = numero do ply:

```
data_input_i.txt    #(amostras, 8, 4)   tabuleiro comprimido (8 linhas x 4 colunas)
data_output_i.txt   #(amostras, 128)    jogada em one-hot: (linha*4 + coluna)*4 + direcao
```

Convencoes:
* valores do tabuleiro: `+1` peca preta, `+3` dama preta, `-1` peca branca,
  `-3` dama branca, `0` casa vazia;
* o tabuleiro e sempre gravado **do ponto de vista de quem tem a vez** (+1 em
  cima, andando para baixo). Em tempo de jogo as brancas tem o tabuleiro e as
  jogadas candidatas espelhados (`NN.mirror_board`) antes de entrar na rede.

Gerar o dataset a partir de `Matchs.pdn.txt`:

```python
import DataBase as db
db.get_board(nb_moves=40, nb_matchs=5629)   # grava data_input_i / data_output_i
```

Treinar (grava `training_1/cp.mdl_wts.hdf5`):

```powershell
.\.venv\Scripts\python.exe Controlador.py
```

As duas redes sao usadas em faixas de plies diferentes dentro de
`neural_candidates` (`NN.turn` < 5, < 14, < 24, resto), o que muda **qual** rede
responde -- o numero de candidatos vem de `NEURAL_MAX_MOVES`.

## Testes e desempenho

```powershell
.\.venv\Scripts\python.exe tests\test_core.py     # 22 testes (regras, rede, arena)
.\.venv\Scripts\python.exe Profiler.py            # tempos de uma jogada isolada
.\.venv\Scripts\python.exe Profiler.py --profile  # relatorio do cProfile
.\.venv\Scripts\python.exe Benchmark.py           # 12 posicoes: calibra nd e k
.\.venv\Scripts\python.exe Arena.py --games 8 --swap --opening 4   # partidas
```

Os testes nao abrem janela (SDL `dummy`) e pulam a parte neural quando os pesos
nao estao disponiveis.

## Busca neural: como funciona hoje (Etapa 1, sem novo treinamento)

Os pesos de `training_1/` e `training_2/` continuam valendo. O que mudou foi o
uso deles dentro da busca:

```
tabuleiro --> rede (forward em NumPy + cache por posicao)
          --> k dinamico (piso 2, teto por fase, corte por confianca)
          --> alpha-beta com a evaluate() classica
```

A rede **nao avalia** a posicao: ela decide *quais* lances entram na busca e em
que ordem (o que alimenta a poda alpha-beta). E so e consultada nos primeiros
plies (`neural_depth`) -- nos niveis profundos, onde estao quase todos os nos, a
busca e classica. Assim o custo da inferencia fica em dezenas de chamadas por
lance, e nao em milhares.

| constante (`Checkers.py`) | valor | efeito |
|---|---|---|
| `NEURAL_MODE` | `'prune'` | `'prune'` = top-k da rede; `'order'` = largura total so ordenada |
| `NEURAL_DEPTH` | `None` | automatico: `min(6, profundidade//2 + 1)` (d4->3, d6->4, d8->5); `0` desliga a rede |
| `NEURAL_MIN_MOVES` | 2 | piso de candidatos (a rede pode estar indecisa) |
| `NEURAL_MAX_MOVES` | `(3, 3, 3, 3)` | teto de candidatos (k) por fase; calibrado em `Benchmark.py` |
| `NEURAL_CONFIDENCE` | 0,25 | corta no primeiro lance com `p < 0,25 * p_max` |
| `NEURAL_RANK_PENALTY` | 0,0 | o antigo `-i`; 0 desliga |
| inferencia | NumPy | `NN.NumpyModel` le o `.hdf5` com h5py; **353 us** por forward contra **1433 us** do Keras (4x) |

Qualquer jogador pode sobrescrever isso: `init_player(..., neural_depth=, neural_mode=)`
e, pela linha de comando, `Arena.py --neural-depth/--neural-mode/--min-moves/--confidence/--rank-penalty`.

### Custo de uma jogada por profundidade (posicao inicial, mesma maquina)

Com o `k = 3` e o `neural_depth` final da Etapa 1.5:

| Busca | prof. 4 | prof. 6 | prof. 8 | nos (d8) | inferencias (d8) |
|---|---|---|---|---|---|
| `alpha_beta` | 0,013 s | 0,098 s | 0,463 s | 14,3k | 0 |
| `neural_max` nd=2 | 0,009 s | 0,080 s | 0,918 s | 31,0k | 4 |
| `neural_max` nd=3 (auto em d4) | 0,008 s | 0,053 s | 0,482 s | 15,7k | 10 |
| `neural_max` nd=4 (auto em d6) | 0,008 s | **0,022 s** | 0,137 s | 3,7k | 15 |
| `neural_max` nd=5 (auto em d8) | 0,008 s | 0,019 s | **0,080 s** | 2,0k | 25 |

Leitura: com a rede nos plies certos, a **mesma profundidade custa 4,4x (d6) a
5,8x (d8) menos** que o alpha-beta, usando 15-25 inferencias (~6-10 ms de 80-460 ms).
Em profundidade 4 nao ha o que ganhar (a arvore ja e pequena). Consultar a rede em
plies demais volta a encarecer; consultar de menos (nd=2) e pior que o alpha-beta
em d8, porque a largura cresce justamente onde a rede poderia cortar.

Na Etapa 1 (com o teto por fase 3/4/6/8, mais caro) os ganhos medidos eram de
2,2x-2,4x; a calibracao em 12 posicoes e o `k=3` dobraram isso.

### Partidas da Etapa 1 (antes do k=3 e da cadeia simetrica)

Medidas com o teto por fase 3/4/6/8 e com a cadeia de capturas valendo **so** para
o `neural_max` -- por isso ficam aqui como registro da evolucao, e nao como
resultado final (os numeros validos sao os da Etapa 1.5, logo abaixo).

| Confronto | Placar (V-E-D) | Tempo total das IAs | Nos |
|---|---|---|---|
| `neural_max` d4 (nd auto) x `minimax` d4 | 3-1-0 | 0,7 s x 2,7 s | 14,5k x 105,6k |
| `neural_max` d4 (nd auto) x `alpha-beta` d4 | 3-1-0 | 0,8 s x 0,9 s | 14,5k x 28,1k |
| `neural_max` d4 **sem rede** (nd=0) x `minimax` d4 | 3-1-0 | 1,5 s x 2,7 s | 60,1k x 108,8k |
| `neural_max` d4 modo `order` x `minimax` d4 | 2-0-0 | 1,1 s x 1,7 s | 29,8k x 71,3k |
| `neural_max` d6 (nd auto) x `minimax` d6 | 2-0-0 | 2,9 s x 24,6 s | 106,4k x 934,8k |
| `neural_max` d6 (nd auto) x `alpha-beta` d6 | 2-0-0 | 2,6 s x 2,5 s | 106,4k x 90,6k |
| `neural_max` d8 x `alpha-beta` d6 | 1-1-0 | 60,3 s (0,56 s/lance) x 4,9 s (0,05 s/lance) | 3.150k x 185k |

Leitura:

* **a rede corta a arvore**: em d4, o mesmo resultado sai com 14,5k nos contra
  60,1k do `neural_max` sem rede -- **4x menos nos**. O ganho vem de
  podar/ordenar, nao de avaliar melhor.
* **profundidade 6 e o ponto doce**: `neural_max` vence na mesma profundidade
  gastando 8x menos tempo que o `minimax` (que nao poda).
* **profundidade 8 custa caro** contra d6 (11x mais tempo por lance).
* 2 partidas por confronto sao indicativas: a avaliacao e deterministica e a
  arena repete a mesma linha quando a abertura coincide.

## Arena: como medir

`Arena.py` joga partidas completas sem abrir janela, repetindo a logica de
`Checkers.main()` e de `cpu_play()` (mesmas regras, mesmos caches, mesma regra
de empate em 160 lances). A avaliacao e deterministica, entao duas partidas
iguais repetem os mesmos lances: use `--opening N` para sortear os N primeiros
lances (`--seed` muda o sorteio) e `--swap` para trocar as cores.

```powershell
.\.venv\Scripts\python.exe Arena.py --games 8 --swap --opening 4
.\.venv\Scripts\python.exe Arena.py --black-depth 8 --white-depth 6 --white-strategy alpha-beta
.\.venv\Scripts\python.exe Arena.py --budget 0.05 --swap --games 4      # mesmo tempo para as duas
.\.venv\Scripts\python.exe Arena.py --black-strategy neural_v0 --white-strategy alpha-beta
.\.venv\Scripts\python.exe Arena.py --neural-mode order                 # rede so ordena
.\.venv\Scripts\python.exe Arena.py --neural-depth 0                    # sem rede (ablacao)
.\.venv\Scripts\python.exe Arena.py --max-candidates 2                  # k agressivo
.\.venv\Scripts\python.exe Arena.py --solo-chains --verbose             # vies historico

.\.venv\Scripts\python.exe Benchmark.py                      # 12 posicoes em d6
.\.venv\Scripts\python.exe Benchmark.py --depth 8 --nd 4,5 --k 2,3,4
```

Cada partida imprime, por IA, tempo total, nos visitados, inferencias e a
profundidade media; o `Profiler.py` faz o mesmo para uma jogada isolada (com
`us/no` e o custo do forward). O `Benchmark.py` mede uma suite fixa de posicoes,
que e a base das tabelas de calibracao.

Historico (medido **antes** das correcoes das buscas e da Etapa 1, mantido como
referencia): `neural_max` x `minimax` em d4 dava 2-6-0 a 0,18 s/lance contra
0,04 s/lance, `--fair-chains` dava 0-8-0, e o `alpha-beta` bugado perdia 0-8.


## Etapa 1.5: fechamento do experimento

Cinco mudancas pequenas, todas medidas, e a versao original preservada:

| Alteracao | Onde | Por que |
|---|---|---|
| cadeia de capturas **simetrica** | `cpu_play` | a regra valia so para o `neural_max`: vantagem estrutural que invalidava a comparacao (`--solo-chains` reproduz o passado) |
| **sem inferencia** com 1 lance legal | `neural_candidates` | nao havia o que a rede decidir |
| **ordenacao classica** abaixo do `neural_depth` | `order_classic` | promocao/avanco/centro ordenam os nos profundos de graca |
| `neural_depth` e **k calibrados em 12 posicoes** | `Benchmark.py` | a Etapa 1 calibrara com a posicao inicial apenas |
| **orcamento de tempo igual** | `Arena.py --budget` | validar a proposta original: quem joga melhor com o mesmo relogio |
| **implementacao original preservada** | `legacy.py` (`neural_v0`) | documentar a evolucao com o mesmo protocolo de medida |

### Calibracao em posicoes variadas (`Benchmark.py`)

12 posicoes de auto-jogo (de 11x11 a 5x3 pecas, 0 a 5 damas), pretas jogando,
media por posicao. `vs alpha` = quantas vezes a busca neural e mais rapida na
**mesma profundidade**:

| configuracao | d6: tempo | d6: nos | d8: tempo | d8: nos | d8: inf | vs alpha (d8) |
|---|---|---|---|---|---|---|
| `alpha_beta` | 0,077 s | 2,8k | 0,505 s | 21,2k | 0 | 1,00x |
| neural nd=3, k=3 | 0,031 s | 0,8k | -- | -- | -- | -- |
| neural nd=4, k=3 | 0,019 s | 0,4k | 0,118 s | 3,7k | 11 | 4,3x |
| neural nd=5, k=3 | 0,016 s | 0,2k | **0,099 s** | 2,9k | 22 | **5,1x** |
| neural nd=5, k=4 | -- | -- | 0,119 s | 3,7k | 27 | 4,2x |
| neural nd=6, k=2 | -- | -- | 0,026 s | 0,5k | 23 | 19,2x |
| `neural_v0` d4 (original) | 0,042 s | 0,4k | -- | -- | 71 | -- |

Leitura: nas posicoes de meio de jogo o ganho e **maior** que na posicao inicial
(4x a 5x menos tempo contra 2,4x), porque a ramificacao e mais alta. `k` menor e
sempre mais rapido, mas custa qualidade (proximo bloco). O padrao adotado e
`k = 3` com `neural_depth` automatico.

### Ablacao da ordenacao classica (`order_classic`)

Nos 12 meios de jogo, sem a rede (`nd=0`, ou seja, so a ordenacao e a poda):

| d6 | 12 posicoes | posicao inicial |
|---|---|---|
| com ordenacao | **4,6k nos** | 11,9k nos |
| ordem natural do motor | 10,6k nos | **2,5k nos** |

| d8 | 12 posicoes | posicao inicial |
|---|---|---|
| com ordenacao | **78,0k nos** | 128,8k nos |
| ordem natural do motor | 260,9k nos | **26,9k nos** |

Ou seja: a heuristica (promocao/avanco/centro) vale 2,3x-3,3x nos meios de jogo e
atrapalha na abertura simetrica -- onde, no padrao do jogo, a rede cobre os
primeiros plies e a diferenca desaparece (3,7k x 4,6k nos em d8 com `nd=4`).

### Mesmo tempo para as duas IAs (`Arena.py --budget 0.05`, 4 partidas, cores trocadas)

Cada IA recebe 50 ms por lance e usa profundidade iterativa:

| Confronto | Placar (neural V-E-D) | Prof. media | s/lance | nos |
|---|---|---|---|---|
| `neural_max` (k=3/4) x `alpha-beta` | 1-2-1 | **6,5 x 5,3** | 0,03 x 0,05 | 179k x 442k |
| `neural_max` (k=2) x `alpha-beta` | **3-1-0** | **7,3 x 5,4** | 0,04 x 0,04 | 140k x 260k |
| `neural_max` x `minimax` | 2-1-1 | **6,3 x 4,2** | 0,03 x 0,09 | 130k x 595k |
| `neural_v0` (original) x `alpha-beta` | 0-3-1 | 2,7 x 4,4 | 0,15 x 0,08 | 294k x 848k |

### Mesma profundidade, k diferente (`--black-depth 6 --white-depth 6`, 4 partidas)

| k | Placar (neural V-E-D) | s/lance | nos |
|---|---|---|---|
| 2 | 0-2-2 | 0,01 x 0,06 | 34k x 428k |
| 3 | **2-2-0** | 0,01 x 0,11 | 67k x 905k |
| 4 | 0-3-1 | 0,02 x 0,09 | 84k x 881k |

### Respondendo as quatro perguntas

1. **A rede reduz o numero de nos?** Sim, e de forma estavel: 2,8k -> 0,4k (d6)
   e 21,2k -> 3,7k (d8) nas 12 posicoes; a ramificacao efetiva cai de ~3,5
   para ~2,7.
2. **A reducao compensa a inferencia?** Sim: 4x a 5x menos tempo na mesma
   profundidade com 11-27 inferencias por lance (~4-10 ms de 100-500 ms).
   O ponto de equilibrio e `neural_depth = prof//2 + 1`; mais que isso a
   inferencia volta a dominar.
3. **A reducao compromete a qualidade dos lances?** Nao de forma mensuravel em
   `k = 3` (2-2-0 contra o `alpha-beta` na mesma profundidade) e **sim** quando
   se aperta demais: `k = 2` perdeu 0-2-2 na mesma profundidade. Ou seja, podar
   custa qualidade, e o que paga a conta e converter a economia em profundidade.
4. **Com o mesmo tempo, a rede joga melhor?** Sim, e essa e a resposta que fecha
   o projeto: com 50 ms por lance a busca neural chega **1,2 a 1,9 ply mais
   fundo** que as classicas e soma 6V-4E-2D em 12 partidas (67%), enquanto a
   versao **original** (`neural_v0`), no mesmo orcamento, chega a 2,7 ply e
   perde 0-3-1.

### Limitacoes deste fechamento

* 4 partidas por confronto, avaliacao deterministica: os placares de partidas
  sao **indicativos**; as medidas de custo (12 posicoes) sao mais firmes.
* sem deteccao de repeticao nem tabela de transposicao: parte dos jogos termina
  no limite de 160 lances, e a profundidade iterativa nao aproveita o resultado
  do nivel anterior (nao ha PV/TT), o que subestima as duas IAs por igual.
* a `evaluate()` classica e fraca (material + avanco + dama na borda): "mais
  profundidade" nao significa "forca absoluta".
* o `k` do benchmark e achatado (mesmo teto em todas as fases) e a suite tem as
  pretas jogando em todas as posicoes.
* nenhuma rede foi retreinada: mede-se o que os pesos atuais permitem.


## Manutencao realizada

Correcoes de comportamento:

* **dados**: `Controlador.py` nao encontrava o dataset (abria `data_input_i.txt`
  no diretorio atual, mas os arquivos ficam em `data/`). Agora
  `DataBase.resolve_data_path` procura na raiz e em `data/`.
* **dataset corrompido**: `DataBase.get_board` gravava apenas plies pares e so
  quando ja havia dama no tabuleiro -- os arquivos de indice impar saiam 100%
  zerados (~metade do dataset). Agora todos os plies sao gravados e amostras com
  rotulo vazio sao descartadas. Alem disso o array temporario usa `nb_matchs`
  (era `20000` fixo: ~400 MB por array).
* **treino**: callbacks monitoravam `val_lost`/`val_acc` (inexistentes no Keras
  2) e o `EarlyStopping` nunca era aplicado; a avaliacao usava `steps=1`
  (media de 1 lote). Tudo corrigido; `np.r_` dentro do laco virou pre-alocacao.
* **jogo**: mensagem de vitoria comparava string com objeto (`player.color ==
  white`); `avail_moves(board, turn)` usava a vez global; o modo `neural_max`
  usava a rede sem espelhar o tabuleiro das brancas; a regra de continuacao da
  captura dependia de um global `jump` escrito pela ultima chamada da busca.
* **heuristica**: `piece_rank` e `edge_king` estavam anulados (`black = black`)
  e `evaluate` aplicava ruido aleatorio, deixando a busca inconsistente. Agora a
  avaliacao e deterministica (ruido opcional via `Checkers.EVAL_NOISE`).
* **buscas classicas** (`alpha_beta`, `negamax`, `negascout`): o lado a jogar era
  trocado **dentro** do laco de lances, entao o filho 0 era buscado pelo
  adversario, o filho 1 voltava a ser buscado por quem acabou de jogar, e assim
  por diante -- metade da arvore saia com a cor errada (`alpha_beta` devolvia
  +12,0 onde o `minimax` devolvia -4,0 na posicao inicial). Agora o lado e
  calculado uma vez por no, `alpha_beta` avalia as folhas na perspectiva da raiz
  e usa a paridade de `ply` para max/min (nao o global `turn`). Depois do
  conserto as quatro buscas devolvem o mesmo valor/lance na posicao inicial.
* **`best_move`**: era um global escrito so quando o valor do no raiz superava o
  alfa inicial (-10000); se nenhum lance melhorasse, `cpu_play` reaproveitava o
  lance do turno anterior. Agora `cpu_play` zera `best_move` antes da busca,
  as buscas gravam o primeiro lance avaliado e o resultado e validado contra as
  jogadas legais (cai para o primeiro lance legal se nao estiver na lista).
* **imports**: removidos `numpy.distutils`/`numpy.lib.function_base` (quebravam
  com numpy 2.x) e `matplotlib` (nao usado); o TensorFlow e importado de forma
  preguicosa em `NN.py`, e o carregamento dos pesos saiu do topo do modulo.
* **cadeia de capturas** (Etapa 1.5): a continuacao existia apenas no
  `neural_max`, o que dava a ele uma vantagem de regra sobre os classicos. Agora
  vale para todas as estrategias; `Arena.py --solo-chains` reproduz o passado.
* **`neural_max`**: virou minimax **com poda alpha-beta**, com `neural_depth`
  (a rede so entra nos primeiros plies), `k` calibrado, corte por confianca,
  atalho para lance unico e ordenacao classica nos niveis profundos. A versao
  original ficou preservada em `legacy.py` (estrategia `neural_v0`).
* **inferencia**: forward em NumPy (`NN.NumpyModel`) le os pesos do `.hdf5` com
  h5py -- 4x mais rapido que o Keras e sem TensorFlow em tempo de jogo.
* **empacotamento**: `Checkers.spec` apontava para um caminho de 2019 e nao
  incluia a imagem/fonte; os caminhos agora usam `sys._MEIPASS` quando congelado.

Desempenho (medido nesta maquina, mesma posicao):

| Operacao | Antes | Depois | Ganho |
|---|---|---|---|
| `avail_moves` (1 posicao) | 3,07 ms | 0,038 ms (0,008 ms com cache) | **80x** (363x) |
| `alpha_beta` profundidade 4 | 0,71 s | 0,04 s | **20x** |
| inferencia da rede / posicao | 34,1 ms | 1,66 ms | **20x** |
| leitura de 1 arquivo de dados | 0,030 s | 0,010 s (cache `.npy`) | **3x** |

De onde vem: `copy_board` no lugar de `deepcopy` (com promocao criando um
`Piece` novo em vez de mutar o existente), cache de jogadas legais e de
inferencia, verificacao rapida de "existe inimigo adjacente" antes de tentar
capturas, e chamada direta do modelo em vez de `model.predict`.

## Limitacoes conhecidas / proximos passos

* A continuacao da cadeia de capturas agora vale para **todas** as estrategias
  (Etapa 1.5). `Arena.py --solo-chains` reproduz o vies antigo, em que so o
  `neural_max` continuava a cadeia.
* `Controlador.py` retreina apenas a rede 0 (`REDES = (0,)`); a rede 1
  (`training_2/`) tem pesos, mas nao e retreinada. Alem disso ha um arquivo
  duplicado `training_2/cp.mdl_wts.hdf5 ww`.
* `data/` e `training_*/` estao versionados no git (~1,3 GB de texto). O ideal e
  mover para `.npz`/release e tirar do repositorio (o `.gitignore` ja ignora os
  caches `.npy` e checkpoints novos).
* O dataset atual foi gerado pelo gerador antigo: os arquivos de indice impar e
  os de 16000 amostras (`41..79`) continuam zerados/parciais. Rode
  `DataBase.get_board` para regenerar.
* A rede nao avalia posicoes: ela escolhe/ordena candidatos. O ganho medido e de
  **eficiencia** (4x-5x menos tempo na mesma profundidade, ~+1,5 ply no mesmo
  tempo), nao de qualidade de avaliacao.
* Nao ha poda de transposicoes nem deteccao de repeticao: o cache atual e apenas
  de posicoes ja avaliadas, e a profundidade iterativa (`--budget`) recomputa os
  niveis anteriores por inteiro.
* Fora do escopo deste fechamento (de proposito): tabela de transposicao,
  busca de quiescencia, cabeca de valor na rede, MCTS e retreino.
