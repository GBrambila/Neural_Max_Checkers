"""Benchmark das buscas numa suite FIXA de posicoes (calibra neural_depth e k).

    python Benchmark.py                       # suite completa, profundidade 6
    python Benchmark.py --depth 8             # outra profundidade
    python Benchmark.py --nd 2,3,4,5 --k 4,8  # grade de configuracoes
    python Benchmark.py --repeat 2 --verbose  # 2 medidas por posicao, linha a linha

Por que existe: a Etapa 1 calibrou `neural_depth` com a posicao inicial, que e
uma posicao so. Esta suite usa 12 posicoes de auto-jogo (de 11x11 a 5x3 pecas,
0 a 5 damas), sempre com as pretas jogando, e mede tempo, nos e inferencias de
cada configuracao -- assim a conclusao nao depende de uma posicao unica.

Como ler: `vs alpha-beta` e a razao de tempo na MESMA profundidade
(>1 = a busca neural gasta menos tempo). `nos/pos` e a media de nos visitados;
`b_eff` estima a ramificacao efetiva (`nos ** (1/profundidade)`).

`--k` troca o teto por fase por um valor fixo ("k achatado"), para isolar o
efeito do tamanho da lista de candidatos; o piso (`NEURAL_MIN_MOVES`) e o corte
por confianca (`NEURAL_CONFIDENCE`) continuam valendo.

`neural_v0` e a implementacao original (`legacy.py`) medida com o mesmo
protocolo -- ela nao tem `neural_depth` nem poda, entao roda em profundidade
menor (`--legacy-depth`) para caber no tempo.
"""

import argparse
import os
import sys
import time

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # precisa vir antes do pygame

import numpy as np

import Checkers
import legacy
import NN

# Suite fixa: 12 posicoes de auto-jogo (minimax d2, aberturas variadas).
# Formato: 8 linhas de 8 casas separadas por '/', com '.', 'b', 'w', 'B', 'W'.
POSITIONS = [
    '.b...b.b/b...b.b./.b...b../b.w...b./...w.b.w/..w...../...w.w.w/w.w.w.w.',  # 11 x 11, 0 damas
    '.b.b.b.b/..b...b./...b.b.b/w.b...../.w.b.w.w/......../.w...w.w/w.w.w.w.',  # 11 x 11, 0 damas
    '.....b.b/....b.../.....b.b/....b.../.w.w.b.b/b...b.../.....w.w/w.w.w.w.',  # 10 x  8, 0 damas
    '.b...b.b/b...b.../...b.b.b/......../...w.b.b/b......./.w.w.w.w/w.w.w.w.',  # 11 x  9, 0 damas
    '.b.b.b.b/b......./...b...b/..b.b.../.w....../w...w.../.....w.w/w.w.w.w.',  #  9 x  9, 0 damas
    '.......b/......b./.....W.b/......../...w.b../b.b.b.b./.......w/w.w.w.w.',  #  8 x  7, 1 dama
    '...W.b.b/......b./.....b.w/......../...b...w/b...b.b./.w...w.b/..w...w.',  #  9 x  7, 1 dama
    '.b.b.W.b/w.....W./.w...w../......W./......../....B.../.....b.b/....B.w.',  #  7 x  7, 5 damas
    '......../......../......../......W./.....b.b/w.b...b./...b...w/w...w.w.',  #  5 x  6, 1 dama
    '.....b../b...b.W./...b...w/......w./.......w/..b...../......../..B...B.',  #  7 x  4, 3 damas
    '......../......W./.......w/..W...b./......../....b.../......../..B.B.B.',  #  5 x  3, 5 damas
    '.b....../w.W.W.../...w..../......../......../......B./.......b/....B.B.',  #  5 x  4, 5 damas
]

SYMBOLS = {'.': None, 'b': ('black', False), 'w': ('white', False),
           'B': ('black', True), 'W': ('white', True)}


def parse_board(text):
    """Texto da suite -> tabuleiro de Piece (valida o formato)."""
    rows = text.split('/')
    if len(rows) != 8 or any(len(row) != 8 for row in rows):
        raise ValueError('posicao invalida: %r' % text)
    board = []
    for row in rows:
        line = []
        for char in row:
            kind = SYMBOLS[char]
            line.append(0 if kind is None else Checkers.Piece(kind[0], kind[1]))
        board.append(line)
    return board


def serialize_board(board):
    """Tabuleiro de Piece -> texto da suite (usado nos testes)."""
    reverse = {value: key for key, value in SYMBOLS.items() if value is not None}
    rows = []
    for m in range(8):
        rows.append(''.join('.' if board[m][n] == 0
                            else reverse[(board[m][n].color, board[m][n].king)]
                            for n in range(8)))
    return '/'.join(rows)


def measure(board, runner, repeat=1):
    """Roda a busca 'repeat' vezes e devolve (segundos, nos, inferencias)."""
    elapsed = 0.0
    nodes = inferences = 0
    for _ in range(repeat):
        Checkers.clear_caches()          # cada medida sem cache de jogadas
        Checkers.reset_stats()
        board_copy = Checkers.copy_board(board)
        Checkers.best_move = None
        Checkers.turn = 'black'
        # as buscas classicas leem a profundidade dos jogadores globais
        Checkers.black = runner.player
        Checkers.white = runner.player
        started = time.perf_counter()
        runner(board_copy)
        elapsed += time.perf_counter() - started
        stats = Checkers.get_stats()
        nodes += stats['nodes']
        inferences += stats['inferences']
    return elapsed / repeat, nodes / repeat, inferences / repeat


def alpha_beta_runner(depth):
    player = Checkers.init_player('cpu', 'black', 'alpha-beta', depth)

    def run(board):
        Checkers.alpha_beta('black', board, 0, -10000, +10000)
    run.player = player
    return run


def neural_runner(depth, neural_depth, cap, mode='prune'):
    """Busca neural com teto de candidatos fixo em 'cap' (k achatado)."""
    player = Checkers.init_player('cpu', 'black', 'neural_max', depth,
                                  neural_depth=neural_depth, neural_mode=mode)

    def run(board):
        previous = Checkers.NEURAL_MAX_MOVES
        Checkers.NEURAL_MAX_MOVES = (cap, cap, cap, cap)
        try:
            Checkers.neural_max(board, player, 0)
        finally:
            Checkers.NEURAL_MAX_MOVES = previous
        NN.turn = NN.turn + 1
    run.player = player
    return run


def legacy_runner(depth):
    """Implementacao original: sem poda, sem neural_depth, k fixo por fase."""
    player = Checkers.init_player('cpu', 'black', 'neural_v0', depth)

    def run(board):
        legacy.neural_max(board, player, 0)
        NN.turn = NN.turn + 1
    run.player = player
    return run


def evaluate_config(label, runner, positions, repeat, turn, verbose):
    """Mede uma configuracao na suite inteira."""
    NN.turn = turn                       # fase da rede (model/model2) fixa
    total_time = total_nodes = total_inferences = 0.0
    for index, text in enumerate(positions):
        board = parse_board(text)
        elapsed, nodes, inferences = measure(board, runner, repeat)
        total_time += elapsed
        total_nodes += nodes
        total_inferences += inferences
        if verbose:
            print('      pos. %2d: %7.3f s | %6.1fk nos | %5d inf'
                  % (index + 1, elapsed, nodes / 1000.0, inferences))
    count = float(len(positions))
    return {'label': label, 'time': total_time / count,
            'nodes': total_nodes / count, 'inferences': total_inferences / count}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Benchmark das buscas por posicao')
    parser.add_argument('--depth', type=int, default=6, help='profundidade (padrao 6)')
    parser.add_argument('--nd', default='2,3,4,5',
                        help='valores de neural_depth a testar')
    parser.add_argument('--k', default='4,8', help='tetos de candidatos a testar')
    parser.add_argument('--repeat', type=int, default=1,
                        help='medidas por posicao (usar >1 para amenizar ruido)')
    parser.add_argument('--turn', type=int, default=20,
                        help='NN.turn fixo (>=14 usa a rede model2; padrao 20)')
    parser.add_argument('--legacy-depth', type=int, default=4,
                        help='profundidade da implementacao original (lenta); 0 desliga')
    parser.add_argument('--positions', type=int, default=len(POSITIONS),
                        help='quantas posicoes usar (as primeiras da suite)')
    parser.add_argument('--verbose', action='store_true', help='linha por posicao')
    args = parser.parse_args(argv)

    if not Checkers.load_models():
        print('redes neurais indisponiveis: nada a comparar')
        return 1

    positions = POSITIONS[:args.positions]
    print('suite: %d posicoes | profundidade %d | NN.turn=%d | %s'
          % (len(positions), args.depth, args.turn,
             type(Checkers.model).__name__))

    results = []
    baseline = 'alpha_beta d%d' % args.depth
    results.append(evaluate_config(baseline, alpha_beta_runner(args.depth),
                                   positions, args.repeat, args.turn, args.verbose))
    for neural_depth in (int(value) for value in args.nd.split(',')):
        for cap in (int(value) for value in args.k.split(',')):
            label = 'neural nd=%d k=%d' % (neural_depth, cap)
            runner = neural_runner(args.depth, neural_depth, cap)
            results.append(evaluate_config(label, runner, positions, args.repeat,
                                           args.turn, args.verbose))
    if args.legacy_depth:
        label = 'neural_v0 d%d (original)' % args.legacy_depth
        results.append(evaluate_config(label, legacy_runner(args.legacy_depth),
                                       positions, args.repeat, args.turn,
                                       args.verbose))

    reference = results[0]['time']
    print('\n%-28s %9s %10s %9s %8s %6s'
          % ('configuracao', 'tempo/pos', 'nos/pos', 'inf/pos', 'vs alpha', 'b_eff'))
    for result in results:
        ratio = reference / result['time'] if result['time'] else 0.0
        branching = (result['nodes'] ** (1.0 / args.depth)) if result['nodes'] else 0.0
        print('%-28s %8.3f s %9.1fk %9.0f %7.2fx %6.2f'
              % (result['label'], result['time'], result['nodes'] / 1000.0,
                 result['inferences'], ratio, branching))
    return 0


if __name__ == '__main__':
    sys.exit(main())
