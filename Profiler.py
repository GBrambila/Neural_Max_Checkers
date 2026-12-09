"""Benchmark/profiler das partes quentes do jogo (regras + busca).

    python Profiler.py              # tempos de referencia
    python Profiler.py --profile    # relatorio cumulativo do cProfile

Nao abre janela: o SDL roda em modo 'dummy', entao funciona em qualquer
terminal. Alem do tempo, cada busca reporta nos visitados e inferencias da rede,
o que da o custo por no e o custo por inferencia (a base para decidir quantos
nos podem consultar a rede).
"""

import cProfile
import os
import pstats
import sys
import time

import numpy as np

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # precisa vir antes do pygame

import Checkers
import NN


def measure(function, *args):
    """Roda a busca e devolve (segundos, estatisticas)."""
    Checkers.clear_caches()          # mede o custo sem cache de jogadas
    Checkers.reset_stats()
    start = time.perf_counter()
    function(*args)
    elapsed = time.perf_counter() - start
    return elapsed, Checkers.get_stats()


def bench_rules(repetitions=20):
    """Tempo medio para listar as jogadas legais de uma posicao."""
    board = Checkers.init_board()
    start = time.perf_counter()
    for _ in range(repetitions):
        Checkers.clear_caches()          # mede o custo sem cache
        Checkers.avail_moves(board, 'black')
    return (time.perf_counter() - start) / repetitions


def bench_alpha_beta(depth=4):
    """Tempo de uma jogada completa com alpha-beta."""
    board = Checkers.init_board()
    Checkers.black = Checkers.init_player('cpu', 'black', 'alpha-beta', depth)
    Checkers.white = Checkers.init_player('cpu', 'white', 'alpha-beta', depth)
    Checkers.turn = 'black'
    return measure(Checkers.alpha_beta, 'black', board, 0, -10000, 10000)


def bench_neural(depth=4, turn=0, mode='prune', neural_depth=2):
    """Tempo de uma jogada com neural_max na posicao inicial.

    'turn' e o NN.turn (jogadas ja feitas pela rede) e define a fase/teto de
    candidatos; 'neural_depth' limita em que plies a rede e consultada.
    """
    if not Checkers.load_models():
        return None
    board = Checkers.init_board()
    Checkers.black = Checkers.init_player('cpu', 'black', 'neural_max', depth,
                                          neural_depth=neural_depth,
                                          neural_mode=mode)
    Checkers.white = Checkers.init_player('cpu', 'white', 'minimax', depth)
    Checkers.turn = 'black'
    Checkers.NN.turn = turn
    Checkers.best_move = None
    return measure(Checkers.neural_max, board, Checkers.black, 0)


def bench_forward(repetitions=200):
    """Custo medio de um forward da rede (a inferencia em si)."""
    if not Checkers.load_models():
        return None
    batch = np.zeros((1, NN.BOARD_ROWS, NN.BOARD_COLS), dtype='float32')
    for _ in range(10):                      # aquecimento
        Checkers.model(batch, training=False)
    start = time.perf_counter()
    for _ in range(repetitions):
        Checkers.model(batch, training=False)
    return (time.perf_counter() - start) / repetitions


def report(label, result):
    """Uma linha de resultado, com custo por no."""
    if result is None:
        print('%-44s indisponivel' % label)
        return
    elapsed, stats = result
    nodes = max(1, stats['nodes'])
    line = '%-44s %7.3f s | %6.1fk nos | %5.1f us/no | %4d inf' % (
        label, elapsed, nodes / 1000.0, 1e6 * elapsed / nodes, stats['inferences'])
    print(line)


def main(argv):
    print('tensorflow disponivel: %s' % Checkers.NN.TF_AVAILABLE)
    print('avail_moves (media de 20 execucoes): %.2f ms' % (bench_rules() * 1000))
    forward = bench_forward()
    if forward:
        print('forward da rede (%s): %.1f us' % (type(Checkers.model).__name__,
                                                  1e6 * forward))

    for depth in (4, 6, 8):
        report('alpha_beta prof. %d' % depth, bench_alpha_beta(depth))

    for depth in (4, 6):
        for turn in (0, 25):
            report('neural_max prune prof. %d (NN.turn=%2d, nd=2)' % (depth, turn),
                   bench_neural(depth, turn, 'prune', 2))
    report('neural_max order prof. 4 (NN.turn=25, nd=2)',
           bench_neural(4, 25, 'order', 2))
    report('neural_max prune prof. 6 (NN.turn=25, nd=0)',
           bench_neural(6, 25, 'prune', 0))

    if '--profile' in argv:
        profiler = cProfile.Profile()
        profiler.enable()
        bench_neural(4, 25, 'prune', 2)
        profiler.disable()
        pstats.Stats(profiler).sort_stats('cumulative').print_stats(15)


if __name__ == '__main__':
    main(sys.argv[1:])
