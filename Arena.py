"""Partidas headless: neural_max x estrategias classicas (forca, tempo e nos).

    python Arena.py                                   # 2 partidas neural_max x minimax
    python Arena.py --games 8 --swap --opening 4      # 8 partidas com abertura sorteada
    python Arena.py --budget 0.15 --swap --games 4    # 0,15 s por lance (mesmo tempo p/ os dois)
    python Arena.py --black-strategy neural_v0        # a implementacao ORIGINAL (legacy.py)
    python Arena.py --solo-chains                     # vies historico: so o neural segue a cadeia

Nao abre janela (SDL 'dummy'). A partida reproduz o laco de Checkers.main() e a
logica de Checkers.cpu_play(), entao o resultado reflete o jogo de verdade --
inclusive a continuacao da cadeia de capturas, que desde a Etapa 1.5 vale para
todas as estrategias (use --solo-chains para reproduzir os numeros antigos).

Com --budget S, cada IA recebe S segundos por lance e usa busca de
profundidade iterativa: roda profundidades crescentes e fica com o ultimo
resultado concluido dentro do prazo. E a comparacao de "mesmo tempo
disponivel", que e a proposta original do projeto.

Como a avaliacao e deterministica, duas partidas iguais repetem os mesmos
lances; use --opening N para sortear os N primeiros lances e variar as
posicoes (--seed muda o sorteio).

Saida por partida: resultado, tempo, nos, inferencias e profundidade media de
cada IA. No fim: placar e medias.
"""

import argparse
import os
import random
import sys
import time

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')  # precisa vir antes do pygame

import Checkers
import legacy
import NN

STRATEGIES = ('minimax', 'negascout', 'negamax', 'alpha-beta', 'neural_max',
              'neural_v0')
NEURAL_STRATEGIES = ('neural_max', 'neural_v0')
PHASE_LIMITS = (5, 14, 24)       # os mesmos cortes de neural_candidates


def search(player, board):
    """Executa a busca da estrategia do jogador (mesma escolha de cpu_play)."""
    Checkers.clear_caches()          # caches valem apenas para esta jogada
    Checkers.turn = player.color     # alpha_beta usa a vez global
    Checkers.best_move = None

    strategy = player.strategy
    if strategy == 'minimax':
        Checkers.minimax(board, player, 0)
    elif strategy == 'negascout':
        Checkers.negascout(board, 0, -10000, +10000, player.color)
    elif strategy == 'negamax':
        Checkers.negamax(board, 0, -10000, +10000, player.color)
    elif strategy == 'neural_v0':            # implementacao original (legacy.py)
        legacy.neural_max(board, player, 0)
        NN.turn = NN.turn + 1
    elif strategy == 'neural_max':
        Checkers.neural_max(board, player, 0)
        NN.turn = NN.turn + 1
    else:
        Checkers.alpha_beta(player.color, board, 0, -10000, +10000)

    return Checkers.best_move


def search_with_budget(player, board, budget, max_depth=None):
    """Profundidade iterativa: devolve (lance, profundidade concluida).

    Roda profundidades crescentes enquanto o orcamento de tempo permitir; um
    nivel que nao termina dentro do prazo e descartado (vale o anterior).
    """
    original = player.ply_depth
    step = 2 if original % 2 == 0 else 1
    deepest = max_depth or max(original, step)
    best, reached = None, 0
    deadline = time.perf_counter() + budget
    last_cost = 0.0
    depth = step
    try:
        while depth <= deepest:
            # estima o custo do nivel seguinte (ramificacao ~3x) para nao estourar
            if last_cost and time.perf_counter() + 3.0 * last_cost > deadline:
                break
            player.ply_depth = depth
            if player.neural_depth_auto: # a rede acompanha a profundidade
                player.neural_depth = min(Checkers.NEURAL_DEPTH_MAX, depth // 2 + 1)
            started = time.perf_counter()
            move = search(player, board)
            last_cost = time.perf_counter() - started
            if time.perf_counter() > deadline: # estourou o prazo: descarta este nivel
                break
            if move:
                best, reached = move, depth
            depth += step
    finally:
        player.ply_depth = original
    return best, reached


def legal_moves(board, color):
    return [tuple(int(v) for v in move) for move in Checkers.avail_moves(board, color)]


def choose_move(player, board, log=None, budget=None, max_depth=None):
    """Jogada da busca (com orcamento de tempo, se pedido), com o mesmo
    caminho de 'sem jogada' de cpu_play."""
    Checkers.reset_stats()           # instrumentacao por lance
    started = time.perf_counter()
    depth = player.ply_depth
    if budget:
        best, depth = search_with_budget(player, board, budget, max_depth)
        if best is None:             # nada coube no prazo: faz uma busca normal
            best = search(player, board)
            depth = player.ply_depth
    else:
        best = search(player, board)
    elapsed = time.perf_counter() - started
    stats = Checkers.get_stats()

    moves = legal_moves(board, player.color)
    if not moves:                    # sem jogadas legais: perdeu
        return None, elapsed, False, stats, depth

    if best is None:                 # busca sem gravar jogada
        fallback = moves[0]
        if log:
            log('    aviso: busca nao devolveu jogada (%s); usando %s'
                % (player.strategy, fallback))
        return fallback, elapsed, True, stats, depth

    move = tuple(int(v) for v in (best[0][0], best[0][1], best[1][0], best[1][1]))
    if move not in moves:            # jogada ilegal: usa a primeira legal
        if log:
            log('    aviso: jogada ilegal de %s %s; usando %s'
                % (player.strategy, move, moves[0]))
        return moves[0], elapsed, True, stats, depth
    return move, elapsed, False, stats, depth


def phase_of(index):
    """Fase da partida (0..3) para a n-esima jogada de uma cor."""
    for slot, limit in enumerate(PHASE_LIMITS):
        if index < limit:
            return slot
    return len(PHASE_LIMITS)


def empty_counters():
    return {'times': 0.0, 'moves': 0, 'nodes': 0, 'inferences': 0,
            'evaluations': 0, 'depths': 0, 'phase_times': [0.0] * 4,
            'phase_moves': [0] * 4}


def play_game(black, white, max_moves=160, solo_chains=False, log=None,
              verbose=False, opening=0, seed=0, budget=None, max_depth=None):
    """Uma partida completa. Devolve um dicionario com resultado e contadores.

    'solo_chains' reproduz o vies antigo (so a estrategia neural continua a
    cadeia de capturas); por padrao a regra vale para as duas IAs, como no jogo.
    'budget' (segundos por lance) liga a busca de profundidade iterativa.
    """
    # negamax/negascout/alpha_beta leem a profundidade do modulo (nao do player),
    # entao os globais precisam apontar para os jogadores desta partida.
    Checkers.black = black
    Checkers.white = white

    board = Checkers.init_board()
    Checkers.move_limit[0] = max_moves
    Checkers.move_limit[1] = 0
    Checkers.turn = 'black'
    Checkers.clear_caches()
    NN.turn = 0                      # NN.turn escolhe a rede usada

    counters = {'black': empty_counters(), 'white': empty_counters()}
    fallbacks = 0
    plies = 0

    def keeps_chain(strategy):
        """A cadeia de capturas continua para esta estrategia?"""
        return (not solo_chains) or strategy in NEURAL_STRATEGIES

    def apply_move(move, color, keep_chain):
        """Aplica o lance e decide de quem e a vez (regra da cadeia do jogo)."""
        moves = Checkers.avail_moves(board, color)
        Checkers.make_sequential_move(
            moves, ((move[0], move[1]), (move[2], move[3])), board)
        chain = (Checkers.neural_check_four(move, Checkers.copy_board(board))
                 and Checkers.has_jumps(board, color))
        if not (chain and keep_chain):
            Checkers.turn = 'white' if color == 'black' else 'black'
        return chain

    def result(winner):
        return {'winner': winner, 'plies': plies, 'counters': counters,
                'fallbacks': fallbacks}

    # abertura sorteada: varia as posicoes sem depender da avaliacao
    rng = random.Random(seed)
    for _ in range(opening):
        color = Checkers.turn
        moves = Checkers.avail_moves(board, color)
        if len(moves) == 0:
            break
        strategy = (black if color == 'black' else white).strategy
        apply_move(tuple(int(v) for v in moves[rng.randrange(len(moves))]),
                   color, keeps_chain(strategy))
        plies += 1

    while True:
        black_pieces, white_pieces = Checkers.end_game(board)
        if white_pieces == 0:
            return result('black')
        if black_pieces == 0:
            return result('white')
        if Checkers.move_limit[1] >= max_moves:
            return result('draw')

        player = black if Checkers.turn == 'black' else white
        move, elapsed, used_fallback, stats, depth = choose_move(
            player, board, log, budget, max_depth)
        fallbacks += int(used_fallback)
        if move is None:             # sem jogada legal
            return result('white' if player.color == 'black' else 'black')

        data = counters[player.color]
        slot = phase_of(data['moves'])
        data['times'] += elapsed
        data['nodes'] += stats['nodes']
        data['inferences'] += stats['inferences']
        data['evaluations'] += stats['evaluations']
        data['depths'] += depth
        data['phase_times'][slot] += elapsed
        data['phase_moves'][slot] += 1
        data['moves'] += 1

        if verbose and log:
            log('    lance %3d: %-5s %-10s %d,%d-%d,%d em %.3f s (prof. %d, '
                '%d nos, %d inf)'
                % (plies + 1, player.color, player.strategy,
                   move[0], move[1], move[2], move[3], elapsed, depth,
                   stats['nodes'], stats['inferences']))

        # captura em cadeia: a mesma regra para as duas IAs (salvo --solo-chains)
        apply_move(move, player.color, keeps_chain(player.strategy))
        plies += 1


def describe(player):
    text = '%s (%s, prof. %d)' % (player.strategy, player.color, player.ply_depth)
    if player.strategy in NEURAL_STRATEGIES:
        text += ' nd=%d %s' % (player.neural_depth, player.neural_mode)
    return text


def apply_neural_config(args):
    """Sobrepole as constantes de Checkers com as opcoes da linha de comando."""
    if args.neural_mode:
        Checkers.NEURAL_MODE = args.neural_mode
    if args.neural_depth is not None:
        Checkers.NEURAL_DEPTH = args.neural_depth
    if args.min_moves is not None:
        Checkers.NEURAL_MIN_MOVES = args.min_moves
    if args.confidence is not None:
        Checkers.NEURAL_CONFIDENCE = None if args.confidence < 0 else args.confidence
    if args.rank_penalty is not None:
        Checkers.NEURAL_RANK_PENALTY = args.rank_penalty
    if args.max_candidates:
        Checkers.NEURAL_MAX_MOVES = (args.max_candidates,) * 4


def neural_summary():
    return ('neural: modo %s, neural_depth %d, min %d, teto %s, confianca %s, '
            'penalidade %s | forward %s'
            % (Checkers.NEURAL_MODE, Checkers.NEURAL_DEPTH,
               Checkers.NEURAL_MIN_MOVES, Checkers.NEURAL_MAX_MOVES,
               Checkers.NEURAL_CONFIDENCE, Checkers.NEURAL_RANK_PENALTY,
               type(Checkers.model).__name__))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Partidas neural_max x classicas')
    parser.add_argument('--games', type=int, default=2, help='numero de partidas')
    parser.add_argument('--black-strategy', default='neural_max', choices=STRATEGIES)
    parser.add_argument('--white-strategy', default='minimax', choices=STRATEGIES)
    parser.add_argument('--black-depth', type=int, default=4)
    parser.add_argument('--white-depth', type=int, default=4)
    parser.add_argument('--max-moves', type=int, default=160,
                        help='lances antes de declarar empate (padrao do jogo: 160)')
    parser.add_argument('--swap', action='store_true',
                        help='troca as cores a cada partida (reduz vies de cor)')
    parser.add_argument('--solo-chains', action='store_true',
                        help='vies historico: so a estrategia neural continua a cadeia '
                             'de capturas (padrao: vale para as duas)')
    parser.add_argument('--fair-chains', action='store_true',
                        help='aceito por compatibilidade: cadeia simetrica ja e o padrao')
    parser.add_argument('--budget', type=float,
                        help='segundos por lance (profundidade iterativa); '
                             'da o mesmo tempo para as duas IAs')
    parser.add_argument('--max-depth', type=int, default=12,
                        help='teto da profundidade iterativa (padrao 12)')
    parser.add_argument('--verbose', action='store_true',
                        help='imprime cada lance com tempo e nos')
    parser.add_argument('--opening', type=int, default=0,
                        help='lances iniciais sorteados (varia as posicoes)')
    parser.add_argument('--seed', type=int, default=1,
                        help='semente do sorteio da abertura')
    parser.add_argument('--neural-mode', choices=('prune', 'order'),
                        help="'prune' = top-k da rede | 'order' = largura total ordenada")
    parser.add_argument('--neural-depth', type=int,
                        help='plies em que a rede e consultada (0 = sem rede; '
                             'omitido = automatico)')
    parser.add_argument('--min-moves', type=int,
                        help='piso de candidatos por no (padrao %d)'
                        % Checkers.NEURAL_MIN_MOVES)
    parser.add_argument('--confidence', type=float,
                        help='corte por confianca (fracao do p_max; < 0 desliga)')
    parser.add_argument('--rank-penalty', type=float,
                        help='desconto por posto na lista da rede (0 desliga)')
    parser.add_argument('--max-candidates', type=int,
                        help='teto fixo de candidatos por no (k achatado)')
    args = parser.parse_args(argv)

    apply_neural_config(args)

    if not Checkers.load_models():
        print('redes neurais indisponiveis: nada a comparar')
        return 1

    scores = {}
    totals = {}
    games = 0
    start_all = time.perf_counter()

    for game in range(args.games):
        swap = args.swap and game % 2 == 1
        black_strategy = args.white_strategy if swap else args.black_strategy
        black_depth = args.white_depth if swap else args.black_depth
        white_strategy = args.black_strategy if swap else args.white_strategy
        white_depth = args.black_depth if swap else args.white_depth

        black = Checkers.init_player('cpu', 'black', black_strategy, black_depth)
        white = Checkers.init_player('cpu', 'white', white_strategy, white_depth)

        print('partida %d: pretas %s x brancas %s (abertura %d lances)'
              % (game + 1, describe(black), describe(white), args.opening))
        started = time.perf_counter()
        report = play_game(black, white, max_moves=args.max_moves,
                           solo_chains=args.solo_chains, log=print,
                           verbose=args.verbose, opening=args.opening,
                           seed=args.seed + game, budget=args.budget,
                           max_depth=args.max_depth)
        elapsed = time.perf_counter() - started
        games += 1
        winner = report['winner']

        for player in (black, white):
            key = player.strategy
            data = report['counters'][player.color]
            line = scores.setdefault(key, {'vitorias': 0, 'derrotas': 0, 'empates': 0})
            total = totals.setdefault(key, empty_counters())
            for field in ('times', 'moves', 'nodes', 'inferences', 'evaluations',
                          'depths'):
                total[field] += data[field]
            for slot in range(4):
                total['phase_times'][slot] += data['phase_times'][slot]
                total['phase_moves'][slot] += data['phase_moves'][slot]
            if winner == 'draw':
                line['empates'] += 1
            elif winner == player.color:
                line['vitorias'] += 1
            else:
                line['derrotas'] += 1

        print('  resultado: %s em %d lances (%.1f s de relogio, %d avisos)'
              % ('empate' if winner == 'draw' else winner + ' vence',
                 report['plies'], elapsed, report['fallbacks']))
        for player in (black, white):
            data = report['counters'][player.color]
            mean = data['times'] / data['moves'] if data['moves'] else 0.0
            depth = data['depths'] / data['moves'] if data['moves'] else 0.0
            print('    %-10s (%s): %6.2f s em %3d lances (%.3f s/lance, prof. %.1f) | '
                  '%.1fk nos, %.1fk inf, %.1fk aval'
                  % (player.strategy, player.color, data['times'], data['moves'],
                     mean, depth, data['nodes'] / 1000.0, data['inferences'] / 1000.0,
                     data['evaluations'] / 1000.0))
            means = ['%.2f' % (data['phase_times'][slot] / data['phase_moves'][slot])
                     if data['phase_moves'][slot] else '-'
                     for slot in range(4)]
            print('    %-10s fase 1-5/6-14/15-24/25+: %s'
                  % ('', ' / '.join(means)))

    print('\n--- placar (%d partidas, cadeia de capturas: %s%s) ---'
          % (games, 'so no neural' if args.solo_chains else 'simetrica',
             ', orcamento %.3f s/lance' % args.budget if args.budget else ''))
    for key in sorted(scores):
        line = scores[key]
        data = totals[key]
        mean = data['times'] / data['moves'] if data['moves'] else 0.0
        depth = data['depths'] / data['moves'] if data['moves'] else 0.0
        print('%-12s V %d | E %d | D %d | %.2f s/lance (%.1f s em %d lances) | '
              'prof. %.1f | %.1fk nos, %.1fk inf'
              % (key, line['vitorias'], line['empates'], line['derrotas'],
                 mean, data['times'], data['moves'], depth,
                 data['nodes'] / 1000.0, data['inferences'] / 1000.0))

    print('tempo total: %.1f s' % (time.perf_counter() - start_all))
    return 0


if __name__ == '__main__':
    sys.exit(main())

    print(neural_summary())
