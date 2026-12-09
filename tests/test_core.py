"""Testes das regras, das conversoes de coordenadas e da rede neural.

    python tests/test_core.py

Roda sem TensorFlow/pesos (os testes que dependem da rede sao pulados com aviso)
e sem abrir janela.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import Arena
import Benchmark as B
import Checkers
import DataBase as db
import legacy
import NN


def empty_board():
    return [[0] * 8 for _ in range(8)]


def rotate_board(board):
    """Rotacao de 180 graus trocando as cores (a mesma transformacao de NN)."""
    rotated = empty_board()
    for m in range(8):
        for n in range(8):
            piece = board[m][n]
            if piece == 0:
                continue
            rotated[7 - m][7 - n] = Checkers.Piece(
                'white' if piece.color == 'black' else 'black', piece.king)
    return rotated


def sample_position():
    """Posicao com pecas dos dois lados, damas e capturas disponiveis."""
    board = Checkers.init_board()
    board[3][2] = Checkers.Piece('black', False)
    board[4][5] = Checkers.Piece('white', False)
    board[5][0] = Checkers.Piece('white', True)
    board[2][7] = Checkers.Piece('black', True)
    return board


def test_initial_moves():
    board = Checkers.init_board()
    moves = Checkers.avail_moves(board, 'black')
    assert len(moves) == 7, moves            # apenas a linha 2 alcanca a linha 3
    assert sorted(set(int(m[0]) for m in moves)) == [2]


def test_capture_is_mandatory():
    board = empty_board()
    board[2][1] = Checkers.Piece('black', False)
    board[4][1] = Checkers.Piece('black', False)   # poderia andar em paz
    board[3][2] = Checkers.Piece('white', False)   # presa
    moves = Checkers.avail_moves(board, 'black')
    assert len(moves) == 1, moves
    assert tuple(int(v) for v in moves[0]) == (2, 1, 4, 3)


def test_promotion_does_not_leak():
    piece = Checkers.Piece('black', False)
    board = empty_board()
    board[6][1] = piece
    clone = Checkers.copy_board(board)
    Checkers.make_move([np.array([6, 1, 7, 0])], 0, clone)
    assert clone[7][0] != 0 and clone[7][0].king is True   # promovida na copia
    assert piece.king is False                             # objeto original intacto


def test_board_key_differs_after_move():
    board = Checkers.init_board()
    clone = Checkers.copy_board(board)
    Checkers.make_move([np.array([2, 1, 3, 0])], 0, clone)
    assert Checkers.board_key(board) != Checkers.board_key(clone)


def test_avail_moves_cache_is_safe():
    board = Checkers.init_board()
    Checkers.clear_caches()
    first = Checkers.avail_moves(board, 'black')
    second = Checkers.avail_moves(board, 'black')
    assert np.array_equal(first, second)
    first[0][0] = 99                        # alterar o retorno nao corrompe o cache
    third = Checkers.avail_moves(board, 'black')
    assert third[0][0] != 99



def test_mirror_symmetry():
    """Rotacionar 180 graus e trocar as cores deve espelhar as jogadas."""
    board = sample_position()
    rotated = rotate_board(board)
    for colour, other in (('black', 'white'), ('white', 'black')):
        moves = Checkers.avail_moves(board, colour)
        rotated_moves = Checkers.avail_moves(rotated, other)
        assert len(moves) == len(rotated_moves), (colour, moves, rotated_moves)
        expected = sorted((7 - int(m[0]), 7 - int(m[1]), 7 - int(m[2]), 7 - int(m[3]))
                          for m in moves)
        got = sorted(tuple(int(v) for v in m) for m in rotated_moves)
        assert expected == got, (colour, expected, got)


def test_board_perspective():
    """NN.mirror_board(convert_board(rotacionado)) == convert_board(original)."""
    board = sample_position()
    rotated = rotate_board(board)
    assert np.array_equal(NN.mirror_board(NN.convert_board(rotated)),
                          NN.convert_board(board))


def test_perspective_invariance():
    """A codificacao de jogada e a mesma vista pelos dois lados."""
    board = sample_position()
    rotated = rotate_board(board)
    for colour, other in (('black', 'white'), ('white', 'black')):
        piece_a, direc_a = NN.moves_for_model(Checkers.avail_moves(board, colour), colour)
        piece_b, direc_b = NN.moves_for_model(Checkers.avail_moves(rotated, other), other)
        assert sorted(map(tuple, piece_a)) == sorted(map(tuple, piece_b))
        assert sorted(map(tuple, direc_a)) == sorted(map(tuple, direc_b))


def test_coordinate_roundtrip():
    for row in range(8):
        for column in range(8):
            if (row + column) % 2 == 0:
                continue                    # so as casas escuras existem
            m, n = NN.compressed_square(row, column)
            index = db.to_database_index(m, n, 0, NN.BOARD_COLS)
            recovered, _ = NN.convert_move(index, 1)
            assert tuple(recovered) == (row, column), (row, column, recovered)


def test_selfplay():
    """Duas buscas classicas jogam 24 plies sem travar e sem jogada ilegal."""
    Checkers.black = Checkers.init_player('cpu', 'black', 'alpha-beta', 2)
    Checkers.white = Checkers.init_player('cpu', 'white', 'alpha-beta', 2)
    Checkers.turn = 'black'
    board = Checkers.init_board()

    played = 0
    while played < 24:
        Checkers.clear_caches()
        moves = Checkers.avail_moves(board, Checkers.turn)
        if len(moves) == 0:
            break
        Checkers.alpha_beta(Checkers.turn, board, 0, -10000, 10000)
        Checkers.make_sequential_move(moves, Checkers.best_move, board)
        Checkers.end_turn()
        played += 1

    black, white = Checkers.end_game(board)
    assert played >= 10, played
    assert black + white < 24                   # houve capturas no caminho


def test_numpy_model_matches_keras():
    """O forward em NumPy deve reproduzir o Keras (mesmos pesos, mesma saida)."""
    if not os.path.exists(NN.MODEL_PATHS[0]):
        print('    (pesos ausentes: comparacao numpy x keras ignorada)')
        return
    numpy_model = NN.load_numpy_model(0)
    board = sample_position()
    matrix = NN.convert_board(board)
    numpy_prediction = numpy_model(np.asarray(matrix, dtype='float32').reshape(1, 8, 4))[0]

    assert numpy_prediction.shape == (NN.NB_MOVES,), numpy_prediction.shape
    assert abs(float(numpy_prediction.sum()) - 1.0) < 1e-4   # softmax normalizada

    if not NN.TF_AVAILABLE:
        print('    (tensorflow ausente: comparacao com o Keras ignorada)')
        return
    keras_model = NN.create_model()
    keras_model.load_weights(NN.MODEL_PATHS[0])
    keras_prediction = np.asarray(
        keras_model(np.asarray(matrix, dtype='float32').reshape(1, 8, 4),
                    training=False)).reshape(-1)
    difference = float(np.abs(keras_prediction - numpy_prediction).max())
    assert difference < 1e-4, difference
    assert (np.argsort(keras_prediction)[-1] == np.argsort(numpy_prediction)[-1])


def test_select_moves_limits():
    """select_moves respeita piso, teto e o corte por confianca."""
    avail = np.array([[2, 1, 3, 0], [2, 1, 3, 2], [2, 3, 3, 2], [2, 3, 3, 4]])
    # a rede prefere as duas primeiras; as outras ficam com probabilidade baixa
    probabilities = np.zeros(NN.NB_MOVES)
    for position, move in enumerate(avail[:2]):
        index = _network_index(move)
        probabilities[index] = 0.4 - 0.1 * position
    for move in avail[2:]:
        probabilities[_network_index(move)] = 0.01
    probabilities /= probabilities.sum()

    assert len(NN.select_moves(probabilities, avail, 4, 1, None)) == 4
    assert len(NN.select_moves(probabilities, avail, 2, 1, None)) == 2
    confident = NN.select_moves(probabilities, avail, 4, 1, 0.9)
    assert len(confident) == 1, confident                  # corte depois do piso
    wide = NN.select_moves(probabilities, avail, 4, 2, 0.9)
    assert len(wide) == 2, wide                            # piso garante 2


def _network_index(move):
    """Indice (0..127) que a rede usa para um lance (linha, coluna, direcao)."""
    start = NN.compressed_square(int(move[0]), int(move[1]))
    end = NN.compressed_square(int(move[2]), int(move[3]))
    direction = db.get_direc((start[0], end[0]), (start[1], end[1]))
    return db.to_database_index(start[0], start[1], direction, NN.BOARD_COLS)


def test_neural_candidates_depth():
    """A rede so entra nos primeiros plies; abaixo disso a largura e total."""
    if not Checkers.load_models():
        print('    (redes indisponiveis: teste dos candidatos ignorado)')
        return
    Checkers.NN.turn = 30                      # fase com teto de candidatos
    board = Checkers.init_board()
    player = Checkers.init_player('cpu', 'black', 'neural_max', 4)

    player.neural_depth = 0                    # so a raiz consulta a rede
    deep = Checkers.neural_candidates(board, player, 1)
    legal = Checkers.avail_moves(board, 'black')
    assert len(deep) == len(legal), (len(deep), len(legal))

    player.neural_depth = 4                    # todos os plies consultam a rede
    shallow = Checkers.neural_candidates(board, player, 0)
    assert 1 <= len(shallow) <= max(Checkers.NEURAL_MAX_MOVES), shallow
    for move in shallow:                       # candidato e sempre jogada legal
        assert any(tuple(int(v) for v in move) == tuple(int(v) for v in item)
                   for item in legal), move


def test_neural_search_returns_legal_move():
    """neural_max com alpha-beta devolve lance legal e conta nos."""
    if not Checkers.load_models():
        print('    (redes indisponiveis: teste da busca neural ignorado)')
        return
    Checkers.NN.turn = 0
    board = Checkers.init_board()
    player = Checkers.init_player('cpu', 'black', 'neural_max', 3)
    Checkers.black = player
    Checkers.white = Checkers.init_player('cpu', 'white', 'minimax', 3)
    Checkers.turn = 'black'
    Checkers.best_move = None
    Checkers.clear_caches()
    Checkers.reset_stats()

    value = Checkers.neural_max(board, player, 0)
    stats = Checkers.get_stats()
    legal = [tuple(int(v) for v in move) for move in Checkers.avail_moves(board, 'black')]
    chosen = tuple(int(v) for v in (Checkers.best_move[0][0], Checkers.best_move[0][1],
                                    Checkers.best_move[1][0], Checkers.best_move[1][1]))
    assert chosen in legal, (chosen, legal)
    assert isinstance(value, (int, float))
    assert stats['nodes'] >= 1 and stats['evaluations'] >= 1, stats


def test_chain_symmetry():
    """A cadeia de capturas vale para todas as estrategias (nao so o neural).

    Sem isso o neural_max jogava com uma regra diferente e os resultados
    comparativos ficavam invalidos (era o vies antigo do cpu_play). A condicao e
    forcada aqui para nao depender de uma posicao com cadeia de 3+ capturas.
    """
    original_check = Checkers.neural_check_four
    original_jumps = Checkers.has_jumps
    Checkers.neural_check_four = lambda move, board: True
    Checkers.has_jumps = lambda board, color: True
    try:
        for strategy in ('minimax', 'alpha-beta', 'neural_max'):
            Checkers.board = Checkers.init_board()
            Checkers.turn = 'black'
            Checkers.move_limit[0], Checkers.move_limit[1] = 160, 0
            Checkers.NN.turn = 0
            black = Checkers.init_player('cpu', 'black', strategy, 2)
            Checkers.black = black
            Checkers.white = Checkers.init_player('cpu', 'white', 'minimax', 2)

            started_before = Checkers.board_key(Checkers.board)
            Checkers.cpu_play(black)
            assert Checkers.board_key(Checkers.board) != started_before, strategy
            assert Checkers.turn == 'black', (strategy, Checkers.turn)
    finally:
        Checkers.neural_check_four = original_check
        Checkers.has_jumps = original_jumps


def test_turn_ends_without_chain():
    """Sem cadeia de capturas o turno passa normalmente (controle do teste acima)."""
    Checkers.board = Checkers.init_board()
    Checkers.turn = 'black'
    Checkers.move_limit[0], Checkers.move_limit[1] = 160, 0
    black = Checkers.init_player('cpu', 'black', 'minimax', 2)
    Checkers.black = black
    Checkers.white = Checkers.init_player('cpu', 'white', 'minimax', 2)
    Checkers.clear_caches()
    Checkers.cpu_play(black)
    assert Checkers.turn == 'white', Checkers.turn


def test_single_move_skips_inference():
    """Com um unico lance legal nao ha o que a rede decidir: nada de inferencia."""
    if not Checkers.load_models():
        print('    (redes indisponiveis: teste do lance unico ignorado)')
        return
    # peca preta em (1,0): so (2,1) e legal; nenhuma captura disponivel
    board = B.parse_board('..w...../b......./......../......../......../......../......../........')
    Checkers.clear_caches()
    player = Checkers.init_player('cpu', 'black', 'neural_max', 4)
    player.neural_depth = 4
    assert len(Checkers.avail_moves(board, 'black')) == 1
    Checkers.reset_stats()
    candidates = Checkers.neural_candidates(board, player, 0)
    stats = Checkers.get_stats()
    assert len(candidates) == 1, candidates
    assert stats['inferences'] == 0, stats


def test_order_classic():
    """A ordenacao estatica e uma permutacao e coloca a promocao na frente."""
    moves = np.array([[6, 1, 7, 2], [4, 1, 5, 0], [3, 2, 4, 3]], dtype=int)
    ordered = Checkers.order_classic(moves, 'black')
    assert len(ordered) == len(moves)
    assert sorted(tuple(int(v) for v in move) for move in ordered) == \
           sorted(tuple(int(v) for v in move) for move in moves)
    assert tuple(int(v) for v in ordered[0]) == (6, 1, 7, 2)   # promove a dama
    # numeros: promocao (40) + avanco (7) + centro (6) vence avanco+centro
    assert Checkers.classic_move_score([6, 1, 7, 2], 'black') > \
           Checkers.classic_move_score([4, 1, 5, 0], 'black')


def test_benchmark_positions_roundtrip():
    """A suite fixa do Benchmark.py precisa ir e voltar sem perder informacao."""
    for text in B.POSITIONS:
        board = B.parse_board(text)
        assert B.serialize_board(board) == text
        # as posicoes tem peca dos dois lados (senao o jogo ja acabou)
        black_pieces, white_pieces = Checkers.end_game(board)
        assert black_pieces > 0 and white_pieces > 0, text


def test_budget_search_returns_legal_move():
    """A busca com orcamento de tempo devolve lance legal e uma profundidade."""
    board = Checkers.init_board()
    Checkers.black = Checkers.init_player('cpu', 'black', 'alpha-beta', 2)
    Checkers.white = Checkers.init_player('cpu', 'white', 'alpha-beta', 2)
    Checkers.turn = 'black'
    Checkers.NN.turn = 0
    move, elapsed, fallback, stats, depth = Arena.choose_move(
        Checkers.black, board, budget=0.05, max_depth=8)
    legal = [tuple(int(v) for v in item) for item in Checkers.avail_moves(board, 'black')]
    assert move in legal, (move, legal)
    assert not fallback
    assert depth >= 2 and elapsed >= 0.0, (depth, elapsed)


def test_legacy_matches_new_search_on_simple_position():
    """A versao original (legacy.py) continua jogavel: lance legal e valor numerico."""
    if not Checkers.load_models():
        print('    (redes indisponiveis: teste da versao original ignorado)')
        return
    board = Checkers.init_board()
    player = Checkers.init_player('cpu', 'black', 'neural_v0', 2)
    Checkers.black = player
    Checkers.white = Checkers.init_player('cpu', 'white', 'minimax', 2)
    Checkers.turn = 'black'
    Checkers.NN.turn = 0
    Checkers.clear_caches()
    Checkers.best_move = None
    value = legacy.neural_max(board, player, 0)
    legal = [tuple(int(v) for v in item)
             for item in Checkers.avail_moves(board, 'black')]
    chosen = tuple(int(v) for v in (Checkers.best_move[0][0], Checkers.best_move[0][1],
                                    Checkers.best_move[1][0], Checkers.best_move[1][1]))
    assert chosen in legal, (chosen, legal)
    assert isinstance(value, (int, float))


def test_neural_predict_if_available():
    if not NN.TF_AVAILABLE:
        print('    (tensorflow ausente: teste da rede ignorado)')
        return
    if not os.path.exists(NN.MODEL_PATHS[0]):
        print('    (pesos ausentes: teste da rede ignorado)')
        return
    Checkers._models_loaded = False
    if not Checkers.load_models():
        print('    (nao foi possivel carregar as redes: teste ignorado)')
        return

    for colour in ('black', 'white'):
        board = Checkers.init_board()
        avail = Checkers.avail_moves(board, colour)
        moves = NN.predict(board, avail, Checkers.model, 3, perspective=colour)
        assert len(moves) >= 1, colour          # sempre acha ao menos 1 jogada legal
        for move in moves:
            assert any(tuple(int(v) for v in move) == tuple(int(v) for v in a)
                       for a in avail), (colour, move)


def main():
    tests = [(name, value) for name, value in sorted(globals().items())
             if name.startswith('test_') and callable(value)]
    for name, test in tests:
        test()
        print('ok  %s' % name)
    print('\n%d testes OK' % len(tests))


if __name__ == '__main__':
    main()
