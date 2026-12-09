"""Implementacao ORIGINAL do neural_max, preservada para documentar a evolucao.

Este arquivo e uma copia fiel do que existia em `Checkers.py` antes da Etapa 1:

* `avail_neural_moves`: a rede devolve k candidatos **fixos por fase**
  (1 / 3 / 4 / 6 conforme `NN.turn`), sem piso, sem corte por confianca;
* `neural_max`: minimax **sem poda alpha-beta**, com a penalidade `-i`
  (desconta o posto do lance na lista da rede);
* sem limite de inferencias por profundidade: **todo** no consultava a rede;
* sem forward em NumPy (o modelo era o do Keras, ~4x mais lento por forward);
* sem ordenacao classica e sem atalho para lance unico.

Fica aqui -- e nao no jogo -- de proposito: o codigo antigo nao deve rodar na
GUI, mas precisa continuar reproduzivel para comparar "antes x depois" com o
mesmo benchmark (`Arena.py --black-strategy neural_v0`, `Benchmark.py`).

Detalhes da reproducao:

* `avail_neural_moves` recebe a **cor** (string), como no original;
* a `evaluate()` atual roda com `EVAL_NOISE = 0.0`; o ruido de +-10% que existia
  no `evaluate` antigo ficou desligado de proposito, porque ele quebra a
  consistencia da busca e prejudicaria qualquer comparacao;
* a unica diferenca de infraestrutura e o forward: hoje a inferencia usa
  `NumpyModel` (4x mais rapido), entao o tempo deste arquivo ja e o "melhor caso"
  da versao antiga -- o original com Keras era ainda mais lento.

Medido em `Benchmark.py`/`Arena.py`: a versao antiga consulta a rede milhares de
vezes por lance (uma por no) e por isso e ordens de grandeza mais lenta; a
versao nova usa a rede algumas dezenas de vezes e poda a arvore.
"""

import numpy as np

import NN


def available_moves(board, color):
    """Import tardio: mantem este modulo independente do Checkers.py."""
    import Checkers
    return Checkers.avail_moves(board, color)


def model_for_turn():
    """Rede e numero de candidatos para a fase atual (regra original)."""
    import Checkers
    if NN.turn < 5:
        return Checkers.model, 1
    if NN.turn < 14:
        return Checkers.model, 3
    if NN.turn < 24:
        return Checkers.model2, 4
    return Checkers.model2, 6


def avail_neural_moves(board, color):
    """Jogadas candidatas para 'color' segundo a rede (as N melhores do ranking).

    No original esta funcao recebia a *cor* (string), nao o objeto Player.
    """
    import Checkers

    moves_avail = available_moves(board, color)
    if len(moves_avail) == 0:
        return moves_avail
    if not Checkers.load_models(): # sem pesos: joga como uma busca classica
        return moves_avail

    network, quantity = model_for_turn()
    return NN.predict(board, moves_avail, network, quantity, perspective=color)


def neural_max(board, player, ply):
    """Minimax sem poda guiado pela rede (versao original, com o '-i')."""
    import Checkers

    Checkers.STATS['nodes'] += 1
    end = Checkers.end_game(board)
    enemy = 'white' if player.color == 'black' else 'black'

    if ply >= player.ply_depth or end[0] == 0 or end[1] == 0:
        Checkers.STATS['evaluations'] += 1
        return Checkers.evaluate(board, player.color)

    if ply % 2 != 0: # vez do adversario
        beta = +10000
        moves = avail_neural_moves(board, enemy)
        for i in range(len(moves)):
            new_board = Checkers.copy_board(board)
            Checkers.make_move(moves, i, new_board)
            temp_beta = neural_max(new_board, player, ply + 1) - i
            if temp_beta < beta:
                beta = temp_beta
        return beta

    alpha = -10000 # nossa vez
    moves = avail_neural_moves(board, player.color)
    for i in range(len(moves)):
        new_board = Checkers.copy_board(board)
        Checkers.make_move(moves, i, new_board)
        temp_alpha = neural_max(new_board, player, ply + 1) - i
        if temp_alpha > alpha:
            alpha = temp_alpha
            if ply == 0:
                Checkers.best_move = ((int(moves[i][0]), int(moves[i][1])),
                                      (int(moves[i][2]), int(moves[i][3])))
    return alpha
