"""Treino das duas redes neurais usadas pela estrategia 'neural_max'.

    python Controlador.py

Le os arquivos data_input_i.txt / data_output_i.txt (gerados por
DataBase.get_board) e grava os pesos em training_<i>/cp.mdl_wts.hdf5.

Mudancas em relacao ao script original:
  * caminho dos dados resolvido por DataBase.resolve_data_path (funciona com os
    arquivos em data/ ou na raiz);
  * amostras com rotulo vazio (vetor de zeros) sao descartadas -- o gerador
    antigo produzia metade dos arquivos assim;
  * arrays pre-alocados em vez de np.r_ dentro do laco (sem recopiar tudo a
    cada arquivo);
  * avaliacao no conjunto de teste inteiro (antes era 1 lote por 'steps=1').
"""

import os

import numpy as np

import DataBase as db
import NN

# ------------------------------- configuracao -------------------------------
LOAD_WEIGHTS = True     # continua o treino a partir de cp.mdl_wts.hdf5, se existir
TRAIN = True            # False = apenas carrega os pesos e avalia
SHOW_RESULTS = True     # avalia o conjunto de teste ao final
EPOCHS = 5
BATCH_SIZE = 32
TRAIN_PER_FILE = 3940   # partidas por arquivo usadas no treino
TEST_PER_FILE = 1689    # partidas por arquivo usadas no teste (3940 + 1689 = 5629)

# Cada rede le um bloco de arquivos: rede 0 -> data_input_0..38, rede 1 -> 40..78
NETWORKS = {
    0: range(0, 20),
    1: range(20, 40),
}
REDES = (0,)            # a rede 1 depende de regenerar o dataset (arquivos 40..78)


def load_dataset(files, train_per_file=TRAIN_PER_FILE, test_per_file=TEST_PER_FILE):
    """Empilha os arquivos pedidos e separa em treino/teste.

    A divisao e feita por partida (linhas 0..3940 = treino, 3941..5629 = teste),
    entao nenhuma partida aparece nos dois conjuntos.
    """
    train_boards, train_moves = [], []
    test_boards, test_moves = [], []
    dropped = 0

    for index in files:
        board, move = db.getBoardLoad("_" + str(index * 2) + ".txt")
        limit = min(len(board), train_per_file + test_per_file)

        partitions = (
            (train_boards, train_moves, 0, min(train_per_file, limit)),
            (test_boards, test_moves, train_per_file, limit),
        )
        for boards, moves, start, stop in partitions:
            if stop <= start:
                continue
            chunk_board = board[start:stop]
            chunk_move = move[start:stop]
            valid = chunk_move.sum(axis=1) > 0      # descarta rotulos vazios
            dropped += int(len(valid) - valid.sum())
            boards.append(chunk_board[valid])
            moves.append(chunk_move[valid])

    def stack(arrays, columns):
        if not arrays:
            return np.empty((0, columns))
        return np.concatenate(arrays)

    return (stack(train_boards, 32), stack(train_moves, 128),
            stack(test_boards, 32), stack(test_moves, 128), dropped)


def train_network(network, train_board, train_move, test_board, test_move):
    """Treina (ou apenas avalia) a rede 'network' e devolve (loss, acuracia)."""
    model = NN.create_model()
    weights = NN.MODEL_PATHS[network]

    if LOAD_WEIGHTS and os.path.exists(weights):
        model.load_weights(weights)
        print("pesos iniciais carregados de %s" % weights)

    if TRAIN:
        NN.train_model(EPOCHS, train_board, train_move, test_board, test_move,
                       NN.init_callback(network), model, batch_size=BATCH_SIZE)

    if not SHOW_RESULTS:
        return None, None

    loss, accuracy = model.evaluate(test_board, test_move, verbose=0)
    print("rede %d: loss %.4f | acuracia %.4f" % (network, loss, accuracy))
    return loss, accuracy


def main():
    NN.require_tf()

    results = {}
    for network in REDES:
        files = NETWORKS[network]
        print("=== rede %d (%d arquivos) ===" % (network, len(files)))
        train_board, train_move, test_board, test_move, dropped = load_dataset(files)
        print("treino: %d amostras | teste: %d amostras | descartadas: %d"
              % (len(train_board), len(test_board), dropped))
        if len(train_board) == 0 or len(test_board) == 0:
            print("dados insuficientes: gere o dataset com DataBase.get_board()")
            continue
        results[network] = train_network(network, train_board, train_move,
                                         test_board, test_move)

    if results:
        print("--- resumo ---")
    for network in sorted(results):
        loss, accuracy = results[network]
        print("rede %d: loss %s | acuracia %s" % (network, loss, accuracy))


if __name__ == '__main__':
    main()
