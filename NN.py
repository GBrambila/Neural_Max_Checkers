"""Rede neural que avalia posicoes de damas (estrategia 'neural_max').

Arquitetura mantida igual a que gerou os checkpoints em training_*/:
    entrada (8, 4) com valores {-3, -1, 0, 1, 3}
    4 x Dense(500, relu)
    saida Dense(128, softmax) = jogada (linha, coluna comprimida, direcao)

Inferencia em NumPy (padrao): `NumpyModel` le os pesos do .hdf5 com h5py e faz o
forward com numpy, sem TensorFlow -- mesma saida do Keras, varias vezes mais
rapida. O TensorFlow segue necessario apenas para treinar (Controlador.py); se o
h5py nao puder ler o checkpoint, a inferencia cai para o Keras.

Perspectiva: o dataset e gravado sempre do ponto de vista de quem tem a vez
(+1 = minhas pecas, em cima, andando para baixo). Em tempo de jogo, quando as
brancas jogam, o tabuleiro e espelhado (rotacao de 180 graus + troca de sinal)
e as jogadas candidatas sao espelhadas do mesmo jeito. Sem isso a rede ve as
brancas de cabeca para baixo.
"""

import math
import os

import numpy as np

import DataBase as db

try:                                        # tensorflow e opcional em tempo de jogo
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except ImportError:                         # pragma: no cover - depende do ambiente
    tf = None
    keras = None
    TF_AVAILABLE = False

BASE_DIR = db.app_dir()
TRAINING_DIRS = {
    0: os.path.join(BASE_DIR, "training_1"),
    1: os.path.join(BASE_DIR, "training_2"),
}
MODEL_PATHS = {index: os.path.join(path, "cp.mdl_wts.hdf5")
               for index, path in TRAINING_DIRS.items()}

BOARD_ROWS = 8
BOARD_COLS = 4
NB_MOVES = BOARD_ROWS * BOARD_COLS * 4      # 128 jogadas possiveis

# casas escuras (as unicas usadas no jogo) na ordem (linha, coluna comprimida, coluna)
DARK_SQUARES = tuple(
    (row, index, column)
    for row in range(BOARD_ROWS)
    for index, column in enumerate(range(0 if row % 2 else 1, 8, 2)))

# normaliza o tabuleiro para o lado que tem a vez (ver docstring)
PERSPECTIVE_NORMALIZATION = True

# cache de inferencia: evita reavaliar o mesmo tabuleiro dentro de uma busca
PREDICTION_CACHE_LIMIT = 100000
_prediction_cache = {}

# contadores de instrumentacao (zerados por reset_counters)
COUNTERS = {'inferences': 0, 'cache_hits': 0}

# placar/estado compartilhados com Checkers.py
turn = 0
draw = 0
black = 0
white = 0


def reset_counters():
    """Zera os contadores de inferencia."""
    COUNTERS['inferences'] = 0
    COUNTERS['cache_hits'] = 0


def require_tf():
    """Erro amigavel quando o TensorFlow nao esta instalado."""
    if not TF_AVAILABLE:
        raise RuntimeError(
            "TensorFlow nao esta instalado. Rode `pip install -r requirements.txt` "
            "(Python 3.10) ou jogue com minimax/negamax/negascout/alpha-beta.")


class NumpyModel(object):
    """Forward das Dense(500)x4 + softmax usando apenas NumPy.

    Mesma interface usada pelo resto do modulo: model(batch, training=False)
    devolve um array (n, 128) com as probabilidades.
    """

    def __init__(self, kernels, biases):
        self.kernels = kernels
        self.biases = biases

    @classmethod
    def from_hdf5(cls, path):
        """Le kernel/bias de cada camada na ordem gravada pelo Keras."""
        import h5py                         # ja e dependencia do treino

        with h5py.File(path, 'r') as file:
            group = file['model_weights']
            names = [name.decode() if isinstance(name, bytes) else name
                     for name in group.attrs['layer_names']]
            kernels, biases = [], []
            for name in names:
                inner = list(group[name].keys())
                if not inner:               # Flatten nao tem pesos
                    continue
                weights = group[name][inner[0]]
                kernels.append(np.asarray(weights['kernel:0'], dtype=np.float32))
                biases.append(np.asarray(weights['bias:0'], dtype=np.float32))
        if not kernels:
            raise ValueError('checkpoint sem pesos: %s' % path)
        return cls(kernels, biases)

    def logits(self, matrix):
        """Dense+relu empilhados, sem a softmax final."""
        values = np.asarray(matrix, dtype=np.float32).reshape(-1)
        last = len(self.kernels) - 1
        for index, (kernel, bias) in enumerate(zip(self.kernels, self.biases)):
            values = values @ kernel + bias
            if index != last:
                np.maximum(values, 0.0, out=values)   # relu
        return values

    def __call__(self, batch, training=False):
        batch = np.asarray(batch, dtype=np.float32)
        batch = batch.reshape(len(batch), -1)
        outputs = np.empty((len(batch), self.biases[-1].size), dtype=np.float32)
        for row in range(len(batch)):
            outputs[row] = softmax(self.logits(batch[row]))
        return outputs

    def __repr__(self):
        return 'NumpyModel(%s)' % ' -> '.join(
            str(kernel.shape[0]) for kernel in self.kernels + [self.biases[-1]])


def softmax(logits):
    """Softmax estavel (usado tambem para transformar logits em probabilidades)."""
    values = np.asarray(logits, dtype=np.float32)
    values = values - values.max()
    exponentials = np.exp(values)
    return exponentials / exponentials.sum()


def load_numpy_model(index):
    """Carrega o checkpoint de training_<index+1>/ sem TensorFlow."""
    return NumpyModel.from_hdf5(MODEL_PATHS[index])


def clear_cache():
    """Limpa o cache de inferencia (chamado a cada jogada da CPU)."""
    _prediction_cache.clear()

def create_model():
    """Modelo identico ao que gerou os checkpoints de training_1/ e training_2/."""
    require_tf()
    model = keras.Sequential([
        keras.layers.Flatten(input_shape=(BOARD_ROWS, BOARD_COLS)),
        keras.layers.Dense(500, activation=tf.nn.relu),
        keras.layers.Dense(500, activation=tf.nn.relu),
        keras.layers.Dense(500, activation=tf.nn.relu),
        keras.layers.Dense(500, activation=tf.nn.relu),
        keras.layers.Dense(NB_MOVES, activation=tf.nn.softmax)
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model

def get_data(train_size,test_size,data):
    (train_states,train_plays)=data
    (test_states,test_plays)=(train_states[train_size:train_size+test_size],train_plays[train_size:train_size+test_size])
    (train_states,train_plays)=(train_states[:train_size],train_plays[:train_size])
    return train_states,train_plays,test_states,test_plays
    
def load_model(test_states,test_plays,checkpoint_path,model):
    require_tf()
    model.load_weights(checkpoint_path)

def generate_batches(features, labels, batch_size):
    """Gerador infinito de lotes (para datasets que nao cabem inteiros na memoria)."""
    while True:
        indexes = np.random.randint(0, len(features), size=batch_size)
        yield features[indexes], labels[indexes]
   
def train_model(numEpochs, train_states, train_plays, test_states, test_plays,
                cp_callback, model, batch_size=32, steps_per_epoch=None,
                validation_steps=None):
    """Treina e valida o modelo.

    steps_per_epoch=250 preserva o custo original (5 epochs x 250 lotes) sem
    estourar quando o dataset filtrado for menor que isso.
    """
    require_tf()
    if steps_per_epoch is None:
        steps_per_epoch = max(1, min(250, len(train_states) // batch_size))
    if validation_steps is None:
        validation_steps = max(1, min(250, len(test_states) // batch_size))
    return model.fit(train_states, train_plays,
                     batch_size=batch_size,
                     validation_data=(test_states, test_plays),
                     steps_per_epoch=steps_per_epoch,
                     validation_steps=validation_steps,
                     epochs=numEpochs,
                     shuffle=True,
                     callbacks=cp_callback)

def step_decay(epoch):
    initial_lrate = 0.001
    drop = 0.5
    epochs_drop = 10.0
    lrate = initial_lrate * math.pow(drop,
           math.floor((1+epoch)/epochs_drop))
    return lrate

def see_analyse(test_states,test_plays,model):
    predictions = model.predict(test_states)
#print(test_states[900])
    rge=len(test_plays)
    j=0
    for i in range(rge):
        l=np.argsort(np.argsort(predictions[i]))
        print(127-l[np.argmax(test_plays[i])],convert_move(np.argmax(test_plays[i]),0))
        if 127-l[np.argmax(test_plays[i])]>2:
            j=j+1
    print("acc:",(rge-j)/rge)

_NET_MOVE_TABLE = None


def net_move_table():
    """(peca, direcao) de cada um dos 128 indices da rede (calculado uma vez)."""
    global _NET_MOVE_TABLE
    if _NET_MOVE_TABLE is None:
        _NET_MOVE_TABLE = [convert_move(index, 1) for index in range(NB_MOVES)]
    return _NET_MOVE_TABLE


def ranked_moves(probabilities, avail, perspective="black"):
    """[(probabilidade, lance)] de 'avail', do mais provavel para o menos.

    Cada indice da rede (0..127) e convertido em (linha, coluna, direcao); o
    primeiro lance de 'avail' que casar com ele entra na lista. Jogadas que a
    rede nao consegue expressar ficam de fora (o chamador decide o que fazer).
    """
    avail = np.asarray(avail, dtype=int)
    if len(avail) == 0:
        return []

    piece_avail, direc_avail = moves_for_model(avail, perspective)
    pending = {}
    for k in range(len(avail)):
        key = (int(piece_avail[k][0]), int(piece_avail[k][1]),
               int(direc_avail[k][0]))
        pending.setdefault(key, []).append(k)

    table = net_move_table()
    ordered = []
    for index in np.argsort(probabilities)[::-1]:
        piece, direc = table[int(index)]
        slots = pending.get((piece[0], piece[1], direc))
        if not slots:
            continue
        k = slots.pop(0)
        ordered.append((float(probabilities[int(index)]), avail[k]))
        if len(ordered) == len(avail):
            break
    return ordered


def select_moves(probabilities, avail, max_moves=3, min_moves=1, ratio=None,
                 perspective="black"):
    """Lances que entram na busca, ordenados pela rede.

    * 'max_moves' e o teto e 'min_moves' o piso (a rede pode estar indecisa);
    * 'ratio' ativa o corte por confianca: depois do piso, para no primeiro
      lance com p < ratio * p_max (None = so o ranking, como na versao antiga).
    """
    ordered = ranked_moves(probabilities, avail, perspective)
    if not ordered:
        return np.empty((0, 4), dtype=int)

    limit = max(1, int(max_moves))
    floor = max(1, min(int(min_moves), limit))
    top = ordered[0][0]
    chosen = []
    for position, (probability, move) in enumerate(ordered):
        if len(chosen) >= limit:
            break
        if position >= floor and ratio is not None and probability < ratio * top:
            break
        chosen.append(move)
    return np.asarray(chosen, dtype=int)


def predict(board, avail, model, rangeM=3, perspective="black"):
    """Escolhe (e ordena) ate 'rangeM' jogadas de 'avail' segundo a rede.

    'perspective' e a cor de quem tem a vez: com 'white' o tabuleiro e as
    jogadas sao espelhados, porque o dataset foi gerado do ponto de vista de
    quem joga.
    """
    avail = np.asarray(avail, dtype=int)
    if len(avail) == 0:
        return np.empty((0, 4), dtype=int)
    prediction = predict_proba(board, model, perspective)
    return select_moves(prediction, avail, max_moves=rangeM, min_moves=1,
                        ratio=None, perspective=perspective)


def predict_proba(board, model, perspective="black"):
    """Probabilidades das 128 jogadas para a posicao, com cache por tabuleiro."""
    matrix = convert_board(board)
    if mirror_needed(perspective):
        matrix = mirror_board(matrix)

    key = matrix.tobytes()
    cached = _prediction_cache.get(key)
    if cached is not None:
        COUNTERS['cache_hits'] += 1
        return cached

    batch = np.asarray(matrix, dtype="float32").reshape(1, BOARD_ROWS, BOARD_COLS)
    # chamar o modelo direto e ~5x mais rapido que model.predict (sem loop de callbacks)
    prediction = np.asarray(model(batch, training=False)).reshape(-1)
    COUNTERS['inferences'] += 1

    if len(_prediction_cache) > PREDICTION_CACHE_LIMIT:
        _prediction_cache.clear()
    _prediction_cache[key] = prediction
    return prediction


def mirror_needed(perspective):
    return PERSPECTIVE_NORMALIZATION and perspective == "white"


def mirror_board(matrix):
    """Rotacao de 180 graus + troca de sinal: ponto de vista de quem tem a vez."""
    return np.negative(np.asarray(matrix)[::-1, ::-1])


def mirror_square(m, n):
    """Espelha uma casa do tabuleiro comprimido (8x4)."""
    return BOARD_ROWS - 1 - m, BOARD_COLS - 1 - n


def compressed_square(row, column):
    """Casa do tabuleiro 8x8 -> casa do tabuleiro comprimido 8x4."""
    if row % 2 == 1:
        return row, column // 2
    return row, (column - 1) // 2


def moves_for_model(avail, perspective="black"):
    """Jogadas disponiveis no formato usado pela rede: (linha, coluna) + direcao.

    A peca fica em coordenadas 8x8 (igual a convert_move(type=1)) e a direcao em
    coordenadas comprimidas (igual ao rotulo gravado por DataBase.make_move).
    """
    total = len(avail)
    piece = np.empty((total, 2), dtype=int)
    direc = np.empty((total, 1), dtype=int)
    mirror = mirror_needed(perspective)

    for i in range(total):
        r0, c0 = int(avail[i][0]), int(avail[i][1])
        r1, c1 = int(avail[i][2]), int(avail[i][3])
        m0, n0 = compressed_square(r0, c0)
        m1, n1 = compressed_square(r1, c1)
        if mirror:
            m0, n0 = mirror_square(m0, n0)
            m1, n1 = mirror_square(m1, n1)
            r0, c0 = BOARD_ROWS - 1 - r0, 7 - c0
        piece[i] = (r0, c0)
        direc[i] = db.get_direc((m0, m1), (n0, n1))

    return piece, direc

def convert_move(move,type,nb_col=BOARD_COLS):
    direc=move%4
    bruto=int((move-direc)//4)
    m=int(bruto//nb_col)
    n=bruto%nb_col

    if type==0: #converte para estilo board real
        return bruto+1,('++','+-','-+','--')[direc]

    elif type==1: #converte modelo (8x4) -> board Checkers (8x8)
        if m %2== 1:
            n=n*2
        else:
            n=n*2+1
        return [m,n],direc
    elif type==2: #converte board Checkers (8x8, nb_col=8) -> board Database (8x4)
        if m %2== 1:
            n=n//2
        else:
            n=(n-1)//2
        return [m,int(n)]
    raise ValueError('tipo de conversao invalido: %r' % (type,))

def convert_board(board):
    """Tabuleiro do Checkers.py (objetos Piece) -> matriz (8,4) de inteiros."""
    values = [0] * (BOARD_ROWS * BOARD_COLS)
    for slot, (m, i, n) in enumerate(DARK_SQUARES):
        piece = board[m][n]
        if piece == 0:
            continue
        value = 3 if piece.king else 1
        values[slot] = value if piece.color == "black" else -value
    return np.array(values, dtype=np.int8).reshape(BOARD_ROWS, BOARD_COLS)

def init_callback(network):
    """Callbacks de treino da rede 'network' (0 -> training_1, 1 -> training_2).

    Correcoes em relacao a versao antiga: monitor 'val_loss'/'val_accuracy'
    (antes 'val_lost'/'val_acc', que nunca existiram no Keras 2 e por isso nao
    salvavam nada) e EarlyStopping de fato incluido na lista.
    """
    require_tf()
    directory = TRAINING_DIRS[network]
    if not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)

    checkpoint = keras.callbacks.ModelCheckpoint(
        os.path.join(directory, "cp.ckpt"), monitor='val_loss', mode='min',
        save_best_only=False, save_weights_only=True, verbose=1)
    mcp_save = keras.callbacks.ModelCheckpoint(
        os.path.join(directory, "cp.mdl_wts.hdf5"), save_best_only=True,
        monitor='val_loss', mode='min', verbose=1)
    mcp_save_acc = keras.callbacks.ModelCheckpoint(
        os.path.join(directory, "acc_cp.mdl_wts.hdf5"), save_best_only=True,
        monitor='val_accuracy', mode='max', verbose=1)
    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', min_delta=1e-3, patience=10, verbose=1, mode='min')
    learning_rate_decay = keras.callbacks.LearningRateScheduler(step_decay)

    return [mcp_save, mcp_save_acc, checkpoint, early_stop, learning_rate_decay]

