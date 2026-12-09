#! /usr/bin/env python

'''
Damas com estrategias classicas (minimax, negamax, negascout, alpha-beta) e
'neural_max' (busca guiada pela rede neural de NN.py).

Uso:
    python Checkers.py               # abre o jogo (pretas neural_max x brancas minimax)
    F1 / F2   -> aumenta / diminui a profundidade de busca das pretas
    F3 / F4   -> aumenta / diminui a profundidade de busca das brancas
    F5        -> brancas passam a ser humanas (clique para jogar)
    F6        -> brancas voltam a ser a CPU (minimax)

Build: pyinstaller Checkers.spec (leva board_brown.png e FreeSansBold.ttf).
'''

import os
import random
import sys

import numpy as np
import pygame
from pygame.locals import *  # import values and constants

import NN


def base_dir():
    """Pasta dos recursos (png/ttf): o bundle do PyInstaller ou o script."""
    if getattr(sys, 'frozen', False):
        return getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = base_dir()
######################## VARIABLES ########################

NN.turn=0
turn = 'black' # keep track of whose turn it is
selected = (0, 1) # a tuple keeping track of which piece is selected
board = 0 # link to our 'main' board
move_limit = [160, 0] # move limit for each game (declares game as draw otherwise)

# artificial intelligence related
best_move = () # best move for the player as determined by strategy
black, white = (), () # black and white players

# ------------------------- configuracao da busca neural -------------------------
# Etapa 1: melhorias sem novo treinamento (os pesos atuais continuam valendo).
NEURAL_MODE = 'prune'          # 'prune' = top-k da rede | 'order' = largura total ordenada
NEURAL_DEPTH = None            # None = automatico (min(6, profundidade//2 + 1)); 0 = sem rede
NEURAL_DEPTH_MAX = 6           # teto do automatico (medido: nd=5 e o otimo em prof. 8)
NEURAL_MIN_MOVES = 2           # piso de candidatos (a rede pode estar indecisa)
NEURAL_MAX_MOVES = (3, 3, 3, 3)  # teto por fase (<5 / <14 / <24 / resto); ver Benchmark.py
NEURAL_CONFIDENCE = 0.25       # corta quando p < 0.25 * p_max (None = so ranking)
NEURAL_RANK_PENALTY = 0.0      # desconto por posto na lista (o antigo "-i"); 0 = desligado
NEURAL_WIN_SCORE = 9000.0      # valor de vitoria (menos ply = vitoria mais rapida)

# instrumentacao: nos visitados e folhas avaliadas (zerado por reset_stats)
STATS = {'nodes': 0, 'evaluations': 0}

# redes neurais: carregadas sob demanda (importar este modulo nao exige TF nem pesos)
model = None
model2 = None
_models_loaded = False

# cache de jogadas legais: evita recalcular as regras para o mesmo tabuleiro
AVAIL_CACHE_LIMIT = 200000
_avail_cache = {}

# gui variables
window_size = (256, 256) # size of board in pixels
background_image_filename = 'board_brown.png' # image for the background
font_filename = 'FreeSansBold.ttf' # fonte usada nas mensagens
title = 'pyCheckers 1.1.2.3 final' # window title
board_size = 8 # board is 8x8 squares
left = 1 # left mouse button
fps = 5 # framerate of the scene (to save cpu time)
pause = 1 # number of seconds to pause the game for after end of game
start = True # are we at the beginnig of the game?
time=0

# tela/fonte/relogio: criados em main()
screen = None
font = None
font_big = None
clock = None
background = None

######################## CLASSES ########################

# class representing piece on the board
class Piece(object):
    def __init__(self, color, king):
        self.color = color
        self.king = king

# class representing player
class Player(object):
    def __init__(self, type, color, strategy, ply_depth, neural_depth=None,
                 neural_mode=None):
        self.type = type # cpu or human
        self.color = color # black or white
        self.strategy = strategy # choice of strategy: minimax, negascout, negamax, minimax w/ab
        self.ply_depth = ply_depth # ply depth for algorithms
        auto = neural_depth is None and NEURAL_DEPTH is None
        if neural_depth is None:
            neural_depth = NEURAL_DEPTH
        if neural_depth is None: # automatico: a rede acompanha a profundidade da busca
            neural_depth = min(NEURAL_DEPTH_MAX, ply_depth // 2 + 1)
        self.neural_depth_auto = auto # acompanha ply_depth (usado no orcamento de tempo)
        self.neural_depth = neural_depth
        self.neural_mode = neural_mode or NEURAL_MODE # 'prune' ou 'order'

######################## INITIALIZE ########################

# will initialize board with all the pieces
def init_board():
    global move_limit
    move_limit[1] = 0 # reset move limit
    result = [
    [ 0, 1, 0, 1, 0, 1, 0, 1],
    [ 1, 0, 1, 0, 1, 0, 1, 0],
    [ 0, 1, 0, 1, 0, 1, 0, 1],
    [ 0, 0, 0, 0, 0, 0, 0, 0],
    [ 0, 0, 0, 0, 0, 0, 0, 0],
    [-1, 0,-1, 0,-1, 0,-1, 0],
    [ 0,-1, 0,-1, 0,-1, 0,-1],
    [-1, 0,-1, 0,-1, 0,-1, 0]
    ] # initial board setting
    for m in range(8):
        for n in range(8):
            if (result[m][n] == 1):
                piece = Piece('black', False) # basic black piece
                result[m][n] = piece
            elif (result[m][n] == -1):
                piece = Piece('white', False) # basic white piece
                result[m][n] = piece
    return result

# initialize players
def init_player(type, color, strategy, ply_depth, neural_depth=None, neural_mode=None):
    return Player(type, color, strategy, ply_depth, neural_depth, neural_mode)


def reset_stats():
    """Zera os contadores de instrumentacao (nos e folhas avaliadas)."""
    STATS['nodes'] = 0
    STATS['evaluations'] = 0
    NN.reset_counters()


def get_stats():
    """Nos visitados, folhas avaliadas e inferencias da rede (com acertos de cache)."""
    return {'nodes': STATS['nodes'], 'evaluations': STATS['evaluations'],
            'inferences': NN.COUNTERS['inferences'],
            'cache_hits': NN.COUNTERS['cache_hits']}

######################## FUNCTIONS ########################

def copy_board(board):
    """Copia rasa do tabuleiro: linhas novas, pecas compartilhadas.

    E seguro porque make_move() substitui a peca por um objeto novo ao promover,
    ou seja, nenhuma jogada altera um Piece ja existente.
    """
    return [row[:] for row in board]

def board_key(board):
    """Chave imutavel do tabuleiro (usada nos caches de busca)."""
    values = bytearray(64)
    for m in range(8):
        row = board[m]
        for n in range(8):
            piece = row[n]
            if piece != 0:
                values[m*8+n] = (1 if piece.color == 'black' else 2) + (2 if piece.king else 0)
    return bytes(values)

def clear_caches():
    """Zera os caches de busca (chamado no inicio de cada jogada)."""
    _avail_cache.clear()
    NN.clear_cache()

def warm_up():
    """Roda um forward vazio: a primeira inferencia e bem mais lenta."""
    empty = np.zeros((1, NN.BOARD_ROWS, NN.BOARD_COLS), dtype='float32')
    for network in (model, model2):
        if network is not None:
            network(empty, training=False)


def load_models():
    """Carrega as duas redes de training_* sob demanda.

    Prefere o forward em NumPy (sem TensorFlow); se nao for possivel ler o
    checkpoint, cai para o Keras. Retorna False quando nenhum dos dois funciona
    -- nesse caso o jogo continua com as estrategias classicas.
    """
    global model, model2, _models_loaded
    if _models_loaded:
        return True
    try:
        model = NN.load_numpy_model(0)
        model2 = NN.load_numpy_model(1)
        _models_loaded = True
        warm_up()
        return True
    except Exception as error:
        print('Aviso: forward em numpy indisponivel (%s); tentando o Keras.' % error)

    if not NN.TF_AVAILABLE:
        print('Aviso: TensorFlow ausente: as redes neurais nao serao usadas.')
        return False
    try:
        model = NN.create_model()
        model.load_weights(NN.MODEL_PATHS[0])
        model2 = NN.create_model()
        model2.load_weights(NN.MODEL_PATHS[1])
        _models_loaded = True
    except Exception as error:
        print('Aviso: nao foi possivel carregar as redes neurais (%s).' % error)
        model = model2 = None
        _models_loaded = False
    return _models_loaded

def has_enemy_neighbour(m, n, board, player):
    """Existe peca inimiga na diagonal adjacente? Sem ela nao ha captura possivel."""
    for dm in (1, -1):
        for dn in (1, -1):
            i, j = m + dm, n + dn
            if 0 <= i < 8 and 0 <= j < 8:
                piece = board[i][j]
                if piece != 0 and piece.color != player:
                    return True
    return False

# will return array with available moves to the player on board
def avail_moves(board, player):
    key = (board_key(board), player)
    cached = _avail_cache.get(key)
    if cached is not None: # mesma posicao ja calculada nesta busca
        return cached.copy()

    jumps = []
    for m in range(8):
        for n in range(8):
            piece = board[m][n]
            if piece == 0 or piece.color != player: # for all the players pieces...
                continue
            if not has_enemy_neighbour(m, n, board, player):
                continue # otimizacao: sem inimigo adjacente nao existe captura
            aux = check_four(m, n, copy_board(board))
            if len(aux) > 0:
                jumps.append(aux)

    if jumps: # captura e obrigatoria: ignora os movimentos simples
        moves = np.concatenate(jumps)
    else:
        simple = []
        for m in range(8):
            for n in range(8):
                piece = board[m][n]
                if piece == 0 or piece.color != player:
                    continue
                for i, j in ((m+1, n+1), (m-1, n+1), (m+1, n-1), (m-1, n-1)):
                    if can_move([m, n], [i, j], board):
                        simple.append([m, n, i, j])
        moves = np.array(simple, dtype=int).reshape(-1, 4)

    if len(_avail_cache) > AVAIL_CACHE_LIMIT:
        _avail_cache.clear()
    _avail_cache[key] = moves
    return moves.copy() # return the list with available jumps or moves

def has_jumps(board, player):
    """Ainda existe captura disponivel? (usado na regra da cadeia de capturas)"""
    for m in range(8):
        for n in range(8):
            piece = board[m][n]
            if piece == 0 or piece.color != player:
                continue
            if not has_enemy_neighbour(m, n, board, player):
                continue
            if len(check_four(m, n, copy_board(board))) > 0:
                return True
    return False

def check_four(m, n,board):
    stage_board = copy_board(board)
    listMove=np.zeros((0,4),int)
    
    if can_jump([m, n], [m+1, n+1], [m+2, n+2], board):
        listMove= np.row_stack((listMove,[m, n, m+2, n+2]))
        listMove= np.row_stack((listMove,check_four(m+2,n+2,board)))
        board= copy_board(stage_board)
    if can_jump([m, n], [m-1, n+1], [m-2, n+2], board):
        listMove= np.row_stack((listMove,[m, n, m-2, n+2]))
        listMove= np.row_stack((listMove,check_four(m-2,n+2,board)))
        board= copy_board(stage_board)
    if can_jump([m, n], [m+1, n-1], [m+2, n-2], board):
        listMove= np.row_stack((listMove,[m, n, m+2, n-2]))
        listMove= np.row_stack((listMove,check_four(m+2,n-2,board)))
        board= copy_board(stage_board)
    if can_jump([m, n], [m-1, n-1], [m-2, n-2], board):
        listMove= np.row_stack((listMove,[m, n, m-2, n-2]))
        listMove= np.row_stack((listMove,check_four(m-2,n-2,board)))
        board= copy_board(stage_board)
    return listMove
                
# will return true if the jump is legal
def can_jump(a, via, b, board):
    # is destination off board?
    if b[0] < 0 or b[0] > 7 or b[1] < 0 or b[1] > 7:
        return False
    # does destination contain a piece already?
    if board[b[0]][b[1]] != 0: return False
    # are we jumping something?
    if board[via[0]][via[1]] == 0: return False
    # for white piece
    if board[a[0]][a[1]].color == 'white':
        if board[a[0]][a[1]].king == False and b[0] > a[0]: return False # only move up
        if board[via[0]][via[1]].color != 'black': return False # only jump blacks
        make_move([np.concatenate((a,b))],0,board)
        return True # jump is possible
    # for black piece
    if board[a[0]][a[1]].color == 'black':
        if board[a[0]][a[1]].king == False and b[0] < a[0]: return False # only move down
        if board[via[0]][via[1]].color != 'white': return False # only jump whites
        make_move([np.concatenate((a,b))],0,board)
        return True # jump is possible

# will return true if the move is legal
def can_move(a, b, board):
    # is destination off board?
    if b[0] < 0 or b[0] > 7 or b[1] < 0 or b[1] > 7:
        return False
    # does destination contain a piece already?
    if board[b[0]][b[1]] != 0: return False
    # for white piece (not king)
    if board[a[0]][a[1]].king == False and board[a[0]][a[1]].color == 'white':
        if b[0] > a[0]: return False # only move up
        return True # move is possible
    # for black piece
    if board[a[0]][a[1]].king == False and board[a[0]][a[1]].color == 'black':
        if b[0] < a[0]: return False # only move down
        return True # move is possible
    # for kings
    if board[a[0]][a[1]].king == True: return True # move is possible

# make a move on a board, assuming it's legit
def make_move(moves,i, board):
    try:
        if type(board[moves[i][0]][moves[i][1]])==int:
            # origem vazia: esta jogada continua a cadeia de capturas do lance anterior
            for m in range(len(moves)):
                if (moves[m][2],moves[m][3]) == (moves[i][0],moves[i][1]):
                    make_move(moves,m,board)
                    break
            board[moves[i][2]][moves[i][3]] = board[moves[i][0]][moves[i][1]] # make the move
            board[moves[i][0]][moves[i][1]] = 0
        else:
            board[moves[i][2]][moves[i][3]] = board[moves[i][0]][moves[i][1]] # make the move
            board[moves[i][0]][moves[i][1]] = 0 # delete the source

        # promocao: troca a peca por um objeto NOVO (e o que permite usar copy_board)
        piece = board[moves[i][2]][moves[i][3]]
        if piece != 0:
            if moves[i][2] == 0 and piece.color == 'white':
                board[moves[i][2]][moves[i][3]] = Piece('white', True)
            elif moves[i][2] == 7 and piece.color == 'black':
                board[moves[i][2]][moves[i][3]] = Piece('black', True)
        if (moves[i][0] - moves[i][2]) % 2 == 0: # we made a jump...
            board[int((moves[i][0]+moves[i][2])/2)][int((moves[i][1]+moves[i][3])/2)] = 0 # delete the jumped piece
    except Exception:
        pass

######################## CORE FUNCTIONS ########################

# ruido aplicado ao valor das folhas: 0.0 = busca deterministica
EVAL_NOISE = 0.0

# will evaluate board for a player
def evaluate(game, player):
    STATS['evaluations'] += 1

    ''' this function just adds up the pieces on board (100 = piece, 175 = king) and returns the difference '''
    def simple_score(game, player):
        black, white = 0, 0 # keep track of score
        for m in range(8):
            for n in range(8):
                if (game[m][n] != 0 and game[m][n].color == 'black'): # select black pieces on board
                    if game[m][n].king == False: black += 100 # 100pt for normal pieces
                    else: black += 175 # 175pts for kings
                elif (game[m][n] != 0 and game[m][n].color == 'white'): # select white pieces on board
                    if game[m][n].king == False: white += 100 # 100pt for normal pieces
                    else: white += 175 # 175pts for kings
        if player != 'black': return white-black
        else: return black-white

    ''' this function will add bonus to pieces going to opposing side '''
    def piece_rank(game, player):
        black, white = 0, 0 # keep track of score
        for m in range(8):
            for n in range(8):
                if (game[m][n] != 0 and game[m][n].color == 'black'): # select black pieces on board
                    if game[m][n].king != True: # not for kings
                        black += (m*m)//2 # quanto mais perto da promocao, melhor
                elif (game[m][n] != 0 and game[m][n].color == 'white'): # select white pieces on board
                    if game[m][n].king != True: # not for kings
                        white += ((7-m)*(7-m))//2
        if player != 'black': return (white-black)
        else: return black-white

    ''' a king on an edge could become trapped, thus deduce some points '''
    def edge_king(game, player):
        black, white = 0, 0 # keep track of score
        for m in range(8):
            for n in (0, 7):
                piece = game[m][n]
                if piece != 0 and piece.king: # dama na coluna da borda
                    if piece.color == 'black': black += -25
                    else: white += -25
        if player != 'black': return white-black
        else: return black-white

    score = simple_score(game, player) + piece_rank(game, player) + edge_king(game, player)
    if EVAL_NOISE: # opcional: deixa o jogo menos previsivel (quebra a consistencia da busca)
        score *= random.uniform(1.0 - EVAL_NOISE, 1.0 + EVAL_NOISE)
    return score

# have we killed the opponent already?
def end_game(board):
    black, white = 0, 0 # keep track of score
    for m in range(8):
        for n in range(8):
            if board[m][n] != 0:
                if board[m][n].color == 'black': black += 1 # we see a black piece
                else: white += 1 # we see a white piece

    return black, white

def neural_check_four(move, board):
    """A peca que acabou de jogar ainda consegue capturar? (cadeia de capturas)"""
    move = np.asarray(move, dtype=int).reshape(4)
    if (can_jump((move[2],move[3]), (move[2]+1,move[3]+1), (move[2]+2,move[3]+2), board)
            or can_jump((move[2],move[3]), (move[2]+1,move[3]-1), (move[2]+2,move[3]-2), board)
            or can_jump((move[2],move[3]), (move[2]-1,move[3]+1), (move[2]-2,move[3]+2), board)
            or can_jump((move[2],move[3]), (move[2]-1,move[3]-1), (move[2]-2,move[3]-2), board)):
        return True
    return False

# --------------------- ordenacao classica (niveis profundos) ---------------------
# Pesos da heuristica estatica usada para ordenar lances onde a rede nao entra.
# E barata de proposito: nao copia tabuleiro nem chama evaluate() (custaria mais
# que o proprio no, que hoje sai por ~30 us).
PROMOTION_BONUS = 40.0   # lance que promove a dama
CENTER_BONUS = 6.0       # destino nas colunas centrais (2..5)
CAPTURE_BONUS = 30.0     # captura (no no em que capturas sao obrigatorias, empata)
ORDER_CLASSIC_FROM = 0   # ply a partir do qual a heuristica ordena (0 = tambem na raiz)
# Medido em Benchmark.py (12 posicoes, sem rede, d6/d8): ordenar reduz 2,3x-3,3x
# os nos no meio de jogo; na posicao inicial simetrica a ordem natural do motor e
# melhor, mas com a rede nos primeiros plies o efeito desaparece (3,7k x 4,6k nos
# em d8). Desligar o termo de avanco ajuda a abertura e piora o meio de jogo.


def classic_move_score(move, color):
    """Nota estatica de um lance (quanto maior, mais cedo ele deve ser testado)."""
    start_row, start_col, end_row, end_col = (int(value) for value in move)
    score = 0.0
    if abs(end_row - start_row) >= 2:            # captura
        score += CAPTURE_BONUS
    if (color == 'black' and end_row == 7) or (color == 'white' and end_row == 0):
        score += PROMOTION_BONUS                 # vira dama
    score += end_row if color == 'black' else 7 - end_row   # avanco
    if 2 <= end_col <= 5:                        # colunas centrais
        score += CENTER_BONUS
    return score


def order_classic(moves, color):
    """Ordena os lances pela heuristica estatica (estavel: empates mantem a ordem)."""
    if len(moves) < 2:
        return moves
    scores = [classic_move_score(move, color) for move in moves]
    order = sorted(range(len(moves)), key=lambda index: -scores[index])
    return np.asarray([moves[index] for index in order], dtype=int)


def neural_model_for_turn():
    """Rede e teto de candidatos para a fase atual (NN.turn)."""
    if NN.turn < 5: phase = 0
    elif NN.turn < 14: phase = 1
    elif NN.turn < 24: phase = 2
    else: phase = 3
    network = model if phase < 2 else model2
    return network, NEURAL_MAX_MOVES[min(phase, len(NEURAL_MAX_MOVES) - 1)]


def neural_candidates(board, player, ply):
    """Lances que entram na busca em 'ply'.

    * sem rede, ou em ply >= player.neural_depth: largura total (busca classica);
    * modo 'order': todos os lances, ordenados pela rede;
    * modo 'prune': ate `max_moves`, com piso `min_moves` e corte por confianca.
    """
    moves = avail_moves(board, player.color)
    if len(moves) <= 1:
        return moves                      # zero/um lance: inferencia seria desperdicio
    mode = player.neural_mode
    if ply >= player.neural_depth or not load_models():
        if ply >= ORDER_CLASSIC_FROM:      # niveis profundos: classica ordenada
            return order_classic(moves, player.color)
        return moves

    network, max_moves = neural_model_for_turn()
    probabilities = NN.predict_proba(board, network, perspective=player.color)

    if mode == 'order':                   # ordena sem descartar nenhum lance
        ordered = NN.ranked_moves(probabilities, moves, perspective=player.color)
        if not ordered:
            return order_classic(moves, player.color)
        return np.asarray([move for _, move in ordered], dtype=int)

    chosen = NN.select_moves(probabilities, moves, max_moves=max_moves,
                             min_moves=NEURAL_MIN_MOVES,
                             ratio=NEURAL_CONFIDENCE, perspective=player.color)
    return chosen if len(chosen) else order_classic(moves, player.color)


def avail_neural_moves(board, player, ply=0):
    """Compatibilidade: candidatos do neural_max nesta posicao."""
    return neural_candidates(board, player, ply)


def neural_max(board, player, ply, alpha=-10000.0, beta=10000.0):
    """Minimax com poda alpha-beta guiado pela rede (candidatos por ply).

    A rede escolhe/ordena os lances nos primeiros `player.neural_depth` niveis;
    abaixo disso a busca e classica (largura total). `NEURAL_RANK_PENALTY`
    desconta o posto do lance no valor (0 desliga o antigo "-i").
    """
    global best_move

    STATS['nodes'] += 1
    end = end_game(board)
    if ply >= player.ply_depth or end[0] == 0 or end[1] == 0: # are we still playing?
        STATS['evaluations'] += 1
        return evaluate(board, player.color)

    maximizing = ply % 2 == 0             # nos pares sao de quem chamou a busca
    moves = neural_candidates(board, player, ply)
    if len(moves) == 0:
        # sem lances legais: quem tem a vez perde (vitória mais rapida vale mais)
        return -(NEURAL_WIN_SCORE - ply) if maximizing else (NEURAL_WIN_SCORE - ply)

    value = -10000.0 if maximizing else 10000.0
    for i in range(len(moves)):
        new_board = copy_board(board)
        make_move(moves, i, new_board) # make move on new board
        score = neural_max(new_board, player, ply+1, alpha, beta)
        if NEURAL_RANK_PENALTY: # desconto por posto na lista da rede
            score -= i * NEURAL_RANK_PENALTY

        if maximizing:
            if ply == 0 and (best_move is None or score > value):
                best_move = ((int(moves[i][0]), int(moves[i][1])),
                             (int(moves[i][2]), int(moves[i][3])))
            if score > value: value = score
            if value > alpha: alpha = value
        else:
            if score < value: value = score
            if value < beta: beta = value
        if alpha >= beta: # poda
            break
    return value


# will generate possible moves and board states until a given depth
''' http://en.wikipedia.org/wiki/Minimax '''
''' function minimax(node, depth) '''
def minimax(board, player, ply):
    global best_move

    STATS['nodes'] += 1
    end = end_game(board)
    if player.color == 'black': enemy = 'white'
    else: enemy = 'black'

    ''' if node is a terminal node or depth = CutoffDepth '''
    if ply >= player.ply_depth or end[0] == 0 or end[1] == 0: # are we still playing?
        ''' return the heuristic value of node '''
        return evaluate(board, player.color)

    ''' if the adversary is to play at node '''
    if ply%2!=0: # if the opponent is to play on this node...
        
        ''' let beta := +infinity '''
        beta = +10000
        
        
        ''' foreach child of node '''
        moves = avail_moves(board, enemy) # get the available moves for player
        for i in range(len(moves)):
            # create a deep copy of the board (otherwise pieces would be just references)
            new_board = copy_board(board)
            make_move(moves,i, new_board) # make move on new board
                                
            temp_beta = minimax(new_board, player, ply+1)
            if temp_beta < beta:
                beta = temp_beta # take the lowest beta

        ''' return beta '''
        return beta
    
    else: # else we are to play
        ''' else {we are to play at node} '''
        ''' let alpha := -infinity '''
        alpha = -10000
        
        ''' foreach child of node '''
        moves = avail_moves(board, player.color) # get the available moves for player
        for i in range(len(moves)):
            # create a deep copy of the board (otherwise pieces would be just references)
            new_board = copy_board(board)
            make_move(moves, i, new_board) # make move on new board
            
            temp_alpha = minimax(new_board, player, ply+1)
            if ply == 0 and best_move is None: # garante lance mesmo se o valor empatar o alfa inicial
                best_move = (moves[i][0], moves[i][1]), (moves[i][2], moves[i][3])
            if temp_alpha > alpha:
                alpha = temp_alpha # take the highest alpha
                if ply == 0: best_move = (moves[i][0], moves[i][1]), (moves[i][2], moves[i][3]) # save the move as it's our turn

        ''' return alpha '''
        return alpha

''' http://en.wikipedia.org/wiki/Negascout '''
''' function negascout(node, depth, alpha, beta) '''
def negascout(board, ply, alpha, beta, player):
    global best_move

    STATS['nodes'] += 1
    # find out ply depth for player
    ply_depth = 0
    if player != 'black': ply_depth = white.ply_depth
    else: ply_depth = black.ply_depth

    end = end_game(board)
    
    ''' if node is a terminal node or depth = 0 '''
    if ply >= ply_depth or end[0] == 0 or end[1] == 0: # are we still playing?
        ''' return the heuristic value of node '''
        score = evaluate(board, player) # return evaluation of board as we have reached final ply or end state
        return score
    ''' b := beta '''
    b = beta

    ''' foreach child of node '''
    moves = avail_moves(board, player) # get the available moves for player
    other = 'white' if player == 'black' else 'black' # calculado UMA vez por no
    for i in range(len(moves)):
        # create a deep copy of the board (otherwise pieces would be just references)
        new_board = copy_board(board)
        make_move(moves,i, new_board) # make move on new board

        ''' alpha := -negascout (child, depth-1, -b, -alpha) '''
        value = -negascout(new_board, ply+1, -b, -alpha, other)
        ''' if alpha >= beta '''
        if value >= beta:
            ''' return alpha '''
            return value # beta cut-off
        ''' if alpha >= b '''
        if value >= b: # check if null-window failed high
            ''' alpha := -negascout(child, depth-1, -beta, -alpha) '''
            value = -negascout(new_board, ply+1, -beta, -alpha, other) # full re-search
            ''' if alpha >= beta '''
            if value >= beta:
                ''' return alpha '''
                return value # beta cut-off
        if ply == 0 and (best_move is None or value > alpha):
            best_move = (moves[i][0], moves[i][1]), (moves[i][2], moves[i][3]) # save the move
        if value > alpha: alpha = value
        ''' b := alpha+1 '''
        b = alpha+1 # set new null window
    ''' return alpha '''
    return alpha

''' http://en.wikipedia.org/wiki/Negamax '''
''' function negamax(node, depth, alpha, beta) '''
def negamax(board, ply, alpha, beta, player):
    global best_move

    STATS['nodes'] += 1
    # find out ply depth for player
    ply_depth = 0
    if player != 'black': ply_depth = white.ply_depth
    else: ply_depth = black.ply_depth

    end = end_game(board)

    ''' if node is a terminal node or depth = 0 '''
    if ply >= ply_depth or end[0] == 0 or end[1] == 0: # are we still playing?
        ''' return the heuristic value of node '''
        score = evaluate(board, player) # return evaluation of board as we have reached final ply or end state
        return score

    ''' else '''
    ''' foreach child of node '''
    moves = avail_moves(board, player) # get the available moves for player
    other = 'white' if player == 'black' else 'black' # calculado UMA vez por no
    for i in range(len(moves)):
        # create a deep copy of the board (otherwise pieces would be just references)
        new_board = copy_board(board)
        make_move(moves,i, new_board) # make move on new board

        ''' alpha := max(alpha, -negamax(child, depth-1, -beta, -alpha)) '''
        temp_alpha = -negamax(new_board, ply+1, -beta, -alpha, other)

        if ply == 0 and (best_move is None or temp_alpha > alpha):
            best_move = (moves[i][0], moves[i][1]), (moves[i][2], moves[i][3]) # save the move
        if temp_alpha > alpha: alpha = temp_alpha

        ''' {the following if statement constitutes alpha-beta pruning} '''
        ''' if alpha>=beta '''
        if alpha >= beta:
            ''' return alpha '''
            return alpha
    ''' return alpha '''
    return alpha

''' http://www.ocf.berkeley.edu/~yosenl/extras/alphabeta/alphabeta.html '''
''' alpha-beta(player,board,alpha,beta) '''
def alpha_beta(player, board, ply, alpha, beta, root=None):
    global best_move

    STATS['nodes'] += 1
    if root is None: # chamada da raiz: 'player' e tambem a perspectiva da avaliacao
        root = player

    # profundidade do lado que chamou a busca
    if root == 'black': ply_depth = black.ply_depth
    else: ply_depth = white.ply_depth

    end = end_game(board)

    ''' if(game over in current board position) '''
    if ply >= ply_depth or end[0] == 0 or end[1] == 0: # are we still playing?
        ''' return winner '''
        return evaluate(board, root) # sempre na perspectiva da raiz (como no minimax)

    ''' children = all legal moves for player from this board '''
    moves = avail_moves(board, player) # get the available moves for player
    other = 'white' if player == 'black' else 'black' # calculado UMA vez por no

    ''' if(max's turn) '''
    if ply%2 == 0: # nos pares sao de quem chamou a busca
        ''' for each child '''
        for i in range(len(moves)):
            # create a deep copy of the board (otherwise pieces would be just references)
            new_board = copy_board(board)
            make_move(moves,i, new_board) # make move on new board

            ''' score = alpha-beta(other player,child,alpha,beta) '''
            score = alpha_beta(other, new_board, ply+1, alpha, beta, root)

            ''' if score > alpha then alpha = score (we have found a better best move) '''
            if ply == 0 and (best_move is None or score > alpha):
                best_move = (moves[i][0], moves[i][1]), (moves[i][2], moves[i][3]) # save the move
            if score > alpha: alpha = score
            ''' if alpha >= beta then return alpha (cut off) '''
            if alpha >= beta: return alpha

        ''' return alpha (this is our best move) '''
        return alpha

    else: # the opponent is to play on this node...
        ''' else (min's turn) '''
        ''' for each child '''
        for i in range(len(moves)):
            # create a deep copy of the board (otherwise pieces would be just references)
            new_board = copy_board(board)
            make_move(moves,i, new_board) # make move on new board

            ''' score = alpha-beta(other player,child,alpha,beta) '''
            score = alpha_beta(other, new_board, ply+1, alpha, beta, root)

            ''' if score < beta then beta = score (opponent has found a better worse move) '''
            if score < beta: beta = score
            ''' if alpha >= beta then return beta (cut off) '''
            if alpha >= beta: return beta
        ''' return beta (this is the opponent's best move) '''
        return beta

# end turn
def end_turn():
    global turn # use global variables
    
    if turn != 'black':    turn = 'black'
    else: turn = 'white'

# play as a computer
def cpu_play(player):
    global board, move_limit, best_move

    clear_caches() # os caches valem apenas para esta jogada
    best_move = () # a busca tem de gravar a jogada (senao o lance anterior seria reusado)

    # find and print the best move for cpu
    if player.strategy == 'minimax':
        alpha = minimax(board, player, 0)
    elif player.strategy == 'negascout': alpha = negascout(board, 0, -10000, +10000, player.color)
    elif player.strategy == 'negamax': alpha = negamax(board, 0, -10000, +10000, player.color)
    elif player.strategy == 'alpha-beta': alpha = alpha_beta(player.color, board, 0, -10000, +10000)
    elif player.strategy == 'neural_max':
        alpha = neural_max(board, player,0)
        NN.turn=NN.turn+1
    else: alpha = alpha_beta(player.color, board, 0, -10000, +10000)

    if alpha == -10000: # no more moves available... all is lost
        show_winner('black' if player.color == 'white' else 'white')
        return

    moves = avail_moves(board, player.color)
    if len(moves) == 0: # sem jogadas legais: o adversario venceu
        show_winner('black' if player.color == 'white' else 'white')
        return

    # a busca pode nao devolver lance (valor empatado com o alfa inicial): usa o primeiro legal
    chosen = None
    if best_move:
        chosen = (int(best_move[0][0]), int(best_move[0][1]),
                  int(best_move[1][0]), int(best_move[1][1]))
    if chosen is None or not any(tuple(int(v) for v in m) == chosen for m in moves):
        chosen = tuple(int(v) for v in moves[0])
    best_move = ((chosen[0], chosen[1]), (chosen[2], chosen[3]))
    make_sequential_move(moves,best_move, board)

    # captura em cadeia: a mesma peca continua jogando, o turno nao termina.
    # Regra igual para TODAS as estrategias: antes so o neural_max continuava a
    # cadeia, o que inflava os resultados comparativos (ver Arena.py --solo-chains).
    if neural_check_four(best_move, copy_board(board)) and has_jumps(board, player.color):
        return
    end_turn() # end turn

def make_sequential_move(moves,move,board):
    if type(board[move[0][0]][move[0][1]])==int:
        # origem vazia: aplica antes o lance que levou a peca ate aqui (cadeia de capturas)
        for m in range(len(moves)):
            if (moves[m][2],moves[m][3])==(move[0][0],move[0][1]):
                make_sequential_move(moves,np.reshape(moves[m],(2,2)),board)
                break

    make_move([np.concatenate((move[0],move[1]))],0, board) # make the move on board
    move_limit[1] += 1 # add to move limit
    
# make changes to ply's if playing vs human (problem with scope)
def ply_check():
    global black, white

    ''' if human has higher ply_setting, cpu will do unnecessary calculations '''
    if black.type != 'cpu': black.ply_depth = white.ply_depth
    elif white.type != 'cpu': white.ply_depth = black.ply_depth

# will check for errors in players settings
def player_check():
    global black, white

    if black.type not in ('cpu', 'human'): black.type = 'cpu'
    if white.type not in ('cpu', 'human'): white.type = 'cpu'

    if black.ply_depth < 0: black.ply_depth = 1
    if white.ply_depth < 0: white.ply_depth = 1

    black.color = 'black'
    white.color = 'white'

    strategies = ('minimax', 'negascout', 'negamax', 'alpha-beta', 'neural_max')
    if black.strategy not in strategies: black.strategy = 'alpha-beta'
    if white.strategy not in strategies: white.strategy = 'alpha-beta'

# initialize players and the board for the game
def game_init(difficulty=""):
    global black, white, board # work with global variables
    # init
    if difficulty == "":
        strategy = 'neural_max' if load_models() else 'alpha-beta'
        if strategy != 'neural_max':
            print('redes neurais indisponiveis: as pretas jogam com alpha-beta')
        black = init_player('cpu', 'black', strategy, 4) # init black player
        white = init_player('cpu', 'white', 'minimax', 4) # init white player
        board = init_board()
    # reset
    elif difficulty == " ":
        board = init_board()
    # white as human
    elif difficulty == "human":
        white = init_player('human', 'white', 'minimax', white.ply_depth if white else 4)
        board = init_board()
    # white as minimax
    else:
        white = init_player('cpu', 'white', 'minimax', white.ply_depth if white else 4)
        board = init_board()
    
    NN.black=0
    NN.white=0
    NN.draw=0
    NN.turn=0 # NN.turn escolhe qual rede joga: reinicia junto com a partida
    clear_caches()
    return board            

def printResult():
    print (NN.black,"-", NN.draw,"-",NN.white)
######################## GUI FUNCTIONS ########################

# function that will draw a piece on the board
def draw_piece(row, column, color, king):
    # find the center pixel for the piece
    posX = int(((window_size[0]/8)*column) - (window_size[0]/8)/2)
    posY = int(((window_size[1]/8)*row) - (window_size[1]/8)/2)
    
    # set color for piece
    if color == 'black':
        border_color = (255, 255, 255)
        inner_color = (0, 0, 0)
    elif color == 'white':
        border_color = (0, 0, 0)
        inner_color = (255, 255, 255)
    
    pygame.draw.circle(screen, border_color, (posX, posY), 12) # draw piece border
    pygame.draw.circle(screen, inner_color, (posX, posY), 10) # draw piece
    
    # draw king 'status'
    if king == True:
        pygame.draw.circle(screen, border_color, (posX+3, posY-3), 12) # draw piece border
        pygame.draw.circle(screen, inner_color, (posX+3, posY-3), 10) # draw piece

# show message for user on screen
def show_message(message):
    text = font.render(' '+message+' ', True, (255, 255, 255), (120, 195, 46)) # create message
    textRect = text.get_rect() # create a rectangle
    textRect.centerx = screen.get_rect().centerx # center the rectangle
    textRect.centery = screen.get_rect().centery
    screen.blit(text, textRect) # blit the text

# show countdown on screen
def show_countdown(i):
    while i >= 0:
        tim = font_big.render(' '+repr(i)+' ', True, (255, 255, 255), (20, 160, 210)) # create message
        timRect = tim.get_rect() # create a rectangle
        timRect.centerx = screen.get_rect().centerx# center the rectangle
        timRect.centery = screen.get_rect().centery +50
        screen.blit(tim, timRect) # blit the text
        pygame.display.flip() # display scene from buffer
        i-=1
        pygame.time.wait(1000) # pause game for a second

# will display the winner and do a countdown to a new game
def show_winner(winner):
    global board # we are resetting the global board

    if winner == 'draw': show_message("draw, "+str(NN.black)+" - "+str(NN.draw)+" - "+str(NN.white))
    else: show_message(winner+" wins, "+str(NN.black)+" - "+str(NN.draw)+" - "+str(NN.white))
    pygame.display.flip() # display scene from buffer
    show_countdown(pause) # show countdown for number of seconds
    board = init_board() # ... and start a new game
    NN.turn = 0 # NN.turn escolhe qual rede joga: reinicia junto com a partida
    clear_caches()

# function displaying position of clicked square
def mouse_click(pos):
    global selected, move_limit # use global variables

    # only go ahead if we can actually play :)
    if (turn != 'black' and white.type != 'cpu') or (turn != 'white' and black.type != 'cpu'):
        column = int(pos[0]/(window_size[0]/board_size))
        row = int(pos[1]/(window_size[1]/board_size))

        if board[row][column] != 0 and board[row][column].color == turn:
            selected = row, column # 'select' a piece
        else:
            moves = avail_moves(board, turn) # get available moves for that player
            for i in range(len(moves)):
                if selected[0] == moves[i][0] and selected[1] == moves[i][1]:
                    if row == moves[i][2] and column == moves[i][3]:
                        make_move([np.concatenate((selected, (row, column)))],0, board) # make the move
                        
                        for m in range(i,len(moves)):
                            if (moves[m][0],moves[m][1])==(moves[i][2],moves[i][3]):
                                move_limit[1] += 1
                                return
                        move_limit[1] += 1 # add to move limit
                        end_turn() # end turn

######################## START OF GAME ########################

def asset_path(name):
    """Caminho de um recurso (imagem/fonte) que fica ao lado deste script."""
    return os.path.join(BASE_DIR, name)

def load_font(size):
    """Fonte das mensagens; cai para a fonte padrao do pygame se o .ttf faltar."""
    path = asset_path(font_filename)
    if os.path.exists(path):
        return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)

def load_background():
    """Imagem de fundo do tabuleiro (cor lisa se o png nao existir)."""
    path = asset_path(background_image_filename)
    if os.path.exists(path):
        return pygame.image.load(path).convert()
    surface = pygame.Surface(window_size)
    surface.fill((139, 90, 43)) # tabuleiro de madeira
    return surface

def main():
    global board, turn, screen, font, font_big, clock, background, start

    pygame.init() # initialize pygame

    board = game_init('') # initialize players and board for the game
    ply_check() # make changes to player's ply if playing vs human

    screen = pygame.display.set_mode(window_size) # set window size
    pygame.display.set_caption(title) # set title of the window
    clock = pygame.time.Clock() # create clock so that game doesn't refresh that often

    background = load_background() # load background
    font = load_font(11) # font for the messages
    font_big = load_font(13) # font for the countdown

    show=0
    while True: # main game loop
        for event in pygame.event.get(): # the event loop
            if event.type == QUIT:
                raise SystemExit # quit game
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == left:
                mouse_click(event.pos) # mouse click
            elif event.type == pygame.KEYDOWN:
                show=0
                if event.key == pygame.K_F1: # pretas: mais profundidade
                    black.ply_depth = black.ply_depth + 1
                    board = game_init(" ")
                elif event.key == pygame.K_F2 and black.ply_depth > 1: # pretas: menos profundidade
                    black.ply_depth = black.ply_depth - 1
                    board = game_init(" ")
                elif event.key == pygame.K_F3: # brancas: mais profundidade
                    white.ply_depth = white.ply_depth + 1
                    board = game_init(" ")
                elif event.key == pygame.K_F4 and white.ply_depth > 1: # brancas: menos profundidade
                    white.ply_depth = white.ply_depth - 1
                    board = game_init(" ")
                elif event.key == pygame.K_F5: # brancas humanas (clique para jogar)
                    board = game_init('human')
                elif event.key == pygame.K_F6: # brancas voltam a ser minimax
                    board = game_init('minimax')
                
        screen.blit(background, (0, 0)) # keep the background at the same spot
    
        # let user know what's happening (whose turn it is)
        # create antialiased font, color, background
        if show<3:
            show_message(str(black.ply_depth)+" - " +str(white.ply_depth))
            show=show+1
        else:
            if white.type=="human" or black.type =="human":
                if (turn != 'black' and white.type == 'human') or (turn != 'white' and black.type == 'human'): show_message('YOUR TURN')
                else: show_message('CPU THINKING...')
    
        # draw pieces on board
        for m in range(8):
            for n in range(8):
                if board[m][n] != 0:
                    draw_piece(m+1, n+1, board[m][n].color, board[m][n].king)

        # show intro
        if start == True:
            show_message('Welcome to '+title)
            show_countdown(pause)
            start = False

        # check state of game
        end = end_game(board)
        if end[1] == 0:
            NN.black=NN.black+1
            NN.turn=0
            show_winner("black")
            turn = "white"
            printResult()
        elif end[0] == 0:
            NN.white=NN.white+1
            NN.turn=0
            show_winner("white")
            turn="black"
            printResult()

        # check if we breached the threshold for number of moves    
        elif move_limit[0] == move_limit[1]:
            NN.draw=NN.draw+1
            show_winner("draw")
            if random.uniform(0,1)<0.5:
                turn = "black"
            else: turn = "white"
            printResult()
        else: pygame.display.flip() # display scene from buffer

        # cpu play   
        if turn != 'black' and white.type == 'cpu': cpu_play(white) # white cpu turn
        elif turn != 'white' and black.type == 'cpu': cpu_play(black) # black cpu turn
    
        clock.tick(fps) # saves cpu time

if __name__ == '__main__':
    main()
