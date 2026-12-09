"""Leitura/gravacao do dataset e conversao das partidas (PGN) para tensores.

Layout de um arquivo de dados:

    #(n_amostras, 8, 4)      -> tabuleiro comprimido (8 linhas x 4 colunas escuras)
    #(n_amostras, 128)       -> jogada em one-hot: (linha*4 + coluna)*4 + direcao

Os valores do tabuleiro seguem a convencao de DataBase/NN:
    +1 peca preta, +3 dama preta, -1 peca branca, -3 dama branca, 0 casa vazia
e o tabuleiro e sempre gravado do ponto de vista de quem tem a vez.
"""

import os
import re
import sys

import numpy as np


def app_dir():
    """Pasta do projeto (ou do executavel, quando empacotado com PyInstaller)."""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = app_dir()
DATA_DIR = os.path.join(BASE_DIR, "data")

# Grava um .npy ao lado de cada .txt: as leituras seguintes ficam muito mais rapidas.
USE_NPY_CACHE = True


def resolve_data_path(name):
    """Aceita 'data_input_0.txt', 'data/data_input_0.txt' ou caminho absoluto.

    Mantem compatibilidade com os dois layouts usados no projeto (raiz e data/).
    """
    if os.path.isabs(name) and os.path.exists(name):
        return name
    for candidate in (name,
                      os.path.join(DATA_DIR, os.path.basename(name)),
                      os.path.join(BASE_DIR, name)):
        if os.path.exists(candidate):
            return candidate
    return os.path.join(DATA_DIR, os.path.basename(name))


def getBoardLoad(string):
    data_input = load("data_input" + string, 3)
    data_output = load("data_output" + string, 2)
    return data_input, data_output


def read_shape(name):
    """Le o cabecalho '#(a, b[, c])' gravado por save_data."""
    with open(name, "r") as f:
        line = f.readline()
    tokens = re.split(r'[`\-=~!@#$%^&*()_+\[\]{};\'\\:"|<,./<>?]|\n', line)
    numbers = [int(token) for token in tokens if token.strip().isdigit()]
    if not numbers:
        raise ValueError(
            "%s: cabecalho invalido (%r). Arquivos antigos (ex.: data_output.txt) "
            "usam o formato '# Array shape: (...)' e nao podem ser lidos." % (name, line.strip()))
    return tuple(numbers)


def load(file, dim, use_cache=None):
    """Carrega um arquivo do dataset, usando cache .npy quando disponivel."""
    if use_cache is None:
        use_cache = USE_NPY_CACHE
    path = resolve_data_path(file)
    cache_path = path + ".npy"

    if use_cache and os.path.exists(cache_path):
        if not os.path.exists(path) or os.path.getmtime(cache_path) >= os.path.getmtime(path):
            return np.load(cache_path)

    if not os.path.exists(path):
        raise FileNotFoundError(
            "arquivo de dados nao encontrado: %r (procurei em %s e na raiz do projeto)"
            % (file, DATA_DIR))

    shape = read_shape(path)
    if dim == 3:
        shape = shape[:3]
    else:
        shape = shape[:2]
    data = load_data(path, shape)

    if use_cache:
        try:
            np.save(cache_path, data)
        except OSError:
            pass
    return data


def get_board(nb_moves, nb_matchs, all_plies=True):
    """Gera data_input_i.txt / data_output_i.txt a partir de Matchs.pdn.txt.

    'i' e o numero do ply: cada arquivo guarda todas as partidas naquele lance.
    O tabuleiro e sempre gravado do ponto de vista de quem tem a vez (+1 em cima
    andando para baixo), a mesma convencao usada por NN.predict em tempo de jogo.

    all_plies=False reproduz o comportamento antigo, que gravava apenas plies
    pares e somente quando ja existia dama no tabuleiro -- era isso que deixava
    metade dos arquivos do dataset (os de indice impar) 100% zerada.
    """
    get_matchs()
    data_input = np.zeros((nb_moves, nb_matchs, 8, 4), dtype=np.int8)
    data_output = np.zeros((nb_moves, nb_matchs, 128), dtype=np.int8)

    for match in range(nb_matchs):
        try:
            board = init_board()
            moves = get_moves(match)[:nb_moves]

            make_move(board, treat_move(moves[0]), 0)

            for move in range(1, len(moves)):
                board = np.negative(np.flip(board))
                if all_plies or (move % 2 == 0 and nb_damas(board) > 0):
                    data_input[move][match] = board
                    data_output[move][match] = make_move(board, treat_move(moves[move]), move)
                else:
                    make_move(board, treat_move(moves[move]), move)
        except Exception:
            continue

    for i in range(nb_moves):
        # descarta partidas sem tabuleiro utilizavel ou sem jogada valida
        indexes = [j for j in range(nb_matchs)
                   if sum_board(data_input[i][j]) != 0 and sum_board(data_output[i][j]) != 0]
        aux_in = data_input[i][indexes]
        aux_out = data_output[i][indexes]
        aux_in = np.reshape(aux_in, (len(aux_in), 8, 4))
        aux_out = np.reshape(aux_out, (len(aux_in), 128))
        save_data(aux_in, "data_input_" + str(i) + ".txt")
        save_data(aux_out, "data_output_" + str(i) + ".txt")
        print("data_input_%d.txt / data_output_%d.txt -> %d amostras" % (i, i, len(aux_in)))

def init_board():
    board = [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [-1,-1,-1,-1],
        [-1,-1,-1,-1],
        [-1,-1,-1,-1]
        ]
    return board
    
def make_move(board, move,index):
    len_moves=2 if move[-1]==0 else move[-1]+1
    m=np.zeros(len_moves,dtype=int) #Acho que nunca tera 8 pecas comidas em um movimento
    n=np.zeros(len_moves,dtype=int)
    if index%2!=0:
        for i in range (len_moves):
            move[i]=33-move[i]
    #convert 1d index to 2d
    for i in range(len_moves):
        piece=0
        m[i]
        for m[i] in range(8):
            for n[i] in range(4):
                piece=piece+1
                if piece==move[i]:
                    break
            if piece==move[i]:
                break
    
    if move[-1]==0:
        board[m[1]][n[1]]=board[m[0]][n[0]]
        board[m[0]][n[0]]=0
    else:
        make_jumps(board,m,n)
        board[m[-1]][n[-1]]=board[m[0]][n[0]]
        board[m[0]][n[0]]=0
    
    check_damas(board,m[-1],n[-1])
    
    direc=get_direc(m, n)
    
    output=np.zeros(128)
    output[to_database_index(m[0],n[0],direc,4)]=1
    ''' 
    + + = 0
    + - = 1
    - + = 2
    - - = 3  
    '''
    
    return output

def make_jumps(board,m,n):
    for i in range(len(m)-1):
        coordM=m[i+1]-m[i]
        coordN=n[i+1]-n[i]
        if coordM<0:
            coordM=coordM+1
        else:
            coordM=coordM-1
        board[m[i]+coordM][n[i]+coordN]=0
    
def check_damas(board,m,n):
    if m==0 and board[m][n]==-1:
        board[m][n]=-3
    elif m==7 and board[m][n]==1:
        board[m][n]=3
    
def nb_damas(board):
    damas=0
    for m in range (8):
        for n in range(4):
            if np.abs(board[m][n])==3:
                damas=damas+1
    return damas

def sum_board(board):
    pecas=0
    for m in range (8):
        for n in range(4):
            pecas=pecas+np.abs(board[m][n])
    return pecas
        

def get_direc(m,n):
    if m[-1]-m[0]>0:
        if m[0]%2==0:
            if n[-1]-n[0]>0:
                return 0
            else:
                return 1
        else:
            if n[-1]-n[0]==0:
                return 0
            else:
                return 1
    else:
        if m[0]%2==0:
            if n[-1]-n[0]>0:
                return 2
            else:
                return 3
        else:
            if n[-1]-n[0]==0:
                return 2
            else:
                return 3

def to_database_index(m,n,direc,col_nb):
    return (m*col_nb+n)*4+direc
def get_matchs():
    global matchs
    with open('Matchs.pdn.txt', 'r',encoding='latin-1') as file:
        data = file.read()
        
    matchs=re.split('\[Event|\n1. |\{|\}',data)
    del matchs[0]
    
    i=0
    while i<len(matchs):
        if matchs[i][0:5]!='11-15':
            del matchs[i]
            continue
        matchs[i]=matchs[i].replace('\n',' ')
        i=i+1
    file.close()

def get_moves(match):
    try:
        moves=matchs[match].split()
    except:
        return
    i=0
    while i<len(moves):
        if moves[i].find('.')!=-1: #deletar onde tiver ponto
            del moves[i]
            continue
        i=i+1
        
    return moves

def treat_move(move):
    x=move.count("x")
    move=re.split('-|x',move)
    move=np.r_[move,x]
    return move.astype(int)

def save_data(data, name, save_npy=None):
    """Grava no formato texto historico e, por padrao, tambem em .npy (cache)."""
    if save_npy is None:
        save_npy = USE_NPY_CACHE
    data = np.asarray(data)
    with open(name, 'w') as outfile:
        outfile.write('#{0}\n'.format(data.shape))
        for data_slice in data:
            np.savetxt(outfile, data_slice, fmt='%-7.2f')
            outfile.write('# New slice\n')
    if save_npy:
        try:
            np.save(name + '.npy', data)
        except OSError:
            pass

def load_data(name,shape):
    return np.loadtxt(name).reshape(shape)