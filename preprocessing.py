import chess.pgn
import numpy as np
import os
def board_to_tensor(board):
    vec = np.zeros((8, 8, 12), dtype=np.float32)
    piece_map = board.piece_map()
    for square, piece in piece_map.items():
        row = square // 8
        col = square % 8
        piece_t = piece.piece_type - 1
        channel = piece_t + (0 if piece.color == chess.WHITE else 6)
        vec[row, col, channel] = 1
    return vec.flatten()
save_dir = r"D:\chessdataset2\processed_chunks"
os.makedirs(save_dir, exist_ok=True)
x = []
y = []
ch_index = 0
ch_size = 5000
with open(r"D:\chessdataset2\ChessDataset\lichess_db_standard_rated_2025-09.pgn") as pgn:
    for i in range(1500000):
        game = chess.pgn.read_game(pgn)
        if game is None:
            break
        result = game.headers.get("Result")
        if result == "1-0":
            label = 1
        elif result == "0-1":
            label = -1
        else:
            label = 0
        board = game.board()
        for move in game.mainline_moves():
            x.append(board_to_tensor(board))
            y.append(label)
            board.push(move)
        if len(x) >= ch_size:
            x_np = np.array(x, dtype=np.float32)
            y_np = np.array(y, dtype=np.int8)
            np.savez(os.path.join(save_dir, f"chunk_{ch_index}.npz"), x=x_np, y=y_np)
            print(f"Saved chunk {ch_index} with {len(x)} positions")
            x, y = [], []
            ch_index += 1
if len(x) > 0:
    x_np = np.array(x, dtype=np.float32)
    y_np = np.array(y, dtype=np.int8)
    np.savez(os.path.join(save_dir, f"chunk_{ch_index}.npz"), x=x_np, y=y_np)
    print(f"Saved chunk {ch_index} with {len(x)} positions")

print("preprocessing complete")