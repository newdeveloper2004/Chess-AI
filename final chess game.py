import tkinter as tk
from tkinter import messagebox
import chess
import numpy as np
import torch
from PIL import Image, ImageTk
import threading
import os
from Model_Class import ChessNet


BOARD_SIZE = 8
SQUARE_SIZE = 80
WIDTH = HEIGHT = BOARD_SIZE * SQUARE_SIZE
PIECE_IMAGES_PATH = "E:/ML LAB MID/pieces/"  


PIECE_IMAGES = {
    'p': 'p.png', 'n': 'n.png', 'b': 'b.png',
    'r': 'r.png', 'q': 'q.png', 'k': 'k.png',
    'P': 'pawn.png', 'N': 'knight.png', 'B': 'bishop.png',
    'R': 'rook.png', 'Q': 'queen.png', 'K': 'king.png'
}


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")




model = ChessNet().to(device)
try:
    model.load_state_dict(torch.load("E:/ML LAB MID/models and optimizers/best_chess_model.pth", map_location=device))
except:
    print("Warning: Could not load model. Using untrained model.")
model.eval()

AI_DEPTH = 4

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

def evaluate_board(board):
    tensor = torch.tensor(board_to_tensor(board), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        val = model(tensor).item()
    return val if board.turn == chess.WHITE else -val

def alpha_beta(board, depth, alpha, beta, max_player):
    if depth == 0 or board.is_game_over():
        return evaluate_board(board)
    
    legal_moves = list(board.legal_moves)
    
    if max_player:
        value = -float('inf')
        for move in legal_moves:
            board.push(move)
            value = max(value, alpha_beta(board, depth - 1, alpha, beta, False))
            board.pop()
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = float('inf')
        for move in legal_moves:
            board.push(move)
            value = min(value, alpha_beta(board, depth - 1, alpha, beta, True))
            board.pop()
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value

def ai_move(board):
    
    best_move = None
    best_value = -float('inf') if board.turn == chess.WHITE else float('inf')
    
    for move in board.legal_moves:
        board.push(move)
        value = alpha_beta(board, AI_DEPTH - 1, -float('inf'), float('inf'), not (board.turn == chess.WHITE))
        board.pop()
        
        if board.turn == chess.WHITE:
            if value > best_value:
                best_value = value
                best_move = move
        else:
            if value < best_value:
                best_value = value
                best_move = move
    
    if best_move:
        board.push(best_move)
    
    return best_move


class ChessGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chess AI - Drag and Drop")
        self.root.geometry(f"{WIDTH + 20}x{HEIGHT + 200}")
        
        self.board = chess.Board()
        self.selected_piece = None
        self.dragging = False
        self.drag_data = {"x": 0, "y": 0}
        self.ai_thinking = False
        
       
        self.top_frame = tk.Frame(root, bg="#040404")
        self.top_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.status_label = tk.Label(
            self.top_frame, 
            text="Your turn (White)", 
            font=("Arial", 14, "bold"),
            bg="#2b2b2b",
            fg="#ffffff"
        )
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        self.reset_button = tk.Button(
            self.top_frame,
            text="New Game",
            command=self.reset_game,
            font=("Arial", 12),
            bg="#4CAF50",
            fg="white",
            padx=15,
            pady=5
        )
        self.reset_button.pack(side=tk.RIGHT, padx=10)
        
        
        self.canvas = tk.Canvas(
            root, 
            width=WIDTH, 
            height=HEIGHT,
            bg="#769656",
            cursor="hand2"
        )
        self.canvas.pack(padx=10, pady=10)
        
        self.piece_imgs = {}
        self.load_images()
        self.draw_board()
        
        
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        
        
        self.bottom_frame = tk.Frame(root, bg="#2b2b2b")
        self.bottom_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.info_label = tk.Label(
            self.bottom_frame,
            text="White pieces at bottom. Drag to move.",
            font=("Arial", 10),
            bg="#2b2b2b",
            fg="#cccccc"
        )
        self.info_label.pack()

    def load_images(self):
        
        for name, filename in PIECE_IMAGES.items():
            try:
                img_path = os.path.join(PIECE_IMAGES_PATH, filename)
                img = Image.open(img_path)
                img = img.resize((SQUARE_SIZE - 4, SQUARE_SIZE - 4), Image.Resampling.LANCZOS)
                self.piece_imgs[name] = ImageTk.PhotoImage(img)
            except:
                print(f"Warning: Could not load image for piece {name}")

    def draw_board(self):
        
        self.canvas.delete("all")
        colors = ["#EEEED2", "#769656"]
        
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x1 = c * SQUARE_SIZE
                y1 = r * SQUARE_SIZE
                x2 = x1 + SQUARE_SIZE
                y2 = y1 + SQUARE_SIZE
                
                color = colors[(r + c) % 2]
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="")
                
                
                if self.selected_piece is not None:
                    sel_row = self.selected_piece // 8
                    sel_col = self.selected_piece % 8
                    if r == sel_row and c == sel_col:
                        self.canvas.create_rectangle(x1, y1, x2, y2, fill="", outline="blue", width=3)
                
                
                piece = self.get_piece_at_square(r, c)
                if piece:
                    self.canvas.create_image(
                        x1 + SQUARE_SIZE // 2, 
                        y1 + SQUARE_SIZE // 2, 
                        image=self.piece_imgs[piece]
                    )

    def get_piece_at_square(self, row, col):
       
        sq = chess.square(col, 7 - row)
        piece = self.board.piece_at(sq)
        if piece:
            return piece.symbol()
        return None

    def get_square_from_coords(self, x, y):
        
        col = x // SQUARE_SIZE
        row = y // SQUARE_SIZE
        
        if 0 <= col < 8 and 0 <= row < 8:
            return chess.square(col, 7 - row), row, col
        return None, None, None

    def on_click(self, event):
        
        sq, row, col = self.get_square_from_coords(event.x, event.y)
        
        if sq is None:
            return
        
        piece = self.board.piece_at(sq)
        
        if self.selected_piece is None:
            
            if piece and piece.color == chess.WHITE:
                self.selected_piece = sq
                self.dragging = True
                self.drag_data["x"] = event.x
                self.drag_data["y"] = event.y
                self.draw_board()
        else:
            
            move = chess.Move(self.selected_piece, sq)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.selected_piece = None
                self.draw_board()
                self.update_status()
                
                if not self.board.is_game_over():
                    self.make_ai_move_threaded()
                else:
                    self.show_game_over()
            else:
                self.selected_piece = None
                self.draw_board()

    def on_drag(self, event):
        
        if self.selected_piece is not None and self.dragging:
            self.drag_data["x"] = event.x
            self.drag_data["y"] = event.y

    def on_release(self, event):
        
        if self.selected_piece is None:
            return
        
        sq, row, col = self.get_square_from_coords(event.x, event.y)
        
        if sq is None:
            self.selected_piece = None
            self.draw_board()
            return
        
        
        move = chess.Move(self.selected_piece, sq)
        if move in self.board.legal_moves:
            self.board.push(move)
            self.selected_piece = None
            self.dragging = False
            self.draw_board()
            self.update_status()
            
            if not self.board.is_game_over():
                self.make_ai_move_threaded()
            else:
                self.show_game_over()
        else:
            self.selected_piece = None
            self.dragging = False
            self.draw_board()

    def make_ai_move_threaded(self):
        
        self.ai_thinking = True
        self.status_label.config(text="AI thinking...", fg="#FFC107")
        self.root.update()
        
        def ai_thread():
            ai_move(self.board)
            self.ai_thinking = False
            self.root.after(0, self.on_ai_move_complete)
        
        thread = threading.Thread(target=ai_thread, daemon=True)
        thread.start()

    def on_ai_move_complete(self):
        
        self.draw_board()
        self.update_status()
        
        if self.board.is_game_over():
            self.show_game_over()

    def update_status(self):
        
        if self.board.turn == chess.WHITE:
            self.status_label.config(text="Your turn (White)", fg="#4CAF50")
        else:
            self.status_label.config(text="AI thinking... (Black)", fg="#FFC107")

    def show_game_over(self):
        
        result = self.board.result()
        
        if result == "1-0":
            messagebox.showinfo("Game Over", "White wins! You defeated the AI!")
        elif result == "0-1":
            messagebox.showinfo("Game Over", "Black wins! The AI defeated you!")
        else:
            messagebox.showinfo("Game Over", f"Game ended: {result}\n(Draw)")
        
        self.status_label.config(text="Game Over", fg="#FF5252")

    def reset_game(self):
        
        self.board = chess.Board()
        self.selected_piece = None
        self.dragging = False
        self.ai_thinking = False
        self.draw_board()
        self.status_label.config(text="Your turn (White)", fg="#4CAF50")


if __name__ == "__main__":
    root = tk.Tk()
    gui = ChessGUI(root)
    root.mainloop()