
# Deep Learning Chess AI

A fully functioning chess bot that combines a deep learning model for position evaluation with the Alpha-Beta pruning algorithm. This project features a graphical user interface (GUI) built with Tkinter, allowing users to play against the AI directly.

## Features

- **Deep Learning Evaluation**: Uses a 5-layer Feed Forward Multilayer Perceptron (MLP) with batch normalization and dropout to evaluate chess positions.
- **Alpha-Beta Pruning**: efficient search algorithm to look ahead and select optimal moves.
- **Interactive GUI**: A drag-and-drop interface built with Python's Tkinter.
- **Trained Model**: The AI model was trained on the March 2023 Lichess open chess archive (processed 11 million positions).
- **Hardware Acceleration**: Supports CUDA for model inference if available.

## Demo

<img width="1919" height="1021" alt="Demo" src="https://github.com/user-attachments/assets/e9bdc911-b33d-4015-b109-465858fc32f4" />


## Prerequisites

Ensure you have Python installed. You will need the following Python libraries:

- `torch` (PyTorch)
- `numpy`
- `chess` (python-chess)
- `Pillow` (PIL)

You can install the dependencies using pip:

```bash
pip install torch numpy chess Pillow
```

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/chess-ai.git
    cd chess-ai
    ```

2.  Ensure you have the model weights file (`best_chess_model.pth`) and the `pieces` directory with image assets.

## Configuration

**Important**: Before running the application, you must update the file paths in `final chess game.py` to match your local directory structure.

1.  Open `final chess game.py`.
2.  **Line 15**: Update `PIECE_IMAGES_PATH` to the absolute path of your `pieces` folder.
    ```python
    PIECE_IMAGES_PATH = "C:/path/to/your/folder/pieces/" 
    ```
3.  **Line 33**: Update the path in `torch.load()` to point to your `best_chess_model.pth` file.
    ```python
    model.load_state_dict(torch.load("C:/path/to/your/folder/models and optimizers/best_chess_model.pth", map_location=device))
    ```

## Usage

Run the main script to start the game:

```bash
python "final chess game.py"
```

- Play as **White**.
- Drag and drop pieces to make a move.
- The AI (Black) will respond automatically.

## Model Architecture

The neural network (`ChessNet`) consists of:
- **Input**: 768 features (8x8 board x 12 piece types).
- **Hidden Layers**: Sizes 512, 256, 128, 64 with ReLU activation and Batch Normalization.
- **Dropout**: 0.3 dropout rate to prevent overfitting.
- **Output**: Single scalar value (Tanh activation) representing the evaluation (-1 to 1).

## Training Details

- **Dataset**: March 2023 Lichess Open Database.
- **Preprocessing**: PGN files parsed and converted to Bitboard tensor representations.
- **Training Time**: ~26 hours on CUDA.
- **Optimization**: AdamW optimizer with ReduceLROnPlateau scheduler.

## Files Structure

- `final chess game.py`: Main application entry point and GUI.
- `Model.py`: Model definition and training script.
- `Model_Class.py`: Standalone class definition for `ChessNet`.
- `preprocessing.py`: Script for processing PGN files into training data.
- `pieces/`: Directory containing chess piece images.
- `models and optimizers/`: Directory storing trained model weights.

## Acknowledgments

- Data provided by [Lichess Open Database](https://database.lichess.org/).
