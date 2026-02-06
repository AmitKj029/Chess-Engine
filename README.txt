This project is a Python-based chess engine with an interactive graphical interface.

Requirements: Python 3.8 or later

Required libraries: pygame, numpy,tensorflow

Install dependencies:
Run the following command in your terminal or command prompt:
pip install pygame numpy tensorflow

Running the engine:

Ensure all project files are in the same directory.
Open a terminal in the project folder.

Run the main game file: python ChessMain.py

Gameplay:

The chess board will open in a graphical window.
You play as White by default.
Click a piece to select it, then click a valid square to move.
The AI will automatically respond with its move.
Use on-screen controls (if available) to reset or quit the game.

Notes:
The neural network model file (chess_model.h5) must be present in the project directory.
The engine uses a combination of classical search and neural evaluation for move selection.