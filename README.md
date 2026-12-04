# Key Maze - Search Simulator

A small Tkinter application that visualizes how Uniform Cost Search (UCS) and A* solve a 5 × 5 key-and-door maze. The robot must collect the key, reach a cell next to the locked door, and spend one action to unlock it.

## Features

- Run the same maze with **A*** or **UCS**.
- Advance the search one expansion at a time or run automatically.
- Edit the start, key, door, and three wall positions.
- Inspect the expanded-state log, generated alternatives, and waiting states in the fringe.
- View the final action sequence and total path cost when the door is opened.
- No external images or third-party Python packages are required.

## Requirements

- Python 3.7 or newer
- Tkinter available in your Python installation

The application uses Python's standard library. A separate `requirements.txt` is not needed.

## Run

From the project directory, run:

```bash
python3 key_maze.py
```

## How to use

1. Choose **A*** or **UCS**.
2. Use **Edit Maze / Positions** to change the coordinates if needed. Enter each position as `row,column`, with both values from 0 to 4.
3. Select **Next Step** to expand one node, or **Run Search** to continue automatically.
4. Select a row in **Search Log** to inspect that expansion's alternatives and fringe.
5. Use **Reset** to apply changed inputs and start a new search.

The application allows exactly three walls. The start, key, door, and walls must occupy distinct cells. Moves outside the 5 × 5 grid and moves through a locked door are rejected.

## Search model

A state is represented as:

```text
(row, column, has_key, door_open)
```

- Moving one cell costs 1.
- Picking up the key happens automatically when the robot enters its cell.
- Unlocking the door is a separate action that costs 1. The robot must be next to the door and carry the key.
- The goal is the state where the door is open.
- **UCS** prioritizes the lowest path cost `g(n)`.
- **A*** prioritizes `f(n) = g(n) + h(n)`. Its heuristic uses Manhattan distance: before collecting the key, it estimates the distance to the key plus the distance from the key to the door; afterward, it estimates the distance to the door.

The interface stops after 20 expanded states. Search can also stop earlier if it finds a solution or exhausts all reachable states.

## Project files

```text
key-maze-search-simulator/
├── key_maze.py
├── README.md
└── .gitignore
```
