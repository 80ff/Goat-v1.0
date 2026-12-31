# Match harness

`tools/match.py` plays UCI games between two engines and writes PGN, per-game CSV and a summary.
It uses `python-chess` and needs nothing else. `tools/run_full_match.py` splits a match into
parallel chunks, and `tools/aggregate.py` merges the chunk CSVs into one combined JSON.

## Examples

Run from the repo root. `--a` and `--b` take an engine command line.

```powershell
# 20 games against another engine at 100 ms/move, 8-ply paired random openings
python tools/match.py --a "engine.exe uci runs/final.bin" --b "C:/path/to/other/engine.exe uci C:/path/to/other/weights.bin" --a-name goat --b-name other --games 20 --movetime 100 --opening-plies 8 --seed 42 --out tools/results/demo

# 100-game colour-balanced match in 4 chunks
python tools/run_full_match.py --games 100 --workers 4 --seed 1000 --movetime 100 --out tools/results/final_100g

# strict depth-2 Python reference engine instead of the C++ one
python tools/match.py --a "{python} uci.py runs/final.pt" --a-cwd . --b "engine.exe uci runs/final.bin" --games 10 --movetime 100 --out tools/results/python_vs_cpp
```

Useful flags: `--move-log` (per-move latencies), `--engine-logs` (engine stderr),
`--max-plies` (default 400), `--timeout-grace`, `--dry-run`. Run `python tools/match.py --help`
for the full list.

## Output files

Each match writes `PREFIX.pgn`, `PREFIX.csv`, `PREFIX.summary.json` and `PREFIX.summary.txt`.
Existing files with the same prefix are overwritten.

## Results in this repo

| File | What it is |
|---|---|
| `results/final_100g_combined.json`, `final_100g_part{1..4}.{pgn,summary.txt}` | 100 games vs the v1 engine, 100 ms/move: 64W 10D 26L for GOAT v1.0 |
| `results/v22_100m_vs_57m_100g_250ms_parallel_combined.json` | 100 games, 100.9M checkpoint vs 57.8M checkpoint, 250 ms/move: 48W 13D 39L |
| `results/smoke_v22_sf2100_2g.summary.txt`, `.pgn` | 2-game smoke test vs Stockfish 2100, 100 ms/move: 1 win each |

The files were written while the engine still carried its old working name, so the PGN headers
and JSON names say v2.2 / v22. The numbers are the ones quoted in the main README.
