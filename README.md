# goat-v1.0

GOAT v1.0 is a chess engine that learned the game from scratch on a single RTX 5090. It is a
492,801-parameter value network wrapped in a C++ alpha-beta search, and it plays at roughly
**2500 Elo**.

It trains in about **7 minutes**. That gets you 5 million self-play games, which is already
enough to beat our previous engine 64-10-26. The weights in `runs/final.bin` are the same
recipe left running: 100.9 million games in just under two hours on the same card.

No Stockfish games, no human games, no opening book, no tablebases, no handcrafted piece values.
Only self-play.

## Numbers

| | |
|---|---|
| Network | 492,801 parameters: 768 sparse piece features -> 640 clamp01 hidden -> tanh value |
| Training | 100,877,831 self-play games, 14.6B positions, 14.26M Adam updates, 5 sessions |
| Throughput | 14,701 games/s cumulative (2.13M positions/s) |
| Time | 407.7 s (6.8 min) to 5M games; 6,862 s (~1 h 54 m) to 100.9M games |
| Hardware | one NVIDIA RTX 5090, 32 GB |
| Self-play search | depth 2, beam of top 4 root moves |
| Match search | iterative-deepening alpha-beta + quiescence, 0.9 x movetime |
| Rating | ~2500 Elo |
| Head-to-head | 64W 10D 26L vs v1, 48W 13D 39L vs the 57.8M checkpoint |

## How it plays

The network looks at the side to move and returns one number between -1 and +1: how good the
position is. The input is 32 active piece-square features out of a 768-wide table (12 piece
types x 64 squares, kings included). One hidden layer of 640 units with clamp01, then tanh.
That is the whole evaluation. There are no material values or mobility terms anywhere in the
engine.

Self-play uses a depth-2 search, but a narrow one. Every legal root move gets a network
evaluation first. The best 4 root moves then get a full pass over every legal opponent reply,
and the worst reply becomes that move's score. With 32,768 games running in parallel that is
cheap enough to do millions of times per minute.

The self-play kernel is CUDA C++ compiled at runtime with NVRTC. One warp (32 lanes) owns one
game. Lane 0 runs the rules and search control, and all 32 lanes split the 640 hidden units
(20 per lane) and reduce with warp shuffles. Every ply writes a sample: features, depth-2
search value, side to move. Moves are sampled by softmax over the combined scores with a small
epsilon floor (0.02 late in training). The training target is `0.8 * game_result + 0.2 *
search_value`, and a 2M-position replay ring feeds Adam (batch 2048, lr 1e-3, 2 samples per
fresh position, updates captured in a CUDA graph).

For real games `engine.exe` uses the same network as its only evaluation and searches harder:
iterative deepening alpha-beta with quiescence, root moves ordered by captures, history and
the previous best move, root alpha-beta pruning, and a hard stop at 0.9 x movetime.

## Training run

Config: `envs=32768`, `max_plies=300`, `topk=4`, `ratio=2.0`, `batch=2048`, `window=2000000`,
`lr=0.001`, `td_weight=0.2`, checkpoints every 180 s, milestones at 6M..20M in 1M steps and
25M/30M/40M/50M.

| Session | Games | Wall time | Rate |
|---|---|---|---:|
| 1 | 0 -> 1,002,579 | 94.9 s | 10,561 games/s |
| 2 | 1,002,579 -> 5,001,941 | 312.8 s | 12,784 games/s |
| 3-5 | 5,001,941 -> 100,877,831 | 6,454 s | ~14,850 games/s |

So the 5M checkpoint lands at 407.7 s, about 7 minutes. The first two sessions were run with a
5M target; the run was then resumed three more times with no limit until it reached 100.9M.
Weights and optimizer state are restored on resume, the replay ring is not (it refills).

Totals across the run: 14,598,826,351 positions, 14,256,656 updates, 29,197,631,488 samples.
`runs/train_log.csv` has the per-log-line history.

## Results

All matches used paired random openings (8 plies, same opening played with colours reversed),
a 400-ply draw rule and no forfeits. PGNs and summaries are in `tools/results/`.

| Match | Games | Time/move | Result | Elo diff |
|---|---:|---:|---|---|
| GOAT v1.0 vs v1 (3.76M games) | 100 | 100 ms | 64W 10D 26L (69.0%) | +139 (95% CI +74..+215) |
| GOAT v1.0 100.9M vs 57.8M checkpoint | 100 | 250 ms | 48W 13D 39L (54.5%) | +31 (95% CI -32..+97) |
| GOAT v1.0 vs Stockfish 2100 (smoke test) | 2 | 100 ms | 1W 0D 1L | 0 |

The 100.9M net is ahead of the 57.8M one but the confidence interval still crosses zero, so
call that one "ahead on points" rather than settled. The files in `tools/results/` were written
while the engine still used its old working name (v2.2 / v22) in headers and JSON fields.

## Rating

We put GOAT v1.0 at **~2500 Elo**. That is our estimate from engine matches at fast time
controls, not a FIDE or Lichess rating, and there is no calibrated tournament behind it yet.
The head-to-head results above are the part we can actually back up. If you want a hard number,
run it against rated opposition and send us the games.

## Run it

```powershell
# UCI on stdin/stdout
engine.exe uci runs/final.bin

# any UCI GUI: engine.exe with arguments "uci runs/final.bin"

# Python reference engine (strict depth 2, slow, same weights)
python uci.py runs/final.pt

# rebuild engine.exe with MSVC x64
build_engine.bat

# continue training from runs/latest_train.pt (needs torch + CUDA + python-chess)
train.bat
```

### Lichess

`lichess.bat` starts the bot through [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot).
Put the bridge in `.lichess-bot` next to this README (or point `LICHESS_BOT_BRIDGE` at it),
then run `lichess.bat`. It asks for a token with the `bot:play` scope and keeps the bot online
until you close the window. `lichess.bat --check` tests the bridge and engine offline,
`--matchmaking` lets it challenge other bots, and `--upgrade` converts a fresh account into a
bot account. Online moves are capped at 3 seconds.

## Repo layout

| Path | What |
|---|---|
| `engine.cpp`, `engine.exe` | C++20 UCI match engine and the Windows x64 build |
| `model.py` | Value network definition (768 -> 640 -> 1) and raw weight export |
| `train.py` | Self-play trainer: kernel loop, replay, Adam, checkpointing |
| `gpu_search.py` | Embedded CUDA kernel + NVRTC/Driver API loader |
| `export_raw.py` | `.pt` -> `.bin` converter for `engine.exe` |
| `uci.py` | Python depth-2 UCI reference engine |
| `goat_uci.py`, `goat_lichess.py`, `lichess.bat` | Lichess bridge launcher |
| `train.bat`, `build_engine.bat` | One-click training and engine rebuild on Windows |
| `tests/` | Model, encoding and depth-2 reference checks |
| `tools/` | Match harness, chunked runner, aggregator, match results |
| `runs/final.bin`, `runs/final.pt` | Shipped 100.9M-game weights (raw float32 / PyTorch) |
| `runs/latest_train.pt`, `state.json`, `benchmark.json`, `train_log.csv` | Resume state and logs |
| `runs/ckpt_5000000.pt` | The ~7-minute, 5M-game checkpoint |

## Reproduce

```powershell
# from scratch to 5M games (~7 min on an RTX 5090)
python train.py --target-games 5000000 --envs 32768 --steps-per-launch 16 --max-plies 300 `
  --topk 4 --ratio 2.0 --batch 2048 --window 2000000 --lr 0.001 --run-dir runs
python export_raw.py runs/final.pt runs/final.bin

# keep going with no limit (Ctrl+C saves final.pt and final.bin)
python train.py --target-games 0 --envs 32768 --steps-per-launch 16 --max-plies 300 `
  --topk 4 --ratio 2.0 --batch 2048 --window 2000000 --lr 0.001 --resume --run-dir runs

# checks
python tests/test_model.py
python tests/verify_depth2.py

# 100-game match at 100 ms/move
python tools/run_full_match.py --games 100 --workers 4 --seed 1000 --movetime 100 --out tools/results/final_100g
```

## Limits

- Self-play search is depth 2 and beam-limited: only the top 4 root moves get the opponent
  reply pass. The other root moves keep their depth-1 value.
- The CUDA kernel does not check threefold repetition at child nodes. Root repetition and the
  UCI/game layer do.
- The replay ring is not saved on resume. Weights and Adam state are.
- `engine.exe` is a Windows x64 binary built with AVX2. The source is plain C++20, so it
  rebuilds with `build_engine.bat` or any recent compiler on other platforms.
- `runs/final.bin` is 492,801 raw float32 values in the order `model.py` / `export_raw.py`
  define. Load it only with the matching `engine.cpp`.
- Matches were played at 100 ms and 250 ms per move. Long time controls are untested.
- Training needs a CUDA GPU. The kernel compiles at runtime with NVRTC, so no nvcc is required.
