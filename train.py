"""GPU self-play trainer for goat-v1.0.

* 492,801-parameter value network (768 -> 640 -> 1)
* depth-2 self-play search in a fused CUDA kernel (top-K root candidates get a
  full opponent reply pass; all other root moves keep their depth-1 value)
* replay buffer + Adam training, all on the GPU
* self-play only: no Stockfish, human games, books or handcrafted piece values
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch

from model import HID, PAD, ValueNet, parameter_counts, save_checkpoint, load_checkpoint
from gpu_search import GPUChessSim

ROOT = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--target-games", type=int, default=5_000_000, help="cumulative self-play games (0 = no limit)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="optional session wall clock limit")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--envs", type=int, default=32768)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--steps-per-launch", type=int, default=16)
    p.add_argument("--topk", type=int, default=2, help="root candidates that get a depth-2 opponent pass")
    p.add_argument("--ratio", type=float, default=2.0, help="training samples per fresh position")
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--window", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--td-weight", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--milestones", type=str, default="1000000,2500000,5000000")
    p.add_argument("--checkpoint-every-sec", type=float, default=90.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--no-graph", action="store_true", help="disable CUDA-graph training updates")
    p.add_argument("--no-embedding-pad-check", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def init_net(seed: int) -> ValueNet:
    torch.manual_seed(seed)
    net = ValueNet(HID)
    with torch.no_grad():
        net.W.weight.normal_(0.0, 0.05)
        net.W.weight[PAD].zero_()
        net.b1.fill_(0.1)
        net.w2.zero_()
        net.b2.zero_()
    return net


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    dev = torch.device("cuda")
    a.run_dir = a.run_dir.resolve()
    a.run_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision("high")
    start_proc = time.time()
    log_path = a.run_dir / "train_log.csv"
    state_path = a.run_dir / "state.json"
    latest_infer = a.run_dir / "latest.pt"
    latest_train = a.run_dir / "latest_train.pt"

    stats = {
        "games": 0, "positions": 0, "updates": 0, "samples": 0,
        "training_seconds": 0.0, "sessions": 0, "total_wall_seconds": 0.0,
    }
    if a.resume and latest_train.exists():
        net, meta = load_checkpoint(latest_train, map_location=dev)
        net.to(dev)
        if "stats" in meta:
            stats.update(meta["stats"])
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, fused=True, capturable=True)
        if "opt" in meta:
            opt.load_state_dict(meta["opt"])
        print(f"resumed at {stats['games']:,} games / {stats['positions']:,} positions", flush=True)
    else:
        net = init_net(a.seed).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr, fused=True, capturable=True)
    net.train()

    # Replay starts empty after a resume (by design, and documented).
    sim = GPUChessSim(
        batch_size=a.envs,
        max_plies=a.max_plies,
        replay_capacity=a.window,
        topk=a.topk,
        td_eval_weight=a.td_weight,
        device="cuda",
    )
    with torch.no_grad():
        sim.sync_weights(net.W.weight[:768], net.b1, net.w2, net.b2[0], recompute_live=True)
    torch.cuda.synchronize()
    setup_seconds = time.time() - start_proc
    print(f"GPU {torch.cuda.get_device_name()} | params used={parameter_counts()['used']:,} total={parameter_counts()['including_padding_row']:,} | "
          f"envs={a.envs:,} steps={a.steps_per_launch} topk={a.topk} max_plies={a.max_plies} replay={a.window:,} | setup {setup_seconds:.1f}s", flush=True)

    unlimited = a.target_games <= 0
    milestone_set = {int(x) for x in a.milestones.split(",") if x.strip()}
    if not unlimited:
        milestone_set.add(a.target_games)
    milestones = sorted(milestone_set)
    saved_milestones = set()
    if a.resume and (a.run_dir / "state.json").exists():
        try:
            state_meta = json.loads((a.run_dir / "state.json").read_text())
            saved_milestones = set(state_meta.get("saved_milestones", [])) | set(
                state_meta.get("stats", {}).get("saved_milestones", [])
            )
        except Exception:
            pass
    if unlimited:
        print("No game limit set: training continues until stopped (Ctrl+C).", flush=True)
    log_new = not log_path.exists()
    # Keep the log handle open for the whole run.
    f = log_path.open("a", newline="")
    w = csv.writer(f)
    if log_new:
        w.writerow(["elapsed_s", "games", "games_per_s", "fresh_positions", "positions_per_s",
                    "loss", "avg_plies", "updates", "samples", "vram_gb", "milestone"])
        f.flush()

    start_games = stats["games"]
    start_positions = stats["positions"]
    start_train_seconds = float(stats["training_seconds"])
    base_total_wall = float(stats.get("total_wall_seconds", 0.0))
    session_start = time.time()
    stats["sessions"] = int(stats.get("sessions", 0)) + 1
    credit = 0.0
    loss_acc = torch.zeros((), device=dev)
    loss_n = 0
    last_log = 0
    last_print = session_start
    last_save = session_start
    last_games_for_save = start_games
    base_games = sim.games_completed
    base_positions = sim.replay._last_total
    step_i = 0
    timing = {"generate": 0.0, "train": 0.0, "sync": 0.0, "other": 0.0}
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    train_graph = None

    def eager_step(n_valid: int):
        idx = torch.randint(0, n_valid, (a.batch,), device=dev)
        feats = sim.replay.feats[idx].long()
        target = sim.replay.targets[idx]
        opt.zero_grad(set_to_none=True)
        pred = net(feats)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            loss_acc.add_(loss.detach())

    def build_train_graph():
        nonlocal train_graph
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                eager_step(a.window)
        torch.cuda.current_stream().wait_stream(side)
        opt.zero_grad(set_to_none=True)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=side):
            idx = torch.randint(0, a.window, (a.batch,), device=dev)
            feats = sim.replay.feats[idx].long()
            target = sim.replay.targets[idx]
            opt.zero_grad(set_to_none=True)
            pred = net(feats)
            loss = ((pred - target) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                loss_acc.add_(loss.detach())
        torch.cuda.synchronize()
        train_graph = g
        print(f"captured CUDA training graph (batch={a.batch}, warmup updates=2)", flush=True)

    def save_all(final=False):
        nonlocal last_save, last_games_for_save
        stats["training_seconds"] = start_train_seconds + (time.time() - session_start)
        stats["total_wall_seconds"] = base_total_wall + (time.time() - session_start)
        stats["saved_milestones"] = sorted(saved_milestones)
        meta = {"stats": stats, "config": config, "parameter_counts": parameter_counts()}
        save_checkpoint(latest_infer, net, **meta)
        save_checkpoint(latest_train, net, optimizer=opt.state_dict(), **meta)
        state_path.write_text(json.dumps(meta, indent=2))
        last_save = time.time()
        last_games_for_save = stats["games"]

    if not (a.resume and latest_train.exists()):
        save_all()

    try:
        while unlimited or stats["games"] < a.target_games:
            if a.max_seconds and (time.time() - session_start) >= a.max_seconds:
                break
            before_games = sim.games_completed
            before_pos = int(sim.replay.total_written.item())
            t0 = time.perf_counter()
            sim.step_many(a.steps_per_launch)
            torch.cuda.synchronize()
            timing["generate"] += time.perf_counter() - t0
            games_done = sim.games_completed - before_games
            total_written = int(sim.replay.total_written.item())
            fresh = total_written - before_pos
            if fresh > 0:
                # consume_fresh is just used to keep the simulator's internal accounting consistent
                sim.replay.consume_fresh()
                stats["games"] += games_done
                stats["positions"] += fresh
                credit += fresh * a.ratio
                n_updates_this = 0
                n_valid = min(total_written, a.window)
                t0 = time.perf_counter()
                while credit >= a.batch:
                    if not a.no_graph and train_graph is None and total_written >= a.window:
                        # Building the graph executes two warmup updates; account
                        # for them as real training steps.
                        build_train_graph()
                        credit -= 2 * a.batch
                        stats["updates"] += 2
                        stats["samples"] += 2 * a.batch
                        loss_n += 2
                        n_updates_this += 2
                        continue
                    if train_graph is not None:
                        train_graph.replay()
                    else:
                        eager_step(n_valid)
                    loss_n += 1
                    credit -= a.batch
                    stats["updates"] += 1
                    stats["samples"] += a.batch
                    n_updates_this += 1
                torch.cuda.synchronize()
                timing["train"] += time.perf_counter() - t0
                if n_updates_this:
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        sim.sync_weights(net.W.weight[:768], net.b1, net.w2, net.b2[0], recompute_live=True)
                    torch.cuda.synchronize()
                    timing["sync"] += time.perf_counter() - t0
                step_i += 1
                now = time.time()
                elapsed = now - session_start
                total_elapsed = float(stats.get("total_wall_seconds", 0.0)) + elapsed
                if now - last_print >= 3.0 or (not unlimited and stats["games"] >= a.target_games):
                    loss_val = float((loss_acc / max(1, loss_n)).item()) if loss_n else float("nan")
                    loss_acc.zero_(); loss_n = 0
                    avg_plies = fresh / max(1, games_done) if games_done else 0.0
                    session_rate = (stats["games"] - start_games) / max(1e-9, elapsed)
                    cumulative_train_s = start_train_seconds + elapsed
                    cumulative_rate = (stats["games"] - 0) / max(1e-9, cumulative_train_s)
                    vram = torch.cuda.max_memory_reserved() / (1024 ** 3)
                    print(f"{elapsed:7.1f}s games {stats['games']:>10,} | session {session_rate:8.0f} games/s cumulative {cumulative_rate:8.0f}/s | "
                          f"fresh {fresh:,} avg_plies {avg_plies:.1f} | updates {stats['updates']:,} loss {loss_val:.4f} | vram {vram:.2f}GB", flush=True)
                    last_print = now
                    milestone_hit = ""
                    for m in milestones:
                        if stats["games"] >= m and m not in saved_milestones:
                            saved_milestones.add(m)
                            p = a.run_dir / f"ckpt_{m}.pt"
                            stats["training_seconds"] = start_train_seconds + elapsed
                            stats["saved_milestones"] = sorted(saved_milestones)
                            meta = {"stats": stats, "config": config, "parameter_counts": parameter_counts()}
                            save_checkpoint(p, net, **meta)
                            save_checkpoint(a.run_dir / "latest_train.pt", net, optimizer=opt.state_dict(), **meta)
                            state_path.write_text(json.dumps({**meta, "optimizer": "latest_train.pt"}, indent=2))
                            milestone_hit = f" saved {p.name}"
                            last_save = now
                            last_games_for_save = stats["games"]
                    if milestone_hit:
                        print("milestone:" + milestone_hit, flush=True)
                    w.writerow([round(elapsed, 2), stats["games"], round(session_rate),
                                fresh, round(fresh / max(1e-9, elapsed)), round(loss_val, 4),
                                round(avg_plies, 1), stats["updates"], stats["samples"],
                                round(vram, 2), milestone_hit])
                    f.flush()
            # periodic save even between messages
            if time.time() - last_save > a.checkpoint_every_sec:
                save_all()
            if not unlimited and stats["games"] >= a.target_games:
                break
            if step_i % max(1, a.log_every) == 0 and stats["games"] > start_games:
                pass
    except KeyboardInterrupt:
        print("interrupted; saving...", flush=True)
    finally:
        elapsed = time.time() - session_start
        stats["training_seconds"] = start_train_seconds + elapsed
        stats["total_wall_seconds"] = base_total_wall + elapsed
        stats["saved_milestones"] = sorted(saved_milestones)
        # Save final inference checkpoint and resumable checkpoint.
        final_path = a.run_dir / "final.pt"
        meta = {"stats": stats, "config": config, "parameter_counts": parameter_counts()}
        save_checkpoint(final_path, net, **meta)
        save_checkpoint(latest_infer, net, **meta)
        save_checkpoint(latest_train, net, optimizer=opt.state_dict(), **meta)
        state_path.write_text(json.dumps({**meta, "optimizer": "latest_train.pt"}, indent=2))
        try:
            raw = torch.cat([
                net.W.weight[:768].reshape(-1), net.b1, net.w2, net.b2.reshape(1)
            ]).detach().float().cpu().numpy()
            raw.tofile(a.run_dir / "final.bin")
            print(f"wrote {a.run_dir / 'final.bin'} {raw.size} floats", flush=True)
        except Exception as exc:
            print(f"raw export failed: {exc}", flush=True)
        try:
            f.close()
        except Exception:
            pass
        session_elapsed = time.time() - session_start
        session_games = stats["games"] - start_games
        result = {
            "params_used": parameter_counts()["used"],
            "params_including_padding": parameter_counts()["including_padding_row"],
            "total_games": stats["games"],
            "total_positions": stats["positions"],
            "sessions": stats["sessions"],
            "training_seconds_cumulative": stats["training_seconds"],
            "games_per_sec_cumulative": stats["games"] / max(1e-9, stats["training_seconds"]),
            "positions_per_sec_cumulative": stats["positions"] / max(1e-9, stats["training_seconds"]),
            "session_games": session_games,
            "session_training_seconds": session_elapsed,
            "session_games_per_sec": session_games / max(1e-9, session_elapsed),
            "session_wall_seconds_including_setup": time.time() - start_proc,
            "setup_seconds_this_session": setup_seconds,
            "updates": stats["updates"],
            "samples": stats["samples"],
            "topk": a.topk,
            "max_plies": a.max_plies,
            "envs": a.envs,
            "device": torch.cuda.get_device_name(),
            "timing_seconds_session": timing,
            "config": config,
        }
        (a.run_dir / "benchmark.json").write_text(json.dumps(result, indent=2))
        print(f"saved {final_path} | total games {stats['games']:,} | training {stats['training_seconds']:.1f}s | "
              f"cumulative {result['games_per_sec_cumulative']:,.0f} games/s | session {result['session_games_per_sec']:,.0f} games/s", flush=True)


if __name__ == "__main__":
    main()
