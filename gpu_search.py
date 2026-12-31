import argparse
import ctypes
import glob
import os
import sys
import time
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Embedded header-less CUDA C++ kernel (compiled at runtime via NVRTC -> PTX)
# One warp (32 lanes) owns one chess game; accumulators stay in 4 regs/lane.
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;

#define MAX_PSEUDO 256
#define MAX_LEGAL 224
#define WARPS_PER_BLOCK 8

// Value-net width (768 -> HID -> 1). HID must be a multiple of 32:
// the hidden layer is split across the 32 lanes as HIDL = HID/32 values/lane,
// preserving the incremental accumulator update of the v2 NNUE simulator.
#define HID 640
#define HIDL (HID / 32)
#define MAX_TOPK 4

// Offsets inside packed lookup table g_tables (1250 x u64 = 10 KB)
#define T_KNIGHT   0
#define T_KING     64
#define T_OPP_PAWN 128
#define T_FILE     192
#define T_RANK     200
#define T_DIAG     208
#define T_ANTI     272
#define T_Z_PIECE  336
#define T_Z_CASTLE 1168
#define T_Z_EP     1184
#define T_Z_SIDE   1249

// Exactly 2048 bytes per warp (8-byte aligned) -> 16 KB/block at 8 warps/block
struct WarpScratch {
    u64 bb[12];
    u8 board[64];
    u16 pseudo[MAX_PSEUDO];
    u16 legal[MAX_LEGAL];
    float scores[MAX_LEGAL];
    int castle;
    int ep;
    int halfmove;
    int ply;
    int real_side;
    int own_ksq;
    int opp_ksq;
    int n_legal;
};

__device__ __forceinline__ u16 pack_move(int from, int to, int promo) {
    return (u16)((from & 63) | ((to & 63) << 6) | ((promo & 7) << 12));
}

__device__ __forceinline__ u8 flip_piece_id(u8 p) {
    if (p == 0) return 0;
    return (p <= 6) ? (u8)(p + 6) : (u8)(p - 6);
}

__device__ __forceinline__ u64 flip_bb_vertical(u64 x) {
    x = ((x >> 8) & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
    x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
    return (x >> 32) | (x << 32);
}

__device__ __forceinline__ u64 hyp_quint(u64 occ, int sq, u64 mask) {
    u64 o = occ & mask;
    u64 s = 1ULL << sq;
    u64 fwd = o - (s << 1);
    u64 rev = __brevll(__brevll(o) - (__brevll(s) << 1));
    return (fwd ^ rev) & mask;
}

__device__ __forceinline__ int is_square_attacked(
    int sq,
    u64 occ,
    u64 opp_p,
    u64 opp_n,
    u64 opp_bq,
    u64 opp_rq,
    u64 opp_k,
    const u64* __restrict__ T
) {
    if (T[T_OPP_PAWN + sq] & opp_p) return 1;
    if (T[T_KNIGHT + sq] & opp_n) return 1;
    if (T[T_KING + sq] & opp_k) return 1;
    u64 ortho = hyp_quint(occ, sq, T[T_FILE + (sq & 7)]) | hyp_quint(occ, sq, T[T_RANK + (sq >> 3)]);
    if (ortho & opp_rq) return 1;
    u64 diag = hyp_quint(occ, sq, T[T_DIAG + sq]) | hyp_quint(occ, sq, T[T_ANTI + sq]);
    if (diag & opp_bq) return 1;
    return 0;
}

__device__ __forceinline__ int warp_excl_sum(int val, int lane) {
    int x = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    return x - val;
}

__device__ __forceinline__ float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

__device__ __forceinline__ u64 splitmix64_next(u64 &s) {
    u64 z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float rng_u01(u64 &s) {
    return (float)(splitmix64_next(s) >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ u64 compute_zobrist(const WarpScratch &s, int lane, const u64* __restrict__ T) {
    u64 h = 0ULL;
    int p0 = s.board[lane];
    int p1 = s.board[lane + 32];
    if (p0) h ^= T[T_Z_PIECE + p0 * 64 + lane];
    if (p1) h ^= T[T_Z_PIECE + p1 * 64 + (lane + 32)];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h ^= __shfl_down_sync(0xffffffffu, h, off);
    }
    h ^= T[T_Z_CASTLE + s.castle] ^ T[T_Z_EP + s.ep + 1] ^ (s.real_side ? T[T_Z_SIDE] : 0ULL);
    return __shfl_sync(0xffffffffu, h, 0);
}

__device__ int generate_legal_moves(
    WarpScratch &s,
    int lane,
    const u64* __restrict__ T,
    int* out_in_check
) {
    u64 own_occ = s.bb[0] | s.bb[1] | s.bb[2] | s.bb[3] | s.bb[4] | s.bb[5];
    u64 opp_p = s.bb[6];
    u64 opp_n = s.bb[7];
    u64 opp_bq = s.bb[8] | s.bb[10];
    u64 opp_rq = s.bb[9] | s.bb[10];
    u64 opp_k = s.bb[11];
    u64 opp_occ = opp_p | opp_n | s.bb[8] | s.bb[9] | s.bb[10] | opp_k;
    u64 occ = own_occ | opp_occ;

    int in_check = 0;
    int can_ck = 0;
    int can_cq = 0;
    if (lane == 0) {
        in_check = is_square_attacked(s.own_ksq, occ, opp_p, opp_n, opp_bq, opp_rq, opp_k, T);
        if (!in_check) {
            if ((s.castle & 1) && s.board[4] == 6 && s.board[7] == 4 && s.board[5] == 0 && s.board[6] == 0) {
                can_ck = !is_square_attacked(5, occ, opp_p, opp_n, opp_bq, opp_rq, opp_k, T);
            }
            if ((s.castle & 2) && s.board[4] == 6 && s.board[0] == 4 && s.board[1] == 0 && s.board[2] == 0 && s.board[3] == 0) {
                can_cq = !is_square_attacked(3, occ, opp_p, opp_n, opp_bq, opp_rq, opp_k, T);
            }
        }
    }
    in_check = __shfl_sync(0xffffffffu, in_check, 0);
    can_ck = __shfl_sync(0xffffffffu, can_ck, 0);
    can_cq = __shfl_sync(0xffffffffu, can_cq, 0);
    *out_in_check = in_check;

    int ep = s.ep;
    int base = 0;

    // Two halves: lanes 0..31 handle squares 0..31, then squares 32..63.
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        int sq = lane + (half << 5);
        int p = s.board[sq];
        int r = sq >> 3;
        int f = sq & 7;

        u16 local_m[12];
        u64 atk = 0ULL;
        int cnt = 0;

        if (p == 1) {
            if (r < 7) {
                int to1 = sq + 8;
                if (s.board[to1] == 0) {
                    if (r == 6) {
                        local_m[cnt++] = pack_move(sq, to1, 2);
                        local_m[cnt++] = pack_move(sq, to1, 3);
                        local_m[cnt++] = pack_move(sq, to1, 4);
                        local_m[cnt++] = pack_move(sq, to1, 5);
                    } else {
                        local_m[cnt++] = pack_move(sq, to1, 0);
                        if (r == 1 && s.board[sq + 16] == 0) {
                            local_m[cnt++] = pack_move(sq, sq + 16, 0);
                        }
                    }
                }
                if (f > 0) {
                    int tl = sq + 7;
                    int pt = s.board[tl];
                    if (pt >= 7 || tl == ep) {
                        if (r == 6 && pt >= 7) {
                            local_m[cnt++] = pack_move(sq, tl, 2);
                            local_m[cnt++] = pack_move(sq, tl, 3);
                            local_m[cnt++] = pack_move(sq, tl, 4);
                            local_m[cnt++] = pack_move(sq, tl, 5);
                        } else {
                            local_m[cnt++] = pack_move(sq, tl, 0);
                        }
                    }
                }
                if (f < 7) {
                    int tr = sq + 9;
                    int pt = s.board[tr];
                    if (pt >= 7 || tr == ep) {
                        if (r == 6 && pt >= 7) {
                            local_m[cnt++] = pack_move(sq, tr, 2);
                            local_m[cnt++] = pack_move(sq, tr, 3);
                            local_m[cnt++] = pack_move(sq, tr, 4);
                            local_m[cnt++] = pack_move(sq, tr, 5);
                        } else {
                            local_m[cnt++] = pack_move(sq, tr, 0);
                        }
                    }
                }
            }
        } else if (p == 2) {
            atk = T[T_KNIGHT + sq] & (~own_occ);
            cnt = __popcll(atk);
        } else if (p == 3) {
            atk = (hyp_quint(occ, sq, T[T_DIAG + sq]) | hyp_quint(occ, sq, T[T_ANTI + sq])) & (~own_occ);
            cnt = __popcll(atk);
        } else if (p == 4) {
            atk = (hyp_quint(occ, sq, T[T_FILE + f]) | hyp_quint(occ, sq, T[T_RANK + r])) & (~own_occ);
            cnt = __popcll(atk);
        } else if (p == 5) {
            atk = (
                hyp_quint(occ, sq, T[T_DIAG + sq]) |
                hyp_quint(occ, sq, T[T_ANTI + sq]) |
                hyp_quint(occ, sq, T[T_FILE + f]) |
                hyp_quint(occ, sq, T[T_RANK + r])
            ) & (~own_occ);
            cnt = __popcll(atk);
        } else if (p == 6) {
            atk = T[T_KING + sq] & (~own_occ);
            if (sq == 4) {
                if (can_ck) atk |= (1ULL << 6);
                if (can_cq) atk |= (1ULL << 2);
            }
            cnt = __popcll(atk);
        }

        int off = warp_excl_sum(cnt, lane);
        int total = __shfl_sync(0xffffffffu, off + cnt, 31);
        int pos = base + off;
        if (p == 1) {
            for (int i = 0; i < cnt; ++i) {
                if (pos + i < MAX_PSEUDO) s.pseudo[pos + i] = local_m[i];
            }
        } else {
            int idx = 0;
            while (atk) {
                int to = __ffsll(atk) - 1;
                atk &= atk - 1;
                if (pos + idx < MAX_PSEUDO) s.pseudo[pos + idx] = pack_move(sq, to, 0);
                idx++;
            }
        }
        base += total;
    }

    __syncwarp(0xffffffffu);
    int n_pseudo = base < MAX_PSEUDO ? base : MAX_PSEUDO;
    int own_ksq = s.own_ksq;
    int n_legal = 0;

    // 32-lane parallel post-move legality check
    for (int i = 0; i < n_pseudo; i += 32) {
        int idx = i + lane;
        int valid = (idx < n_pseudo);
        int ok = 0;
        u16 mv = 0;
        if (valid) {
            mv = s.pseudo[idx];
            int from = mv & 63;
            int to = (mv >> 6) & 63;
            int p_from = s.board[from];
            int p_to = s.board[to];
            int diff = to > from ? (to - from) : (from - to);
            int is_ep = (p_from == 1) && (to == ep) && (p_to == 0) && (diff == 7 || diff == 9);
            u64 from_b = 1ULL << from;
            u64 to_b = 1ULL << to;
            u64 ep_cap_b = is_ep ? (1ULL << (to - 8)) : 0ULL;
            u64 cap_b = is_ep ? ep_cap_b : ((p_to >= 7) ? to_b : 0ULL);
            u64 not_cap = ~cap_b;
            u64 new_occ = (occ & (~from_b) & (~ep_cap_b)) | to_b;
            int ksq_after = (p_from == 6) ? to : own_ksq;
            ok = !is_square_attacked(
                ksq_after, new_occ,
                opp_p & not_cap,
                opp_n & not_cap,
                opp_bq & not_cap,
                opp_rq & not_cap,
                opp_k,
                T
            );
        }
        u32 mask = __ballot_sync(0xffffffffu, valid && ok);
        int w_idx = n_legal + __popc(mask & ((1u << lane) - 1u));
        if (valid && ok && w_idx < MAX_LEGAL) {
            s.legal[w_idx] = mv;
        }
        n_legal += __popc(mask);
    }

    __syncwarp(0xffffffffu);
    if (lane == 0) s.n_legal = n_legal;
    return n_legal;
}

__device__ void apply_move_board_bb(WarpScratch &s, u16 mv, int lane) {
    int from = mv & 63;
    int to = (mv >> 6) & 63;
    int promo = (mv >> 12) & 7;
    int p_from = s.board[from];
    int p_to = s.board[to];
    int diff = to > from ? (to - from) : (from - to);
    int is_ep = (p_from == 1) && (to == s.ep) && (p_to == 0) && (diff == 7 || diff == 9);
    int new_p = promo ? promo : p_from;
    int cap_p = is_ep ? 7 : p_to;
    int cap_sq = is_ep ? (to - 8) : to;
    int is_ck = (p_from == 6) && (from == 4) && (to == 6);
    int is_cq = (p_from == 6) && (from == 4) && (to == 2);

    u64 from_b = 1ULL << from;
    u64 to_b = 1ULL << to;
    u64 cap_b = (cap_p > 0) ? (1ULL << cap_sq) : 0ULL;
    u64 r_clear = is_ck ? (1ULL << 7) : (is_cq ? (1ULL << 0) : 0ULL);
    u64 r_set = is_ck ? (1ULL << 5) : (is_cq ? (1ULL << 3) : 0ULL);

    __syncwarp(0xffffffffu);
    if (lane == 0) {
        if (cap_p > 0) s.board[cap_sq] = 0;
        s.board[from] = 0;
        s.board[to] = (u8)new_p;
        if (is_ck) { s.board[7] = 0; s.board[5] = 4; }
        else if (is_cq) { s.board[0] = 0; s.board[3] = 4; }
    }
    __syncwarp(0xffffffffu);

    // Flip board vertically and swap piece colors (register-buffered, race-free)
    u8 fp0 = flip_piece_id(s.board[lane ^ 56]);
    u8 fp1 = flip_piece_id(s.board[(lane + 32) ^ 56]);
    u64 b_flip = 0ULL;
    if (lane < 12) {
        u64 b = s.bb[lane] & (~(from_b | to_b | cap_b | r_clear));
        if (lane == (new_p - 1)) b |= to_b;
        if (lane == 3) b |= r_set;
        b_flip = flip_bb_vertical(b);
    }
    __syncwarp(0xffffffffu);

    s.board[lane] = fp0;
    s.board[lane + 32] = fp1;
    if (lane < 12) {
        s.bb[lane < 6 ? lane + 6 : lane - 6] = b_flip;
    }
    if (lane == 0) {
        int nc = (p_from == 6) ? (s.castle & 12) : s.castle;
        if (from == 7 || to == 7) nc &= 14;
        if (from == 0 || to == 0) nc &= 13;
        if (to == 63) nc &= 11;
        if (to == 56) nc &= 7;
        s.castle = ((nc & 3) << 2) | ((nc >> 2) & 3);
        s.ep = (p_from == 1 && (to - from) == 16) ? ((from + 8) ^ 56) : -1;
        s.halfmove = (p_from == 1 || p_to >= 7 || is_ep) ? 0 : (s.halfmove + 1);
        int ok_after = (p_from == 6) ? to : s.own_ksq;
        s.own_ksq = s.opp_ksq ^ 56;
        s.opp_ksq = ok_after ^ 56;
        s.real_side ^= 1;
        s.ply += 1;
    }
    __syncwarp(0xffffffffu);
}

// Insufficient-material draw test (same logic as v2, usable on any WarpScratch node).
__device__ __forceinline__ int insufficient_material(const WarpScratch &s, int lane) {
    int p0 = s.board[lane];
    int p1 = s.board[lane + 32];
    int mp = ((p0 == 1 || p0 == 4 || p0 == 5 || p0 == 7 || p0 == 10 || p0 == 11) ||
              (p1 == 1 || p1 == 4 || p1 == 5 || p1 == 7 || p1 == 10 || p1 == 11)) ? 1 : 0;
    int n_cnt = (p0 == 2 || p0 == 8) + (p1 == 2 || p1 == 8);
    int b_own = (p0 == 3) + (p1 == 3);
    int b_opp = (p0 == 9) + (p1 == 9);
    int c0 = (((lane >> 3) + (lane & 7)) & 1);
    int c1 = ((((lane + 32) >> 3) + ((lane + 32) & 7)) & 1);
    int b_own_c = (p0 == 3 ? c0 : 0) + (p1 == 3 ? c1 : 0);
    int b_opp_c = (p0 == 9 ? c0 : 0) + (p1 == 9 ? c1 : 0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mp |= __shfl_down_sync(0xffffffffu, mp, off);
        n_cnt += __shfl_down_sync(0xffffffffu, n_cnt, off);
        b_own += __shfl_down_sync(0xffffffffu, b_own, off);
        b_opp += __shfl_down_sync(0xffffffffu, b_opp, off);
        b_own_c += __shfl_down_sync(0xffffffffu, b_own_c, off);
        b_opp_c += __shfl_down_sync(0xffffffffu, b_opp_c, off);
    }
    int insuff = 0;
    if (lane == 0) {
        insuff = (!mp) && (((n_cnt + b_own + b_opp) <= 1) ||
                           (n_cnt == 0 && b_own == 1 && b_opp == 1 && b_own_c == b_opp_c));
    }
    return __shfl_sync(0xffffffffu, insuff, 0);
}

// Warp-reduce a per-lane partial sum and return a uniform result on all lanes.
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_down_sync(0xffffffffu, x, off);
    return x;
}

extern "C" __global__ void chess_selfplay_kernel(
    u64* __restrict__ g_bb,
    u8* __restrict__ g_board,
    i32* __restrict__ g_state,
    u64* __restrict__ g_rng,
    float* __restrict__ g_acc_own,
    float* __restrict__ g_acc_opp,
    i16* __restrict__ g_hist_feats,
    float* __restrict__ g_hist_evals,
    u64* __restrict__ g_hist_hashes,
    i16* __restrict__ g_replay_feats,
    float* __restrict__ g_replay_targets,
    u64* __restrict__ g_replay_total,
    u64* __restrict__ g_games_done,
    const float* __restrict__ g_w1,
    const float* __restrict__ g_w2,
    const float* __restrict__ g_init_acc_own,
    const float* __restrict__ g_init_acc_opp,
    const u64* __restrict__ g_init_bb,
    const u8* __restrict__ g_init_board,
    const u64* __restrict__ T,
    float b2,
    i32 B,
    i32 steps,
    i32 max_plies,
    i32 replay_cap,
    i32 early_plies,
    float eps_early,
    float eps_late,
    float temp_early,
    float temp_late,
    float td_w,
    i32 topk
) {
    __shared__ WarpScratch smem[WARPS_PER_BLOCK];
    __shared__ WarpScratch smem_child[WARPS_PER_BLOCK];

    int local_warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int game = blockIdx.x * WARPS_PER_BLOCK + local_warp;
    if (game >= B) return;

    WarpScratch &s = smem[local_warp];
    WarpScratch &cs = smem_child[local_warp];

    // Load persistent game state once
    if (lane < 12) s.bb[lane] = g_bb[(size_t)game * 12 + lane];
    s.board[lane] = g_board[(size_t)game * 64 + lane];
    s.board[lane + 32] = g_board[(size_t)game * 64 + lane + 32];
    if (lane == 0) {
        i32* st = g_state + (size_t)game * 7;
        s.castle = st[0];
        s.ep = st[1];
        s.halfmove = st[2];
        s.ply = st[3];
        s.real_side = st[4];
        s.own_ksq = st[5];
        s.opp_ksq = st[6];
    }
    __syncwarp(0xffffffffu);

    float acc_own[HIDL];
    float acc_opp[HIDL];
    float w2[HIDL];
    #pragma unroll
    for (int k = 0; k < HIDL; ++k) {
        int col = lane + (k << 5);
        acc_own[k] = g_acc_own[(size_t)game * HID + col];
        acc_opp[k] = g_acc_opp[(size_t)game * HID + col];
        w2[k] = g_w2[col];
    }
    u64 rng = (lane == 0) ? g_rng[game] : 0ULL;

    for (int step = 0; step < steps; ++step) {
        u64 cur_hash = compute_zobrist(s, lane, T);
        int in_check = 0;
        int n_legal = generate_legal_moves(s, lane, T, &in_check);

        // Insufficient material check (32 lanes; helper shared with depth-2 child nodes)
        int p0 = s.board[lane];
        int p1 = s.board[lane + 32];
        int insuff = insufficient_material(s, lane);

        // Threefold repetition check (same side-to-move only, stride 2)
        int rep_cnt = 0;
        int start_p = s.ply - s.halfmove;
        if (start_p < 0) start_p = 0;
        const u64* hh_base = g_hist_hashes + (size_t)game * max_plies;
        for (int t = s.ply - 2 - 2 * lane; t >= start_p; t -= 64) {
            if (hh_base[t] == cur_hash) rep_cnt++;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            rep_cnt += __shfl_down_sync(0xffffffffu, rep_cnt, off);
        }
        int threefold = __shfl_sync(0xffffffffu, rep_cnt >= 2 ? 1 : 0, 0);

        int is_checkmate = (n_legal == 0) && in_check;
        int is_stalemate = (n_legal == 0) && (!in_check);
        int done_now = is_checkmate || is_stalemate || (s.halfmove >= 100) || insuff || threefold || (s.ply >= max_plies);

        if (done_now) {
            int len = s.ply;
            if (len > 0) {
                u64 ws = 0ULL;
                if (lane == 0) {
                    ws = atomicAdd(g_replay_total, (u64)len);
                    atomicAdd(g_games_done, 1ULL);
                    float outcome = is_checkmate ? 1.0f : 0.0f;
                    float* ev_row = g_hist_evals + (size_t)game * max_plies;
                    float next_t = outcome;
                    ev_row[len - 1] = outcome;
                    for (int t = len - 2; t >= 0; --t) {
                        next_t = td_w * ev_row[t] + (1.0f - td_w) * (-next_t);
                        ev_row[t] = next_t;
                    }
                }
                u32 ws_lo = __shfl_sync(0xffffffffu, (u32)(ws & 0xFFFFFFFFULL), 0);
                u32 ws_hi = __shfl_sync(0xffffffffu, (u32)(ws >> 32), 0);
                u64 write_start = ((u64)ws_hi << 32) | (u64)ws_lo;

                const i16* hf_base = g_hist_feats + (size_t)game * max_plies * 32;
                const float* ev_base = g_hist_evals + (size_t)game * max_plies;
                for (int t = 0; t < len; ++t) {
                    u64 slot = (write_start + (u64)t) % (u64)replay_cap;
                    g_replay_feats[slot * 32 + lane] = hf_base[(size_t)t * 32 + lane];
                    if (lane == 0) g_replay_targets[slot] = ev_base[t];
                }
            }

            // Reset game in place
            if (lane < 12) s.bb[lane] = g_init_bb[lane];
            s.board[lane] = g_init_board[lane];
            s.board[lane + 32] = g_init_board[lane + 32];
            if (lane == 0) {
                s.castle = 15;
                s.ep = -1;
                s.halfmove = 0;
                s.ply = 0;
                s.real_side = 0;
                s.own_ksq = 4;
                s.opp_ksq = 60;
            }
            #pragma unroll
            for (int k = 0; k < HIDL; ++k) {
                int col = lane + (k << 5);
                acc_own[k] = g_init_acc_own[col];
                acc_opp[k] = g_init_acc_opp[col];
            }
            __syncwarp(0xffffffffu);
            continue;
        }

        // ============ Depth-1 pass: incremental NNUE eval of every root legal move ============
        // All 32 lanes stay coalesced on W1; hidden layer HID is split as HIDL values/lane.
        int ep = s.ep;
        for (int i = 0; i < n_legal; ++i) {
            u16 mv = s.legal[i];
            int from = mv & 63;
            int to = (mv >> 6) & 63;
            int promo = (mv >> 12) & 7;
            int p_from = s.board[from];
            int p_to = s.board[to];
            int diff = to > from ? (to - from) : (from - to);
            int is_ep = (p_from == 1) && (to == ep) && (p_to == 0) && (diff == 7 || diff == 9);
            int new_p = promo ? promo : p_from;
            int cap_p = is_ep ? 7 : p_to;
            int cap_sq = is_ep ? (to - 8) : to;
            int is_ck = (p_from == 6) && (from == 4) && (to == 6);
            int is_cq = (p_from == 6) && (from == 4) && (to == 2);

            int f_rem = (p_from + 5) * 64 + (from ^ 56);
            int f_add = (new_p + 5) * 64 + (to ^ 56);
            int f_cap = (cap_p >= 7) ? ((cap_p - 7) * 64 + (cap_sq ^ 56)) : -1;
            int r_from = is_ck ? 7 : (is_cq ? 0 : -1);
            int r_to = is_ck ? 5 : (is_cq ? 3 : -1);
            int fr_rem = (r_from >= 0) ? (9 * 64 + (r_from ^ 56)) : -1;
            int fr_add = (r_to >= 0) ? (9 * 64 + (r_to ^ 56)) : -1;

            float psum = 0.0f;
            #pragma unroll
            for (int k = 0; k < HIDL; ++k) {
                int col = lane + (k << 5);
                float hv = acc_opp[k] + g_w1[f_add * HID + col] - g_w1[f_rem * HID + col];
                if (f_cap >= 0) hv -= g_w1[f_cap * HID + col];
                if (fr_rem >= 0) hv += g_w1[fr_add * HID + col] - g_w1[fr_rem * HID + col];
                psum += clamp01(hv) * w2[k];
            }
            psum = warp_sum(psum);
            if (lane == 0) s.scores[i] = -tanhf(psum + b2);   // value for the root side after this move
        }
        __syncwarp(0xffffffffu);

        // ============ Depth-2: full-width opponent reply for the top-K root candidates ============
        // For each candidate: clone root node -> apply root move -> generate opponent replies ->
        // evaluate every reply leaf with the same net (root-POV accumulator) -> take the minimum
        // (opponent minimises root's value). Terminal children (mate/stalemate/50-move/insufficient)
        // get their exact minimax value (+1 / 0).
        int K = topk;
        if (K > MAX_TOPK) K = MAX_TOPK;
        if (K > n_legal) K = n_legal;
        if (K > 0) {
            int cand[MAX_TOPK];
            #pragma unroll
            for (int c = 0; c < MAX_TOPK; ++c) cand[c] = 0;
            if (lane == 0) {
                for (int c = 0; c < K; ++c) {
                    int bi = 0;
                    float bs = -1e30f;
                    for (int i = 0; i < n_legal; ++i) {
                        int taken = 0;
                        for (int j = 0; j < c; ++j) if (cand[j] == i) { taken = 1; break; }
                        if (!taken && s.scores[i] > bs) { bs = s.scores[i]; bi = i; }
                    }
                    cand[c] = bi;
                }
            }
            #pragma unroll
            for (int c = 0; c < MAX_TOPK; ++c) cand[c] = __shfl_sync(0xffffffffu, cand[c], 0);

            float copp[HIDL];
            for (int ci = 0; ci < K; ++ci) {
                u16 mv = s.legal[cand[ci]];
                int from = mv & 63;
                int to = (mv >> 6) & 63;
                int promo = (mv >> 12) & 7;
                int p_from = s.board[from];
                int p_to = s.board[to];
                int diff = to > from ? (to - from) : (from - to);
                int is_ep = (p_from == 1) && (to == ep) && (p_to == 0) && (diff == 7 || diff == 9);
                int new_p = promo ? promo : p_from;
                int cap_p = is_ep ? 7 : p_to;
                int cap_sq = is_ep ? (to - 8) : to;
                int is_ck = (p_from == 6) && (from == 4) && (to == 6);
                int is_cq = (p_from == 6) && (from == 4) && (to == 2);

                // Full-board accumulator in ROOT POV after this root move (= child's acc_opp):
                int fo_rem = (p_from - 1) * 64 + from;
                int fo_add = (new_p - 1) * 64 + to;
                int fo_cap = (cap_p >= 7) ? ((cap_p - 1) * 64 + cap_sq) : -1;
                int for_rem = (is_ck || is_cq) ? (3 * 64 + (is_ck ? 7 : 0)) : -1;
                int for_add = (is_ck || is_cq) ? (3 * 64 + (is_ck ? 5 : 3)) : -1;
                #pragma unroll
                for (int k = 0; k < HIDL; ++k) {
                    int col = lane + (k << 5);
                    float v = acc_own[k] + g_w1[fo_add * HID + col] - g_w1[fo_rem * HID + col];
                    if (fo_cap >= 0) v -= g_w1[fo_cap * HID + col];
                    if (for_rem >= 0) v += g_w1[for_add * HID + col] - g_w1[for_rem * HID + col];
                    copp[k] = v;
                }

                // Clone root node into the child scratch and apply the candidate root move.
                const u64* src = (const u64*)&s;
                u64* dst = (u64*)&cs;
                for (int w = lane; w < (int)(sizeof(WarpScratch) / 8); w += 32) dst[w] = src[w];
                __syncwarp(0xffffffffu);
                apply_move_board_bb(cs, mv, lane);
                int cin_check = 0;
                int n_replies = generate_legal_moves(cs, lane, T, &cin_check);

                int child_terminal = 0;
                float child_val = 0.0f;   // value for the root side
                if (n_replies == 0) {
                    child_val = cin_check ? 1.0f : 0.0f;   // opponent mated / stalemated
                    child_terminal = 1;
                } else if (cs.halfmove >= 100 || insufficient_material(cs, lane)) {
                    child_val = 0.0f;
                    child_terminal = 1;
                }
                if (child_terminal) {
                    if (lane == 0) s.scores[cand[ci]] = child_val;
                } else {
                    float best_leaf = 1e30f;
                    int cep = cs.ep;
                    for (int i = 0; i < n_replies; ++i) {
                        u16 rmv = cs.legal[i];
                        int rf = rmv & 63;
                        int rt = (rmv >> 6) & 63;
                        int rpromo = (rmv >> 12) & 7;
                        int r_pf = cs.board[rf];
                        int r_pt = cs.board[rt];
                        int rdiff = rt > rf ? (rt - rf) : (rf - rt);
                        int r_ep = (r_pf == 1) && (rt == cep) && (r_pt == 0) && (rdiff == 7 || rdiff == 9);
                        int r_newp = rpromo ? rpromo : r_pf;
                        int r_capp = r_ep ? 7 : r_pt;
                        int r_capsq = r_ep ? (rt - 8) : rt;
                        int r_ck = (r_pf == 6) && (rf == 4) && (rt == 6);
                        int r_cq = (r_pf == 6) && (rf == 4) && (rt == 2);
                        int ga = (r_newp + 5) * 64 + (rt ^ 56);
                        int gr = (r_pf + 5) * 64 + (rf ^ 56);
                        int gc = (r_capp >= 7) ? ((r_capp - 7) * 64 + (r_capsq ^ 56)) : -1;
                        int rrk_rem = (r_ck || r_cq) ? (9 * 64 + ((r_ck ? 7 : 0) ^ 56)) : -1;
                        int rrk_add = (r_ck || r_cq) ? (9 * 64 + ((r_ck ? 5 : 3) ^ 56)) : -1;
                        float psum = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < HIDL; ++k) {
                            int col = lane + (k << 5);
                            float hv = copp[k] + g_w1[ga * HID + col] - g_w1[gr * HID + col];
                            if (gc >= 0) hv -= g_w1[gc * HID + col];
                            if (rrk_rem >= 0) hv += g_w1[rrk_add * HID + col] - g_w1[rrk_rem * HID + col];
                            psum += clamp01(hv) * w2[k];
                        }
                        psum = warp_sum(psum);
                        if (lane == 0) {
                            float lv = tanhf(psum + b2);   // value for root side after opponent's reply
                            if (lv < best_leaf) best_leaf = lv;
                        }
                    }
                    if (lane == 0) s.scores[cand[ci]] = best_leaf;
                }
                __syncwarp(0xffffffffu);
            }
        }
        __syncwarp(0xffffffffu);

        // Combined score: depth-2 minimax value for top-K candidates, depth-1 value otherwise.
        // The best combined value is the root position's TD target.
        float best_score = -1e30f;
        if (lane == 0) {
            for (int i = 0; i < n_legal; ++i) if (s.scores[i] > best_score) best_score = s.scores[i];
        }
        best_score = __shfl_sync(0xffffffffu, best_score, 0);
        __syncwarp(0xffffffffu);

        // Stochastic move selection (epsilon-random or softmax around best eval)
        int early = (s.ply < early_plies);
        float eps = early ? eps_early : eps_late;
        float temp = early ? temp_early : temp_late;
        if (temp < 1e-6f) temp = 1e-6f;
        int use_rand = 0;
        int chosen_idx = 0;
        if (lane == 0) {
            use_rand = (rng_u01(rng) < eps) ? 1 : 0;
            if (use_rand) {
                chosen_idx = (int)(rng_u01(rng) * (float)n_legal);
                if (chosen_idx >= n_legal) chosen_idx = n_legal - 1;
            }
        }
        use_rand = __shfl_sync(0xffffffffu, use_rand, 0);
        if (use_rand) {
            chosen_idx = __shfl_sync(0xffffffffu, chosen_idx, 0);
        } else {
            float inv_temp = 1.0f / temp;
            float sum_e = 0.0f;
            for (int i = lane; i < n_legal; i += 32) {
                float e = __expf((s.scores[i] - best_score) * inv_temp);
                s.scores[i] = e;
                sum_e += e;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum_e += __shfl_down_sync(0xffffffffu, sum_e, off);
            }
            __syncwarp(0xffffffffu);
            if (lane == 0) {
                float r = rng_u01(rng) * sum_e;
                float acc = 0.0f;
                chosen_idx = n_legal - 1;
                for (int i = 0; i < n_legal; ++i) {
                    acc += s.scores[i];
                    if (acc >= r) {
                        chosen_idx = i;
                        break;
                    }
                }
            }
            chosen_idx = __shfl_sync(0xffffffffu, chosen_idx, 0);
        }

        // Record current position before moving (coalesced 64-byte write)
        u32 occ_lo = __ballot_sync(0xffffffffu, p0 != 0);
        u32 occ_hi = __ballot_sync(0xffffffffu, p1 != 0);
        int n_lo = __popc(occ_lo);
        u16* ftmp = (u16*)s.scores; // reuse unused scratch
        ftmp[lane] = 768;
        __syncwarp(0xffffffffu);
        if (p0) {
            int dst = __popc(occ_lo & ((1u << lane) - 1u));
            if (dst < 32) ftmp[dst] = (u16)((p0 - 1) * 64 + lane);
        }
        if (p1) {
            int dst = n_lo + __popc(occ_hi & ((1u << lane) - 1u));
            if (dst < 32) ftmp[dst] = (u16)((p1 - 1) * 64 + (lane + 32));
        }
        __syncwarp(0xffffffffu);
        i16* hf_row = g_hist_feats + ((size_t)game * max_plies + s.ply) * 32;
        hf_row[lane] = (i16)ftmp[lane];
        if (lane == 0) {
            g_hist_evals[(size_t)game * max_plies + s.ply] = best_score;
            g_hist_hashes[(size_t)game * max_plies + s.ply] = cur_hash;
        }
        __syncwarp(0xffffffffu);

        // Update both accumulators incrementally before mutating board
        u16 mv = s.legal[chosen_idx];
        int from = mv & 63;
        int to = (mv >> 6) & 63;
        int promo = (mv >> 12) & 7;
        int p_from = s.board[from];
        int p_to = s.board[to];
        int diff = to > from ? (to - from) : (from - to);
        int is_ep = (p_from == 1) && (to == ep) && (p_to == 0) && (diff == 7 || diff == 9);
        int new_p = promo ? promo : p_from;
        int cap_p = is_ep ? 7 : p_to;
        int cap_sq = is_ep ? (to - 8) : to;
        int is_ck = (p_from == 6) && (from == 4) && (to == 6);
        int is_cq = (p_from == 6) && (from == 4) && (to == 2);

        int fo_rem = (p_from - 1) * 64 + from;
        int fo_add = (new_p - 1) * 64 + to;
        int fp_rem = (p_from + 5) * 64 + (from ^ 56);
        int fp_add = (new_p + 5) * 64 + (to ^ 56);
        int fp_cap = (cap_p >= 7) ? ((cap_p - 7) * 64 + (cap_sq ^ 56)) : -1;
        int fo_cap = (cap_p >= 7) ? ((cap_p - 1) * 64 + cap_sq) : -1;
        int r_from = is_ck ? 7 : (is_cq ? 0 : -1);
        int r_to = is_ck ? 5 : (is_cq ? 3 : -1);
        int fpr_rem = (r_from >= 0) ? (9 * 64 + (r_from ^ 56)) : -1;
        int fpr_add = (r_to >= 0) ? (9 * 64 + (r_to ^ 56)) : -1;
        int for_rem = (r_from >= 0) ? (3 * 64 + r_from) : -1;
        int for_add = (r_to >= 0) ? (3 * 64 + r_to) : -1;
        #pragma unroll
        for (int k = 0; k < HIDL; ++k) {
            int col = lane + (k << 5);
            float no = acc_opp[k] + g_w1[fp_add * HID + col] - g_w1[fp_rem * HID + col];
            float np = acc_own[k] + g_w1[fo_add * HID + col] - g_w1[fo_rem * HID + col];
            if (fp_cap >= 0) {
                no -= g_w1[fp_cap * HID + col];
                np -= g_w1[fo_cap * HID + col];
            }
            if (fpr_rem >= 0) {
                no += g_w1[fpr_add * HID + col] - g_w1[fpr_rem * HID + col];
                np += g_w1[for_add * HID + col] - g_w1[for_rem * HID + col];
            }
            acc_own[k] = no;
            acc_opp[k] = np;
        }

        apply_move_board_bb(s, mv, lane);
    }

    // Store persistent game state back once
    if (lane < 12) g_bb[(size_t)game * 12 + lane] = s.bb[lane];
    g_board[(size_t)game * 64 + lane] = s.board[lane];
    g_board[(size_t)game * 64 + lane + 32] = s.board[lane + 32];
    if (lane == 0) {
        i32* st = g_state + (size_t)game * 7;
        st[0] = s.castle;
        st[1] = s.ep;
        st[2] = s.halfmove;
        st[3] = s.ply;
        st[4] = s.real_side;
        st[5] = s.own_ksq;
        st[6] = s.opp_ksq;
        g_rng[game] = rng;
    }
    #pragma unroll
    for (int k = 0; k < HIDL; ++k) {
        int col = lane + (k << 5);
        g_acc_own[(size_t)game * HID + col] = acc_own[k];
        g_acc_opp[(size_t)game * HID + col] = acc_opp[k];
    }
}

extern "C" __global__ void recompute_acc_kernel(
    const u8* __restrict__ g_board,
    float* __restrict__ g_acc_own,
    float* __restrict__ g_acc_opp,
    const float* __restrict__ g_w1,
    const float* __restrict__ g_b1,
    i32 B
) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= B) return;
    const u8* b = g_board + (size_t)warp * 64;
    float o[HIDL], p[HIDL];
    #pragma unroll
    for (int k = 0; k < HIDL; ++k) {
        int col = lane + (k << 5);
        o[k] = g_b1[col];
        p[k] = o[k];
    }
    for (int sq = 0; sq < 64; ++sq) {
        int pc = b[sq];
        if (pc) {
            int fo = (pc - 1) * 64 + sq;
            int op = (pc <= 6) ? (pc + 6) : (pc - 6);
            int fp = (op - 1) * 64 + (sq ^ 56);
            #pragma unroll
            for (int k = 0; k < HIDL; ++k) {
                int col = lane + (k << 5);
                o[k] += g_w1[fo * HID + col];
                p[k] += g_w1[fp * HID + col];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < HIDL; ++k) {
        int col = lane + (k << 5);
        g_acc_own[(size_t)warp * HID + col] = o[k];
        g_acc_opp[(size_t)warp * HID + col] = p[k];
    }
}

extern "C" __global__ void perft_expand_kernel(
    const u64* __restrict__ g_in_bb,
    const u8* __restrict__ g_in_board,
    const i32* __restrict__ g_in_state,
    i32* __restrict__ g_out_counts,
    i32 emit,
    const i32* __restrict__ g_out_offsets,
    u64* __restrict__ g_out_bb,
    u8* __restrict__ g_out_board,
    i32* __restrict__ g_out_state,
    const u64* __restrict__ T,
    i32 N
) {
    __shared__ WarpScratch smem[WARPS_PER_BLOCK];

    int local_warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * WARPS_PER_BLOCK + local_warp;
    if (idx >= N) return;

    WarpScratch &s = smem[local_warp];
    if (lane < 12) s.bb[lane] = g_in_bb[(size_t)idx * 12 + lane];
    s.board[lane] = g_in_board[(size_t)idx * 64 + lane];
    s.board[lane + 32] = g_in_board[(size_t)idx * 64 + lane + 32];
    if (lane == 0) {
        const i32* st = g_in_state + (size_t)idx * 7;
        s.castle = st[0];
        s.ep = st[1];
        s.halfmove = st[2];
        s.ply = st[3];
        s.real_side = st[4];
        s.own_ksq = st[5];
        s.opp_ksq = st[6];
    }
    __syncwarp(0xffffffffu);

    int in_check = 0;
    int n_legal = generate_legal_moves(s, lane, T, &in_check);
    if (lane == 0) g_out_counts[idx] = n_legal;

    if (emit && n_legal > 0) {
        int base_out = g_out_offsets[idx];
        for (int m = 0; m < n_legal; ++m) {
            // Reload parent state before each child move
            if (lane < 12) s.bb[lane] = g_in_bb[(size_t)idx * 12 + lane];
            s.board[lane] = g_in_board[(size_t)idx * 64 + lane];
            s.board[lane + 32] = g_in_board[(size_t)idx * 64 + lane + 32];
            if (lane == 0) {
                const i32* st = g_in_state + (size_t)idx * 7;
                s.castle = st[0];
                s.ep = st[1];
                s.halfmove = st[2];
                s.ply = st[3];
                s.real_side = st[4];
                s.own_ksq = st[5];
                s.opp_ksq = st[6];
            }
            __syncwarp(0xffffffffu);

            apply_move_board_bb(s, s.legal[m], lane);

            int dst = base_out + m;
            if (lane < 12) g_out_bb[(size_t)dst * 12 + lane] = s.bb[lane];
            g_out_board[(size_t)dst * 64 + lane] = s.board[lane];
            g_out_board[(size_t)dst * 64 + lane + 32] = s.board[lane + 32];
            if (lane == 0) {
                i32* ost = g_out_state + (size_t)dst * 7;
                ost[0] = s.castle;
                ost[1] = s.ep;
                ost[2] = s.halfmove;
                ost[3] = s.ply;
                ost[4] = s.real_side;
                ost[5] = s.own_ksq;
                ost[6] = s.opp_ksq;
            }
            __syncwarp(0xffffffffu);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# Minimal zero-compiler NVRTC + CUDA Driver API loader (no nvcc/cl/g++)
# ---------------------------------------------------------------------------

def _find_nvrtc_dll() -> Optional[str]:
    candidates = []
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(torch_lib):
        candidates.extend(glob.glob(os.path.join(torch_lib, "nvrtc64_*.dll")))
    for p in sys.path:
        nvrtc_bin = os.path.join(p, "nvidia", "cuda_nvrtc", "bin")
        if os.path.isdir(nvrtc_bin):
            candidates.extend(glob.glob(os.path.join(nvrtc_bin, "nvrtc64_*.dll")))
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d and os.path.isdir(d):
            candidates.extend(glob.glob(os.path.join(d, "nvrtc64_*.dll")))
    candidates = [c for c in candidates if "builtins" not in os.path.basename(c).lower()]
    return sorted(candidates, reverse=True)[0] if candidates else None


class _CUDAModule:
    """Compiles CUDA C++ source via NVRTC into PyTorch's active CUDA context."""

    def __init__(self, src: str):
        # Ensure PyTorch has initialized and bound the primary CUDA context.
        _ = torch.empty(1, device="cuda")
        self.major, self.minor = torch.cuda.get_device_capability()
        self.backend = None
        self.funcs = {}

        dll_path = _find_nvrtc_dll()
        if dll_path is not None and os.name == "nt":
            self._init_ctypes(src, dll_path)
            return

        try:
            self._init_cuda_bindings(src)
            return
        except Exception as exc:
            raise RuntimeError(
                "Could not find nvrtc64_*.dll in torch\\lib, site-packages, or PATH, "
                "and cuda-bindings fallback failed.\n"
                f"Install matching NVRTC + bindings via:\n"
                f'  pip install cuda-bindings "nvidia-cuda-nvrtc=={torch.version.cuda}.*"\n'
                f"Underlying error: {exc}"
            ) from exc

    def _arch_candidates(self):
        cur = f"compute_{self.major}{self.minor}"
        archs = [cur]
        for fallback in ("compute_90", "compute_89", "compute_80"):
            if fallback != cur:
                archs.append(fallback)
        return archs

    def _init_ctypes(self, src: str, dll_path: str):
        dll_dir = os.path.dirname(dll_path)
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(dll_dir)
        nvrtc = ctypes.CDLL(dll_path)
        nvcuda = ctypes.WinDLL("nvcuda.dll")

        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        nvcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        nvcuda.cuModuleLoadData.restype = ctypes.c_int
        nvcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        nvcuda.cuModuleGetFunction.restype = ctypes.c_int
        nvcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        nvcuda.cuLaunchKernel.restype = ctypes.c_int

        ptx_buf = None
        last_log = ""
        src_b = src.encode("utf-8")
        for arch in self._arch_candidates():
            prog = ctypes.c_void_p()
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_b, b"chess_sim.cu", 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
            opts = (ctypes.c_char_p * 1)(f"--gpu-architecture={arch}".encode("ascii"))
            rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
            log_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            if log_sz.value > 1:
                lb = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, lb)
                last_log = lb.value.decode("utf-8", errors="replace")
            if rc == 0:
                ptx_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
                ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
                nvrtc.nvrtcGetPTX(prog, ptx_buf)
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                self.arch = arch
                break
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            if "invalid value for --gpu-architecture" not in last_log.lower() and "unsupported" not in last_log.lower():
                raise RuntimeError(f"NVRTC compile failed ({arch}, rc={rc}):\n{last_log}")

        if ptx_buf is None:
            raise RuntimeError(f"NVRTC compile failed for all architectures:\n{last_log}")

        mod = ctypes.c_void_p()
        rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), ptx_buf)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed (rc={rc}); check NVIDIA driver vs NVRTC PTX version.")

        self._nvcuda = nvcuda
        self._mod = mod
        self.backend = f"ctypes ({os.path.basename(dll_path)}, {self.arch})"

    def _init_cuda_bindings(self, src: str):
        from cuda.bindings import driver as cu
        from cuda.bindings import nvrtc

        def _chk(res, msg):
            if int(res[0]) != 0:
                raise RuntimeError(f"{msg}: {res[0]}")
            return res[1] if len(res) == 2 else res[1:]

        ptx_bytes = None
        last_log = ""
        src_b = src.encode("utf-8")
        for arch in self._arch_candidates():
            prog = _chk(nvrtc.nvrtcCreateProgram(src_b, b"chess_sim.cu", 0, [], []), "nvrtcCreateProgram")
            rc = nvrtc.nvrtcCompileProgram(prog, 1, [f"--gpu-architecture={arch}".encode("ascii")])[0]
            log_sz = _chk(nvrtc.nvrtcGetProgramLogSize(prog), "nvrtcGetProgramLogSize")
            if log_sz > 1:
                lbuf = bytearray(log_sz)
                _chk(nvrtc.nvrtcGetProgramLog(prog, lbuf), "nvrtcGetProgramLog")
                last_log = lbuf.decode("utf-8", errors="replace")
            if int(rc) == 0:
                ptx_sz = _chk(nvrtc.nvrtcGetPTXSize(prog), "nvrtcGetPTXSize")
                pbuf = bytearray(ptx_sz)
                _chk(nvrtc.nvrtcGetPTX(prog, pbuf), "nvrtcGetPTX")
                nvrtc.nvrtcDestroyProgram(prog)
                ptx_bytes = bytes(pbuf)
                self.arch = arch
                break
            nvrtc.nvrtcDestroyProgram(prog)
            if "invalid value" not in last_log.lower() and "unsupported" not in last_log.lower():
                raise RuntimeError(f"NVRTC compile failed ({arch}, rc={rc}):\n{last_log}")

        if ptx_bytes is None:
            raise RuntimeError(f"NVRTC compile failed for all architectures:\n{last_log}")

        self._cu = cu
        self._mod = _chk(cu.cuModuleLoadData(ptx_bytes), "cuModuleLoadData")
        self.backend = f"cuda-bindings ({self.arch})"

    def get_function(self, name: str):
        if name in self.funcs:
            return self.funcs[name]
        if self.backend.startswith("ctypes"):
            fn = ctypes.c_void_p()
            rc = self._nvcuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("ascii"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
            self.funcs[name] = fn
            return fn
        res = self._cu.cuModuleGetFunction(self._mod, name.encode("ascii"))
        if int(res[0]) != 0:
            raise RuntimeError(f"cuModuleGetFunction({name}) failed: {res[0]}")
        self.funcs[name] = res[1]
        return res[1]

    def launch(self, name: str, grid_x: int, block_x: int, args: list):
        fn = self.get_function(name)
        stream = torch.cuda.current_stream().cuda_stream
        if self.backend.startswith("ctypes"):
            c_args = []
            for typ, val in args:
                if typ == "ptr":
                    c_args.append(ctypes.c_uint64(val))
                elif typ == "i32":
                    c_args.append(ctypes.c_int32(val))
                elif typ == "f32":
                    c_args.append(ctypes.c_float(val))
                else:
                    raise ValueError(typ)
            params = (ctypes.c_void_p * len(c_args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args])
            rc = self._nvcuda.cuLaunchKernel(
                fn, grid_x, 1, 1, block_x, 1, 1, 0, ctypes.c_void_p(stream), params, None
            )
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel({name}) failed: {rc}")
        else:
            vals, types = [], []
            for typ, val in args:
                vals.append(val)
                if typ == "ptr":
                    types.append(ctypes.c_void_p)
                elif typ == "i32":
                    types.append(ctypes.c_int)
                elif typ == "f32":
                    types.append(ctypes.c_float)
                else:
                    raise ValueError(typ)
            res = self._cu.cuLaunchKernel(
                fn, grid_x, 1, 1, block_x, 1, 1, 0, stream, (tuple(vals), tuple(types)), 0
            )
            if int(res[0]) != 0:
                raise RuntimeError(f"cuLaunchKernel({name}) failed: {res[0]}")


# ---------------------------------------------------------------------------
# Lookup table builder (matches canonical encoding & Zobrist constants)
# ---------------------------------------------------------------------------

def _u64_to_i64(val: int) -> int:
    val &= (1 << 64) - 1
    return val - (1 << 64) if val >= (1 << 63) else val


def _splitmix64(seed: int) -> int:
    z = (seed + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return z ^ (z >> 31)


def _build_packed_tables(device: torch.device) -> torch.Tensor:
    knight = [0] * 64
    king = [0] * 64
    opp_pawn = [0] * 64
    file_m = [0] * 8
    rank_m = [0] * 8
    diag_m = [0] * 64
    anti_m = [0] * 64

    for f in range(8):
        file_m[f] = sum(1 << (r * 8 + f) for r in range(8))
    for r in range(8):
        rank_m[r] = sum(1 << (r * 8 + f) for f in range(8))

    for sq in range(64):
        r, f = divmod(sq, 8)
        nm = 0
        for dr, df in [(-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]:
            cr, cf = r + dr, f + df
            if 0 <= cr < 8 and 0 <= cf < 8:
                nm |= 1 << (cr * 8 + cf)
        knight[sq] = nm

        km = 0
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr == 0 and df == 0:
                    continue
                cr, cf = r + dr, f + df
                if 0 <= cr < 8 and 0 <= cf < 8:
                    km |= 1 << (cr * 8 + cf)
        king[sq] = km

        pm = 0
        if r < 7:
            if f > 0:
                pm |= 1 << ((r + 1) * 8 + (f - 1))
            if f < 7:
                pm |= 1 << ((r + 1) * 8 + (f + 1))
        opp_pawn[sq] = pm

        dm, am = 0, 0
        for s2 in range(64):
            r2, f2 = divmod(s2, 8)
            if (r2 - f2) == (r - f):
                dm |= 1 << s2
            if (r2 + f2) == (r + f):
                am |= 1 << s2
        diag_m[sq] = dm
        anti_m[sq] = am

    s = 0xC4E55B07
    z_piece = [0] * (13 * 64)
    for p in range(1, 13):
        for sq in range(64):
            s = _splitmix64(s)
            z_piece[p * 64 + sq] = s
    z_castle = []
    for _ in range(16):
        s = _splitmix64(s)
        z_castle.append(s)
    z_ep = []
    for _ in range(65):
        s = _splitmix64(s)
        z_ep.append(s)
    s = _splitmix64(s)
    z_side = [s]

    packed = knight + king + opp_pawn + file_m + rank_m + diag_m + anti_m + z_piece + z_castle + z_ep + z_side
    assert len(packed) == 1250
    return torch.tensor([_u64_to_i64(x) for x in packed], dtype=torch.int64, device=device)


INIT_BOARD_LIST = [
    4, 2, 3, 5, 6, 3, 2, 4,
    1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    7, 7, 7, 7, 7, 7, 7, 7,
    10, 8, 9, 11, 12, 9, 8, 10,
]


def _board_list_to_bb_i64(board_list) -> list:
    bb = [0] * 12
    for sq, p in enumerate(board_list):
        if p > 0:
            bb[p - 1] |= 1 << sq
    return [_u64_to_i64(x) for x in bb]


# ---------------------------------------------------------------------------
# Public Replay Buffer + Simulator API (drop-in match for v1 GPUChessSim)
# ---------------------------------------------------------------------------

class GPUReplayBuffer:
    def __init__(self, capacity: int = 1_500_000, device: str = "cuda"):
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.feats = torch.full((self.capacity, 32), 768, dtype=torch.int16, device=self.device)
        self.targets = torch.zeros((self.capacity,), dtype=torch.float32, device=self.device)
        self.total_written = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._last_total = 0

    @property
    def size(self) -> int:
        return min(self.capacity, int(self.total_written.item()))

    def consume_fresh(self) -> int:
        cur = int(self.total_written.item())
        fresh = cur - self._last_total
        self._last_total = cur
        return fresh

    @torch.no_grad()
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Keep replay sampling on-device and CUDA-graph friendly. Training calls
        # this only after at least one position has been written.
        cur_size = self.total_written[0].clamp(min=1, max=self.capacity).to(torch.float32)
        idx = (torch.rand((batch_size,), device=self.device) * cur_size).to(torch.int64)
        return self.feats[idx], self.targets[idx]

    @torch.no_grad()
    def sample_recent(self, batch_size: int, fresh_count: int) -> Tuple[torch.Tensor, torch.Tensor]:
        count = max(1, min(self.capacity, int(fresh_count)))
        total = self.total_written[0]
        start = total - count
        offsets = (torch.rand((batch_size,), device=self.device) * count).to(torch.int64)
        idx = (start + offsets) % self.capacity
        return self.feats[idx], self.targets[idx]


class GPUChessSim:
    WARPS_PER_BLOCK = 8
    HID = 640            # hidden width; must match #define HID in CUDA_SRC
    IN = 768

    def __init__(
        self,
        batch_size: int = 16384,
        max_plies: int = 320,
        eps_early: float = 0.05,
        eps_late: float = 0.01,
        temp_early: float = 0.08,
        temp_late: float = 0.015,
        early_plies: int = 30,
        td_eval_weight: float = 0.2,
        replay_capacity: int = 1_500_000,
        seed: int = 12345,
        device: str = "cuda",
        topk: int = 2,
    ):
        self.B = int(batch_size)
        self.max_plies = int(max_plies)
        self.eps_early = float(eps_early)
        self.eps_late = float(eps_late)
        self.temp_early = float(temp_early)
        self.temp_late = float(temp_late)
        self.early_plies = int(early_plies)
        self.td_eval_weight = float(td_eval_weight)
        self.device = torch.device(device)
        self.topk = max(0, min(int(topk), 4))

        self.mod = _CUDAModule(CUDA_SRC)
        self.tables = _build_packed_tables(self.device)

        self.init_board = torch.tensor(INIT_BOARD_LIST, dtype=torch.uint8, device=self.device)
        self.init_bb = torch.tensor(_board_list_to_bb_i64(INIT_BOARD_LIST), dtype=torch.int64, device=self.device)

        # Network weights (768 -> HID -> 1); HID = 640 -> 492,801 params
        HID = self.HID
        self.w1 = torch.zeros((768, HID), dtype=torch.float32, device=self.device)
        self.b1 = torch.zeros((HID,), dtype=torch.float32, device=self.device)
        self.w2 = torch.zeros((HID,), dtype=torch.float32, device=self.device)
        self.b2_val = 0.0
        self.init_acc_own = torch.zeros((HID,), dtype=torch.float32, device=self.device)
        self.init_acc_opp = torch.zeros((HID,), dtype=torch.float32, device=self.device)

        # Persistent GPU state
        self.bb = self.init_bb.unsqueeze(0).expand(self.B, 12).contiguous().clone()
        self.board = self.init_board.unsqueeze(0).expand(self.B, 64).contiguous().clone()
        st = torch.tensor([15, -1, 0, 0, 0, 4, 60], dtype=torch.int32, device=self.device)
        self.state = st.unsqueeze(0).expand(self.B, 7).contiguous().clone()
        self.rng = torch.tensor(
            [_u64_to_i64(_splitmix64(seed + i * 0x9E3779B97F4A7C15)) for i in range(self.B)],
            dtype=torch.int64,
            device=self.device,
        )
        self.acc_own = torch.zeros((self.B, HID), dtype=torch.float32, device=self.device)
        self.acc_opp = torch.zeros((self.B, HID), dtype=torch.float32, device=self.device)

        # Rollout history
        self.hist_feats = torch.full((self.B, self.max_plies, 32), 768, dtype=torch.int16, device=self.device)
        self.hist_evals = torch.zeros((self.B, self.max_plies), dtype=torch.float32, device=self.device)
        self.hist_hashes = torch.zeros((self.B, self.max_plies), dtype=torch.int64, device=self.device)

        self.replay = GPUReplayBuffer(replay_capacity, device=str(self.device))
        self.games_done_t = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self.total_plies = 0

        torch.manual_seed(0)
        self.sync_weights(
            torch.randn(768, HID, device=self.device) * 0.05,
            torch.zeros(HID, device=self.device),
            torch.randn(HID, device=self.device) * 0.05,
            torch.zeros((), device=self.device),
            recompute_live=True,
        )

    @property
    def games_completed(self) -> int:
        return int(self.games_done_t.item())

    @torch.no_grad()
    def sync_weights(
        self,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        recompute_live: bool = True,
    ):
        self.w1.copy_(w1.detach().to(self.device, torch.float32).contiguous())
        self.b1.copy_(b1.detach().to(self.device, torch.float32).view(self.HID).contiguous())
        self.w2.copy_(w2.detach().to(self.device, torch.float32).view(self.HID).contiguous())
        self.b2_val = float(b2.detach().reshape(()).item())

        # Compute exact initial-position accumulators
        own_f, opp_f = [], []
        for sq, p in enumerate(INIT_BOARD_LIST):
            if p > 0:
                own_f.append((p - 1) * 64 + sq)
                op = p + 6 if p <= 6 else p - 6
                opp_f.append((op - 1) * 64 + (sq ^ 56))
        self.init_acc_own.copy_(self.w1[torch.tensor(own_f, device=self.device)].sum(dim=0) + self.b1)
        self.init_acc_opp.copy_(self.w1[torch.tensor(opp_f, device=self.device)].sum(dim=0) + self.b1)

        if recompute_live:
            self.recompute_live_accumulators()

    @torch.no_grad()
    def recompute_live_accumulators(self):
        grid = (self.B + self.WARPS_PER_BLOCK - 1) // self.WARPS_PER_BLOCK
        self.mod.launch(
            "recompute_acc_kernel",
            grid,
            self.WARPS_PER_BLOCK * 32,
            [
                ("ptr", self.board.data_ptr()),
                ("ptr", self.acc_own.data_ptr()),
                ("ptr", self.acc_opp.data_ptr()),
                ("ptr", self.w1.data_ptr()),
                ("ptr", self.b1.data_ptr()),
                ("i32", self.B),
            ],
        )

    @torch.no_grad()
    def step_many(self, steps: int = 32):
        grid = (self.B + self.WARPS_PER_BLOCK - 1) // self.WARPS_PER_BLOCK
        self.mod.launch(
            "chess_selfplay_kernel",
            grid,
            self.WARPS_PER_BLOCK * 32,
            [
                ("ptr", self.bb.data_ptr()),
                ("ptr", self.board.data_ptr()),
                ("ptr", self.state.data_ptr()),
                ("ptr", self.rng.data_ptr()),
                ("ptr", self.acc_own.data_ptr()),
                ("ptr", self.acc_opp.data_ptr()),
                ("ptr", self.hist_feats.data_ptr()),
                ("ptr", self.hist_evals.data_ptr()),
                ("ptr", self.hist_hashes.data_ptr()),
                ("ptr", self.replay.feats.data_ptr()),
                ("ptr", self.replay.targets.data_ptr()),
                ("ptr", self.replay.total_written.data_ptr()),
                ("ptr", self.games_done_t.data_ptr()),
                ("ptr", self.w1.data_ptr()),
                ("ptr", self.w2.data_ptr()),
                ("ptr", self.init_acc_own.data_ptr()),
                ("ptr", self.init_acc_opp.data_ptr()),
                ("ptr", self.init_bb.data_ptr()),
                ("ptr", self.init_board.data_ptr()),
                ("ptr", self.tables.data_ptr()),
                ("f32", self.b2_val),
                ("i32", self.B),
                ("i32", int(steps)),
                ("i32", self.max_plies),
                ("i32", self.replay.capacity),
                ("i32", self.early_plies),
                ("f32", self.eps_early),
                ("f32", self.eps_late),
                ("f32", self.temp_early),
                ("f32", self.temp_late),
                ("f32", self.td_eval_weight),
                ("i32", self.topk),
            ],
        )
        self.total_plies += self.B * int(steps)

    @torch.no_grad()
    def generate_until_fresh(self, min_fresh_positions: int, steps_per_launch: int = 32, max_launches: int = 500) -> int:
        base = self.replay._last_total
        for _ in range(max_launches):
            self.step_many(steps_per_launch)
            if (int(self.replay.total_written.item()) - base) >= min_fresh_positions:
                break
        return self.replay.consume_fresh()


# ---------------------------------------------------------------------------
# Checkpoint loader (raw 49,281 float32 values: W1 -> b1 -> W2 -> b2)
# ---------------------------------------------------------------------------

def load_raw_checkpoint(path: str, device: torch.device):
    import numpy as np
    arr = np.fromfile(path, dtype=np.float32)
    H = GPUChessSim.HID
    expected = 768 * H + H + H + 1
    if arr.size != expected:
        raise ValueError(f"{path} has {arr.size} float32s (expected {expected}). Check header/layout.")
    idx = 0
    w1 = torch.from_numpy(arr[idx:idx + 768 * H].reshape(768, H).copy()).to(device)
    idx += 768 * H
    b1 = torch.from_numpy(arr[idx:idx + H].copy()).to(device)
    idx += H
    w2 = torch.from_numpy(arr[idx:idx + H].copy()).to(device)
    idx += H
    b2 = torch.tensor(float(arr[idx]), dtype=torch.float32, device=device)
    return w1, b1, w2, b2


# ---------------------------------------------------------------------------
# Verification suite (5-position perft + accumulator drift + smoke rollout)
# ---------------------------------------------------------------------------

def _load_fen(fen: str, device: torch.device):
    pmap = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6, "p": 7, "n": 8, "b": 9, "r": 10, "q": 11, "k": 12}
    parts = fen.split()
    board = [0] * 64
    for r_i, row in enumerate(parts[0].split("/")):
        r, f = 7 - r_i, 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                board[r * 8 + f] = pmap[ch]
                f += 1
    castle = (1 if "K" in parts[2] else 0) | (2 if "Q" in parts[2] else 0) | (4 if "k" in parts[2] else 0) | (8 if "q" in parts[2] else 0)
    ep = -1 if parts[3] == "-" else (int(parts[3][1]) - 1) * 8 + (ord(parts[3][0]) - ord("a"))
    if parts[1] == "b":
        fp = [0, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6]
        board = [fp[board[sq ^ 56]] for sq in range(64)]
        castle = ((castle & 3) << 2) | ((castle >> 2) & 3)
        ep = -1 if ep == -1 else (ep ^ 56)
    bb_t = torch.tensor([_board_list_to_bb_i64(board)], dtype=torch.int64, device=device)
    b_t = torch.tensor([board], dtype=torch.uint8, device=device)
    st_t = torch.tensor([[castle, ep, 0, 0, 0, board.index(6), board.index(12)]], dtype=torch.int32, device=device)
    return bb_t, b_t, st_t


@torch.no_grad()
def _perft_cuda(sim: GPUChessSim, bb, board, state, depth: int, chunk: int = 32768) -> int:
    n = board.shape[0]
    if n == 0:
        return 0
    total = 0
    wpb = sim.WARPS_PER_BLOCK
    dummy_i = torch.empty(1, dtype=torch.int32, device=sim.device)
    dummy_u64 = torch.empty(1, dtype=torch.int64, device=sim.device)
    dummy_u8 = torch.empty(1, dtype=torch.uint8, device=sim.device)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        m = end - start
        bb_c, b_c, st_c = bb[start:end].contiguous(), board[start:end].contiguous(), state[start:end].contiguous()
        counts = torch.empty((m,), dtype=torch.int32, device=sim.device)
        grid = (m + wpb - 1) // wpb
        sim.mod.launch(
            "perft_expand_kernel",
            grid, wpb * 32,
            [
                ("ptr", bb_c.data_ptr()), ("ptr", b_c.data_ptr()), ("ptr", st_c.data_ptr()),
                ("ptr", counts.data_ptr()), ("i32", 0), ("ptr", dummy_i.data_ptr()),
                ("ptr", dummy_u64.data_ptr()), ("ptr", dummy_u8.data_ptr()), ("ptr", dummy_i.data_ptr()),
                ("ptr", sim.tables.data_ptr()), ("i32", m),
            ],
        )
        if depth == 1:
            total += int(counts.sum().item())
        else:
            child_n = int(counts.sum().item())
            if child_n == 0:
                continue
            offsets = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts
            out_bb = torch.empty((child_n, 12), dtype=torch.int64, device=sim.device)
            out_b = torch.empty((child_n, 64), dtype=torch.uint8, device=sim.device)
            out_st = torch.empty((child_n, 7), dtype=torch.int32, device=sim.device)
            sim.mod.launch(
                "perft_expand_kernel",
                grid, wpb * 32,
                [
                    ("ptr", bb_c.data_ptr()), ("ptr", b_c.data_ptr()), ("ptr", st_c.data_ptr()),
                    ("ptr", counts.data_ptr()), ("i32", 1), ("ptr", offsets.data_ptr()),
                    ("ptr", out_bb.data_ptr()), ("ptr", out_b.data_ptr()), ("ptr", out_st.data_ptr()),
                    ("ptr", sim.tables.data_ptr()), ("i32", m),
                ],
            )
            total += _perft_cuda(sim, out_bb, out_b, out_st, depth - 1, chunk=chunk)
    return total


def run_tests():
    sim = GPUChessSim(batch_size=512, max_plies=320, device="cuda")
    print(f"Compiled CUDA kernel via {sim.mod.backend}")

    suite = [
        ("Startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", {1: 20, 2: 400, 3: 8902, 4: 197281}),
        ("Kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {1: 48, 2: 2039, 3: 97862}),
        ("Pos3 (EP pin)", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {1: 14, 2: 191, 3: 2812, 4: 43238}),
        ("Pos4 (promo/castle)", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", {1: 6, 2: 264, 3: 9467}),
        ("Pos5 (promo/check)", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {1: 44, 2: 1486, 3: 62379}),
    ]
    for name, fen, expected in suite:
        bb, b, st = _load_fen(fen, sim.device)
        for d, exp in expected.items():
            got = _perft_cuda(sim, bb, b, st, d)
            print(f"  [{'PASS' if got == exp else 'FAIL'}] {name} perft({d}) = {got} (expected {exp})")
            assert got == exp, f"{name} perft({d}): {got} != {exp}"

    # Verify incremental accumulator matches full recompute after 120 plies
    sim.step_many(60)
    sim.step_many(60)
    live_own = sim.acc_own.clone()
    live_opp = sim.acc_opp.clone()
    sim.recompute_live_accumulators()
    err_own = (live_own - sim.acc_own).abs().max().item()
    err_opp = (live_opp - sim.acc_opp).abs().max().item()
    print(f"  [{'PASS' if max(err_own, err_opp) < 1e-4 else 'FAIL'}] Accumulator drift after 120 plies: own={err_own:.2e}, opp={err_opp:.2e}")
    assert max(err_own, err_opp) < 1e-4

    # Verify self-play replay flush + finite targets + sparse forward match
    fresh = sim.generate_until_fresh(min_fresh_positions=20_000, steps_per_launch=32)
    feats, targets = sim.replay.sample(256)
    assert torch.isfinite(targets).all() and targets.abs().max().item() <= 1.0 + 1e-5
    w1_pad = torch.cat([sim.w1, torch.zeros(1, sim.HID, device=sim.device)], dim=0)
    h = (F.embedding(feats.long(), w1_pad).sum(dim=1) + sim.b1).clamp_(0.0, 1.0)
    pred = torch.tanh(h @ sim.w2 + sim.b2_val)
    assert torch.isfinite(pred).all()
    print(f"  [PASS] Rollout: {sim.games_completed} games, {fresh} fresh pos, targets [{targets.min().item():.3f}, {targets.max().item():.3f}]")


def run_bench(envs: int, steps: int, steps_per_launch: int, warmup_steps: int, max_plies: int, weights_path: Optional[str], topk: int = 2):
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.8, 26.0 / total_gb))
    torch.cuda.reset_peak_memory_stats()

    sim = GPUChessSim(batch_size=envs, max_plies=max_plies, device="cuda", topk=topk)
    if weights_path:
        w1, b1, w2, b2 = load_raw_checkpoint(weights_path, sim.device)
        sim.sync_weights(w1, b1, w2, b2, recompute_live=True)
        wlabel = os.path.basename(weights_path)
    else:
        wlabel = "random"

    print(f"Backend: {sim.mod.backend} | weights={wlabel} | HID={sim.HID} topk={sim.topk} | envs={envs} | steps_per_launch={steps_per_launch}")

    # Warmup to reach steady-state staggered game lengths
    rem = warmup_steps
    while rem > 0:
        s = min(rem, steps_per_launch)
        sim.step_many(s)
        rem -= s
    torch.cuda.synchronize()

    start_games = sim.games_completed
    start_plies = sim.total_plies
    t0 = time.perf_counter()
    rem = steps
    while rem > 0:
        s = min(rem, steps_per_launch)
        sim.step_many(s)
        rem -= s
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    games = sim.games_completed - start_games
    plies = sim.total_plies - start_plies
    avg_len = (plies / games) if games > 0 else float("nan")
    res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(
        f"envs={envs:,} | {dt:.2f}s | {games / dt:,.1f} games/sec | "
        f"{plies / dt:,.0f} plies/sec | avg_plies={avg_len:.1f} | "
        f"peak reserved VRAM={res_gb:.2f} GB"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--envs", type=int, default=16384)
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--steps-per-launch", type=int, default=32)
    p.add_argument("--warmup-steps", type=int, default=320)
    p.add_argument("--max-plies", type=int, default=320)
    p.add_argument("--weights", type=str, default=None)
    p.add_argument("--topk", type=int, default=2)
    args = p.parse_args()
    if args.test:
        run_tests()
    if args.bench or not args.test:
        run_bench(args.envs, args.steps, args.steps_per_launch, args.warmup_steps, args.max_plies, args.weights, args.topk)
