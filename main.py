import os
from _heapq import heappop, heappush

_TRANS_BIT = bytes.maketrans(b".SE#\n", b"11100")
_TRANS_ORIG = bytes.maketrans(b"SE\n", b"..#")


def _solve_corridor_jump(blk: bytes, stride: int, si: int, ei: int) -> int:
    """Bidirectional Dijkstra jumping straight 1-wide horizontal/vertical corridors."""
    pad = b"#" * stride
    orig = pad + blk.translate(_TRANS_ORIG) + pad
    si_p = si + stride
    ei_p = ei + stride
    n = len(orig)
    dist_s = [-1] * n
    dist_e = [-1] * n
    dist_s[si_p] = 0
    dist_e[ei_p] = 0
    hs = [(0, si_p)]
    he = [(0, ei_p)]
    best = 10**9
    orig_find = orig.find
    orig_rfind = orig.rfind

    while hs and he:
        if hs[0][0] + he[0][0] >= best:
            break
        if len(hs) <= len(he):
            d, p = heappop(hs)
            da_arr, db_arr, h_cur, target = dist_s, dist_e, hs, ei_p
        else:
            d, p = heappop(he)
            da_arr, db_arr, h_cur, target = dist_e, dist_s, he, si_p
        if d > da_arr[p]:
            continue

        q = p + 1
        if orig[q] == 46:
            if orig[q - stride] == 35 and orig[q + stride] == 35 and q != target:
                rw = orig_find(35, q)
                ua = orig_find(46, q - stride, rw - stride)
                da = orig_find(46, q + stride, rw + stride)
                end = rw - 1
                if ua != -1 and ua + stride < end:
                    end = ua + stride
                if da != -1 and da - stride < end:
                    end = da - stride
                if q <= target <= end and d + target - p < best:
                    best = d + target - p
                nd = d + end - p
            else:
                end = q
                nd = d + 1
            if db_arr[end] >= 0 and nd + db_arr[end] < best:
                best = nd + db_arr[end]
            if da_arr[end] == -1 or nd < da_arr[end]:
                da_arr[end] = nd
                heappush(h_cur, (nd, end))

        q = p - 1
        if orig[q] == 46:
            if orig[q - stride] == 35 and orig[q + stride] == 35 and q != target:
                lw = orig_rfind(35, 0, q)
                ua = orig_rfind(46, lw + 1 - stride, q - stride + 1)
                da = orig_rfind(46, lw + 1 + stride, q + stride + 1)
                end = lw + 1
                if ua != -1 and ua + stride > end:
                    end = ua + stride
                if da != -1 and da - stride > end:
                    end = da - stride
                if end <= target <= q and d + p - target < best:
                    best = d + p - target
                nd = d + p - end
            else:
                end = q
                nd = d + 1
            if db_arr[end] >= 0 and nd + db_arr[end] < best:
                best = nd + db_arr[end]
            if da_arr[end] == -1 or nd < da_arr[end]:
                da_arr[end] = nd
                heappush(h_cur, (nd, end))

        q = p + stride
        if orig[q] == 46:
            cnt = 1
            while orig[q - 1] == 35 and orig[q + 1] == 35 and q != target and orig[q + stride] == 46:
                q += stride
                cnt += 1
            nd = d + cnt
            if db_arr[q] >= 0 and nd + db_arr[q] < best:
                best = nd + db_arr[q]
            if da_arr[q] == -1 or nd < da_arr[q]:
                da_arr[q] = nd
                heappush(h_cur, (nd, q))

        q = p - stride
        if orig[q] == 46:
            cnt = 1
            while orig[q - 1] == 35 and orig[q + 1] == 35 and q != target and orig[q - stride] == 46:
                q -= stride
                cnt += 1
            nd = d + cnt
            if db_arr[q] >= 0 and nd + db_arr[q] < best:
                best = nd + db_arr[q]
            if da_arr[q] == -1 or nd < da_arr[q]:
                da_arr[q] = nd
                heappush(h_cur, (nd, q))

    return -1 if best >= 10**9 else best


def solve_batch(data: bytes) -> str:
    """Solve each maze in the batch (bipartite bitboard BFS, corridor jump fallback) and return one answer per line."""
    pos = data.find(b"\n") + 1
    t_count = int(data[: pos - 1])
    out = []
    out_append = out.append
    t_trans = _TRANS_BIT

    for _ in range(t_count):
        nl = data.find(b"\n", pos)
        sp_idx = data.find(b" ", pos, nl)
        r = int(data[pos:sp_idx])
        c = int(data[sp_idx + 1 : nl])
        pos = nl + 1
        stride = c + 1
        n0 = r * stride
        blk = data[pos : pos + n0]
        pos += n0

        si0 = blk.find(83)
        ei0 = blk.find(69)
        d = abs(si0 - ei0)
        if d == 1 or d == stride:
            out_append("1")
            continue

        if c & 1:
            blk2 = blk.replace(b"\n", b"#\n")
            w = c + 2
            sr, sc = divmod(si0, stride)
            er, ec = divmod(ei0, stride)
            si = sr * w + sc
            ei = er * w + ec
        else:
            blk2 = blk
            w = stride
            si = si0
            ei = ei0

        n = r * w
        if n & 1:
            blk2 += b"#"
            n += 1
        h = n >> 1
        hw = w >> 1
        hw1 = hw + 1

        ev_open = int(blk2[0::2].translate(t_trans), 2)
        od_open = int(blk2[1::2].translate(t_trans), 2)
        sp = si & 1
        ep = ei & 1
        sb = 1 << (h - 1 - (si >> 1))
        eb = 1 << (h - 1 - (ei >> 1))
        us0 = ev_open ^ (sb if sp == 0 else 0)
        us1 = od_open ^ (sb if sp == 1 else 0)
        ue0 = ev_open ^ (eb if ep == 0 else 0)
        ue1 = od_open ^ (eb if ep == 1 else 0)

        fs = sb
        fe = eb
        fsc = 1
        fec = 1
        steps = 0
        ans = -1
        chk = 128

        while fs and fe:
            if steps == chk:
                if fsc <= 6 and fec <= 6:
                    ans = _solve_corridor_jump(blk, stride, si0, ei0)
                    break
                chk = -1
            if fsc <= fec:
                if sp == 0:
                    nxt = (fs | (fs << 1) | (fs >> hw) | (fs << hw1)) & us1
                    us1 ^= nxt
                else:
                    nxt = (fs | (fs >> 1) | (fs >> hw1) | (fs << hw)) & us0
                    us0 ^= nxt
                sp ^= 1
                steps += 1
                if sp == ep and (nxt & fe):
                    ans = steps
                    break
                fs = nxt
                fsc = nxt.bit_count()
            else:
                if ep == 0:
                    nxt = (fe | (fe << 1) | (fe >> hw) | (fe << hw1)) & ue1
                    ue1 ^= nxt
                else:
                    nxt = (fe | (fe >> 1) | (fe >> hw1) | (fe << hw)) & ue0
                    ue0 ^= nxt
                ep ^= 1
                steps += 1
                if ep == sp and (nxt & fs):
                    ans = steps
                    break
                fe = nxt
                fec = nxt.bit_count()

        out_append(str(ans))

    return "\n".join(out) + "\n"


def main() -> None:
    inp_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(f for f in os.listdir(inp_dir) if f.endswith(".in"))
    with open(os.path.join(inp_dir, name), "rb") as f:
        data = f.read()
    res = solve_batch(data)
    out_name = name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="ascii") as f:
        f.write(res)


if __name__ == "__main__":
    main()
