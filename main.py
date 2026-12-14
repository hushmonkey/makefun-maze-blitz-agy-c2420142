import os
from collections import deque

FLIP = bytes.maketrans(b".SE#\n", b"11100")


def bfs_plain(grid, rows, cols, src, dst):
    dist = {src: 0}
    q = deque([src])
    while q:
        r, c = q.popleft()
        d = dist[(r, c)] + 1
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in dist and grid[nr * (cols + 1) + nc] != 35:
                if (nr, nc) == dst:
                    return d
                dist[(nr, nc)] = d
                q.append((nr, nc))
    return -1


def one_maze(block, rows, cols):
    pitch = cols + 1
    s_pos = block.find(b"S")
    e_pos = block.find(b"E")
    if abs(s_pos - e_pos) in (1, pitch):
        return 1
    if cols % 2:
        grid = block.replace(b"\n", b"#\n")
        width = cols + 2
        sr, sc = divmod(s_pos, pitch)
        er, ec = divmod(e_pos, pitch)
        s_pos, e_pos = sr * width + sc, er * width + ec
    else:
        grid, width = block, pitch
    total = rows * width
    if total % 2:
        grid += b"#"
        total += 1
    half = total // 2
    hw = width // 2
    ev = int(grid[0::2].translate(FLIP), 2)
    od = int(grid[1::2].translate(FLIP), 2)
    ps, pe = s_pos & 1, e_pos & 1
    bs = 1 << (half - 1 - (s_pos >> 1))
    be = 1 << (half - 1 - (e_pos >> 1))
    seen_s = [ev ^ (bs if ps == 0 else 0), od ^ (bs if ps == 1 else 0)]
    seen_e = [ev ^ (be if pe == 0 else 0), od ^ (be if pe == 1 else 0)]
    front_s, front_e = bs, be
    size_s = size_e = 1
    depth = 0
    while front_s and front_e:
        if depth == 200:
            return bfs_plain(block, rows, cols,
                               divmod(block.find(b"S"), pitch),
                               divmod(block.find(b"E"), pitch))
        if size_s <= size_e:
            if ps == 0:
                grown = (front_s | front_s << 1 | front_s >> hw | front_s << (hw + 1)) & seen_s[1]
                seen_s[1] ^= grown
            else:
                grown = (front_s | front_s >> 1 | front_s >> (hw + 1) | front_s << hw) & seen_s[0]
                seen_s[0] ^= grown
            ps ^= 1
            depth += 1
            if ps == pe and grown & front_e:
                return depth
            front_s, size_s = grown, grown.bit_count()
        else:
            if pe == 0:
                grown = (front_e | front_e << 1 | front_e >> hw | front_e << (hw + 1)) & seen_e[1]
                seen_e[1] ^= grown
            else:
                grown = (front_e | front_e >> 1 | front_e >> (hw + 1) | front_e << hw) & seen_e[0]
                seen_e[0] ^= grown
            pe ^= 1
            depth += 1
            if pe == ps and grown & front_s:
                return depth
            front_e, size_e = grown, grown.bit_count()
    return -1


def run_batch(data):
    cut = data.find(b"\n")
    count = int(data[:cut])
    pos = cut + 1
    out = []
    for _ in range(count):
        nl = data.find(b"\n", pos)
        sp = data.find(b" ", pos, nl)
        rows, cols = int(data[pos:sp]), int(data[sp + 1:nl])
        pos = nl + 1
        span = rows * (cols + 1)
        out.append(str(one_maze(data[pos:pos + span], rows, cols)))
        pos += span
    return ("\n".join(out) + "\n").encode()


def main():
    src_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    # ponytail: single os.read/os.write + os._exit(0); safe here because the
    # one output write completes before exit, no buffered data is pending.
    name = next(n for n in os.listdir(src_dir) if n.endswith(".in"))
    fd = os.open(os.path.join(src_dir, name), os.O_RDONLY)
    payload = os.read(fd, 1 << 24)
    os.close(fd)
    result = run_batch(payload)
    fd = os.open(os.path.join(dst_dir, name[:-3] + ".out"),
                 os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(fd, result)
    os.close(fd)
    os._exit(0)


if __name__ == "__main__":
    main()
