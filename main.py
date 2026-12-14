import os

# translate raw maze bytes into bit chars: '.'/'S'/'E' -> 1, '#'/'\n' -> 0
BITS = bytes.maketrans(b".SE#\n", b"11100")
# translate back to plain open/wall bytes for corridor walks
PLAIN = bytes.maketrans(b"SE\n", b"..#")


def corridor_solve(block, step, start, goal):
    """Two-ended Dijkstra that leaps over straight 1-wide segments in one pop."""
    from _heapq import heappop, heappush

    rim = b"#" * step
    field = rim + block.translate(PLAIN) + rim
    pos_s = start + step
    pos_e = goal + step
    size = len(field)
    dist_s = [-1] * size
    dist_e = [-1] * size
    dist_s[pos_s] = 0
    dist_e[pos_e] = 0
    heap_s = [(0, pos_s)]
    heap_e = [(0, pos_e)]
    best = 10 ** 9
    find = field.find
    rfind = field.rfind

    while heap_s and heap_e:
        if heap_s[0][0] + heap_e[0][0] >= best:
            break
        if len(heap_s) <= len(heap_e):
            cost, at = heappop(heap_s)
            own, other, mine, theirs = dist_s, dist_e, heap_s, pos_e
        else:
            cost, at = heappop(heap_e)
            own, other, mine, theirs = dist_e, dist_s, heap_e, pos_s
        if cost > own[at]:
            continue

        # step right
        nxt = at + 1
        if field[nxt] == 46:
            if field[nxt - step] == 35 and field[nxt + step] == 35 and nxt != theirs:
                wall_r = find(35, nxt)
                up_open = find(46, nxt - step, wall_r - step)
                down_open = find(46, nxt + step, wall_r + step)
                end = wall_r - 1
                if up_open != -1 and up_open + step < end:
                    end = up_open + step
                if down_open != -1 and down_open - step < end:
                    end = down_open - step
                if nxt <= theirs <= end and cost + theirs - at < best:
                    best = cost + theirs - at
                new_cost = cost + end - at
            else:
                end = nxt
                new_cost = cost + 1
            if other[end] >= 0 and new_cost + other[end] < best:
                best = new_cost + other[end]
            if own[end] == -1 or new_cost < own[end]:
                own[end] = new_cost
                heappush(mine, (new_cost, end))

        # step left
        nxt = at - 1
        if field[nxt] == 46:
            if field[nxt - step] == 35 and field[nxt + step] == 35 and nxt != theirs:
                wall_l = rfind(35, 0, nxt)
                up_open = rfind(46, wall_l + 1 - step, nxt - step + 1)
                down_open = rfind(46, wall_l + 1 + step, nxt + step + 1)
                end = wall_l + 1
                if up_open != -1 and up_open + step > end:
                    end = up_open + step
                if down_open != -1 and down_open - step > end:
                    end = down_open - step
                if end <= theirs <= nxt and cost + at - theirs < best:
                    best = cost + at - theirs
                new_cost = cost + at - end
            else:
                end = nxt
                new_cost = cost + 1
            if other[end] >= 0 and new_cost + other[end] < best:
                best = new_cost + other[end]
            if own[end] == -1 or new_cost < own[end]:
                own[end] = new_cost
                heappush(mine, (new_cost, end))

        # step down (walk the vertical run cell by cell)
        nxt = at + step
        if field[nxt] == 46:
            run = 1
            while field[nxt - 1] == 35 and field[nxt + 1] == 35 and nxt != theirs and field[nxt + step] == 46:
                nxt += step
                run += 1
            new_cost = cost + run
            if other[nxt] >= 0 and new_cost + other[nxt] < best:
                best = new_cost + other[nxt]
            if own[nxt] == -1 or new_cost < own[nxt]:
                own[nxt] = new_cost
                heappush(mine, (new_cost, nxt))

        # step up (walk the vertical run cell by cell)
        nxt = at - step
        if field[nxt] == 46:
            run = 1
            while field[nxt - 1] == 35 and field[nxt + 1] == 35 and nxt != theirs and field[nxt - step] == 46:
                nxt -= step
                run += 1
            new_cost = cost + run
            if other[nxt] >= 0 and new_cost + other[nxt] < best:
                best = new_cost + other[nxt]
            if own[nxt] == -1 or new_cost < own[nxt]:
                own[nxt] = new_cost
                heappush(mine, (new_cost, nxt))

    return -1 if best >= 10 ** 9 else best


def solve_batch(data: bytes) -> str:
    """Answer every maze in the batch, one shortest-path length (or -1) per line."""
    locate = data.find
    nl = locate(b"\n") + 1
    total = int(data[: nl - 1])
    answers = []
    emit = answers.append

    for _ in range(total):
        line_end = locate(b"\n", nl)
        gap = locate(b" ", nl, line_end)
        rows = int(data[nl:gap])
        cols = int(data[gap + 1: line_end])
        nl = line_end + 1
        pitch = cols + 1
        span = rows * pitch
        block = data[nl: nl + span]
        nl += span

        start0 = block.find(83)
        goal0 = block.find(69)
        apart = abs(start0 - goal0)
        if apart == 1 or apart == pitch:
            emit("1")
            continue

        if cols & 1:
            widened = block.replace(b"\n", b"#\n")
            wide = cols + 2
            sr, sc = divmod(start0, pitch)
            er, ec = divmod(goal0, pitch)
            start = sr * wide + sc
            goal = er * wide + ec
        else:
            widened = block
            wide = pitch
            start = start0
            goal = goal0

        cells = rows * wide
        if cells & 1:
            widened += b"#"
            cells += 1
        half = cells >> 1
        half_w = wide >> 1
        half_w1 = half_w + 1

        even_free = int(widened[0::2].translate(BITS), 2)
        odd_free = int(widened[1::2].translate(BITS), 2)
        par_s = start & 1
        par_e = goal & 1
        bit_s = 1 << (half - 1 - (start >> 1))
        bit_e = 1 << (half - 1 - (goal >> 1))
        seen_s_even = even_free ^ (bit_s if par_s == 0 else 0)
        seen_s_odd = odd_free ^ (bit_s if par_s == 1 else 0)
        seen_e_even = even_free ^ (bit_e if par_e == 0 else 0)
        seen_e_odd = odd_free ^ (bit_e if par_e == 1 else 0)

        front_s = bit_s
        front_e = bit_e
        size_s = 1
        size_e = 1
        depth = 0
        answer = -1
        probe_at = 128

        while front_s and front_e:
            if depth == probe_at:
                if size_s <= 6 and size_e <= 6:
                    answer = corridor_solve(block, pitch, start0, goal0)
                    break
                probe_at = -1
            if size_s <= size_e:
                if par_s == 0:
                    grown = (front_s | (front_s << 1) | (front_s >> half_w) | (front_s << half_w1)) & seen_s_odd
                    seen_s_odd ^= grown
                else:
                    grown = (front_s | (front_s >> 1) | (front_s >> half_w1) | (front_s << half_w)) & seen_s_even
                    seen_s_even ^= grown
                par_s ^= 1
                depth += 1
                if par_s == par_e and (grown & front_e):
                    answer = depth
                    break
                front_s = grown
                size_s = grown.bit_count()
            else:
                if par_e == 0:
                    grown = (front_e | (front_e << 1) | (front_e >> half_w) | (front_e << half_w1)) & seen_e_odd
                    seen_e_odd ^= grown
                else:
                    grown = (front_e | (front_e >> 1) | (front_e >> half_w1) | (front_e << half_w)) & seen_e_even
                    seen_e_even ^= grown
                par_e ^= 1
                depth += 1
                if par_e == par_s and (grown & front_s):
                    answer = depth
                    break
                front_e = grown
                size_e = grown.bit_count()

        emit(str(answer))

    return "\n".join(answers) + "\n"


def main() -> None:
    # ponytail: raw fd I/O + os._exit skips interpreter shutdown; only safe
    # because the single .out write is flushed by os.write before exiting.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    picked = next(name for name in os.listdir(in_dir) if name.endswith(".in"))
    fd = os.open(os.path.join(in_dir, picked), os.O_RDONLY)
    payload = os.read(fd, 1 << 24)
    os.close(fd)
    rendered = solve_batch(payload).encode()
    out_fd = os.open(os.path.join(out_dir, picked[:-3] + ".out"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.write(out_fd, rendered)
    os.close(out_fd)
    os._exit(0)


if __name__ == "__main__":
    main()
