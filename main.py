import os

BIT = tuple(1 << i for i in range(64))
SCALE = 1 << 20
SCALE_M1 = SCALE - 1
INV = tuple([0] + [SCALE // i for i in range(1, 41)])


def max_matching_size(n, adj):
    """Exact maximum cardinality matching in general graph on 0..n-1 (Edmonds' Blossom)."""
    match = [-1] * n
    # Fast greedy initial matching
    for u in range(n):
        if match[u] == -1:
            for v in adj[u]:
                if match[v] == -1:
                    match[u] = v
                    match[v] = u
                    break

    p = [-1] * n
    base = list(range(n))
    used = [False] * n
    blossom = [False] * n

    def lca(a, b):
        used_lca = [False] * n
        while True:
            a = base[a]
            used_lca[a] = True
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if used_lca[b]:
                return b
            b = p[match[b]]

    def mark_path(v, b, children):
        while base[v] != b:
            blossom[base[v]] = blossom[base[match[v]]] = True
            p[v] = children
            children = match[v]
            v = p[match[v]]

    def find_path(root):
        for i in range(n):
            used[i] = False
            p[i] = -1
            base[i] = i
        used[root] = True
        q = [root]
        qi = 0
        while qi < len(q):
            v = q[qi]
            qi += 1
            for to in adj[v]:
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to)
                    for i in range(n):
                        blossom[i] = False
                    mark_path(v, curbase, to)
                    mark_path(to, curbase, v)
                    for i in range(n):
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = True
                                q.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        return to
                    to_m = match[to]
                    used[to_m] = True
                    q.append(to_m)
        return -1

    for i in range(n):
        if match[i] == -1:
            v = find_path(i)
            while v != -1:
                pv = p[v]
                ppv = match[pv]
                match[v] = pv
                match[pv] = v
                v = ppv

    cnt = 0
    for i in range(n):
        if match[i] != -1:
            cnt += 1
    return cnt >> 1


def solve_component(alive_u, masks):
    bit = BIT
    # Compact elements of alive_u to 0..U-1 and order by (deg, nbr_deg)
    elems = []
    x = alive_u
    while x:
        lsb = x & -x
        elems.append(lsb.bit_length() - 1)
        x ^= lsb
    u = len(elems)
    if u == 0:
        return 0
    if u == 1:
        return 1

    # Map original element bit -> temporary index, compute deg and nbr
    pos_map = {}
    for idx, e in enumerate(elems):
        pos_map[bit[e]] = idx

    # Remap masks to 0..u-1 first
    rmasks = []
    for s in masks:
        ms = s & alive_u
        if ms:
            nm = 0
            while ms:
                lsb = ms & -ms
                nm |= bit[pos_map[lsb]]
                ms ^= lsb
            rmasks.append(nm)

    full = (1 << u) - 1
    # Check trivial 1-cover
    for s in rmasks:
        if s == full:
            return 1

    # Compute element degree and conflict neighborhood size
    deg = [0] * u
    nbr_raw = [0] * u
    for s in rmasks:
        x = s
        while x:
            lsb = x & -x
            e = lsb.bit_length() - 1
            deg[e] += 1
            nbr_raw[e] |= s
            x ^= lsb

    order = sorted(range(u), key=lambda e: (deg[e], nbr_raw[e].bit_count()))
    rank = [0] * u
    for new_i, old_i in enumerate(order):
        rank[old_i] = new_i

    # Re-encode masks in sorted element order, sort subsets by descending size
    smasks = []
    for s in rmasks:
        nm = 0
        x = s
        while x:
            lsb = x & -x
            nm |= bit[rank[lsb.bit_length() - 1]]
            x ^= lsb
        smasks.append(nm)
    smasks.sort(key=int.bit_count, reverse=True)
    m = len(smasks)

    # Build cov[e] (bitmask of subset indices covering e) and nbr[e] (bitmask of conflicting elements)
    cov = [0] * u
    nbr = [0] * u
    for i, s in enumerate(smasks):
        sb = bit[i]
        x = s
        while x:
            lsb = x & -x
            e = lsb.bit_length() - 1
            cov[e] |= sb
            nbr[e] |= s
            x ^= lsb

    max_k = smasks[0].bit_count()
    if max_k <= 2:
        # Exact polynomial-time solve via maximum matching
        adj = [[] for _ in range(u)]
        seen_e = set()
        for s in smasks:
            if s.bit_count() == 2 and s not in seen_e:
                seen_e.add(s)
                lsb = s & -s
                a = lsb.bit_length() - 1
                b_ = (s ^ lsb).bit_length() - 1
                adj[a].append(b_)
                adj[b_].append(a)
        return u - max_matching_size(u, adj)

    # --- Greedy Upper Bounds + Redundancy Removal ---
    def prune_cover(chosen):
        k = len(chosen)
        if k <= 2:
            return k
        # Drop any redundant subset
        kept = list(chosen)
        i = len(kept) - 1
        while i >= 0:
            uni = 0
            for j, s in enumerate(kept):
                if j != i:
                    uni |= s
            if uni == full:
                kept.pop(i)
            i -= 1
        return len(kept)

    # Greedy 1: max newly covered elements
    rem = full
    chosen = []
    while rem:
        best_s = 0
        best_c = 0
        for s in smasks:
            c = (s & rem).bit_count()
            if c > best_c:
                best_c = c
                best_s = s
        chosen.append(best_s)
        rem &= ~best_s
    ub = prune_cover(chosen)

    # Greedy 2: pick rarest uncovered element, then largest covering subset
    rem = full
    chosen2 = []
    while rem:
        # find min-deg uncovered element (static deg order: lsb is already min static deg!)
        lsb = rem & -rem
        c_mask = cov[lsb.bit_length() - 1]
        best_s = 0
        best_c = 0
        while c_mask:
            sb = c_mask & -c_mask
            s = smasks[sb.bit_length() - 1]
            cnt = (s & rem).bit_count()
            if cnt > best_c:
                best_c = cnt
                best_s = s
            c_mask ^= sb
        chosen2.append(best_s)
        rem &= ~best_s
    ub2 = prune_cover(chosen2)
    if ub2 < ub:
        ub = ub2

    # Greedy 3: rarity-weighted greedy
    inv_d = [SCALE // cov[e].bit_count() for e in range(u)]
    rem = full
    chosen3 = []
    while rem:
        best_s = 0
        best_w = 0
        for s in smasks:
            ov = s & rem
            if ov:
                w = 0
                while ov:
                    lsb = ov & -ov
                    w += inv_d[lsb.bit_length() - 1]
                    ov ^= lsb
                if w > best_w:
                    best_w = w
                    best_s = s
        chosen3.append(best_s)
        rem &= ~best_s
    ub3 = prune_cover(chosen3)
    if ub3 < ub:
        ub = ub3

    # --- Root Lower Bound ---
    # LB 1: volume
    root_lb = (u + max_k - 1) // max_k
    # LB 2: packing (static order + dynamic min-degree order)
    pk = full
    lb_pk = 0
    while pk:
        lb_pk += 1
        lsb = pk & -pk
        pk &= ~nbr[lsb.bit_length() - 1]
    if lb_pk > root_lb:
        root_lb = lb_pk

    # Dynamic min-degree packing at root
    pk = full
    lb_pk2 = 0
    while pk:
        lb_pk2 += 1
        best_e = -1
        best_nd = 99
        x = pk
        while x:
            lsb = x & -x
            e = lsb.bit_length() - 1
            nd = (nbr[e] & pk).bit_count()
            if nd < best_nd:
                best_nd = nd
                best_e = e
                if nd == 1:
                    break
            x ^= lsb
        pk &= ~nbr[best_e]
    if lb_pk2 > root_lb:
        root_lb = lb_pk2

    # LB 3: Integer dual feasible bound (y_i = SCALE // max_size(i) + greedy slack raising)
    y = [0] * u
    unassigned = full
    for s in smasks:
        newly = unassigned & s
        if newly:
            val = INV[s.bit_count()]
            x = newly
            while x:
                lsb = x & -x
                y[lsb.bit_length() - 1] = val
                x ^= lsb
            unassigned ^= newly
            if not unassigned:
                break
    # Compute slacks and greedily raise y_i
    slack = [SCALE] * m
    for i, s in enumerate(smasks):
        tot = 0
        x = s
        while x:
            lsb = x & -x
            tot += y[lsb.bit_length() - 1]
            x ^= lsb
        slack[i] = SCALE - tot
    for e in range(u):
        c = cov[e]
        mn = SCALE
        x = c
        while x:
            lsb = x & -x
            sl = slack[lsb.bit_length() - 1]
            if sl < mn:
                mn = sl
                if mn == 0:
                    break
            x ^= lsb
        if mn > 0:
            y[e] += mn
            x = c
            while x:
                lsb = x & -x
                slack[lsb.bit_length() - 1] -= mn
                x ^= lsb
    lb_dual = (sum(y) + SCALE_M1) >> 20
    if lb_dual > root_lb:
        root_lb = lb_dual

    if root_lb >= ub:
        return ub

    # --- Exact IDA* Search with Memoization ---
    all_avail = (1 << m) - 1
    memo = {}
    inv = INV
    smasks_t = tuple(smasks)
    cov_t = tuple(cov)
    nbr_t = tuple(nbr)

    def can_cover(rem, b, avail):
        if not rem:
            return True
        if b == 0:
            return False
        if memo.get(rem, 0) > b:
            return False

        orig_rem = rem
        orig_b = b

        # Fast b == 1 check
        if b == 1:
            cand = avail
            p = rem
            while p and cand:
                lsb = p & -p
                cand &= cov_t[lsb.bit_length() - 1]
                p ^= lsb
            if cand:
                return True
            memo[orig_rem] = 2
            return False

        # Unit propagation (essential subsets) + find min-degree uncovered element
        while True:
            best_deg = 99
            best_c = 0
            forced_any = False
            p = rem
            while p:
                lsb = p & -p
                c = cov_t[lsb.bit_length() - 1] & avail
                if not c:
                    memo[orig_rem] = orig_b + 1
                    return False
                if not (c & (c - 1)):
                    si = c.bit_length() - 1
                    rem &= ~smasks_t[si]
                    avail ^= c
                    b -= 1
                    if not rem:
                        return True
                    if b == 0:
                        memo[orig_rem] = orig_b + 1
                        return False
                    p &= rem
                    forced_any = True
                    continue
                d = c.bit_count()
                if d < best_deg:
                    best_deg = d
                    best_c = c
                p ^= lsb
            if not forced_any:
                break
            if memo.get(rem, 0) > b:
                memo[orig_rem] = orig_b + 1
                return False
            if b == 1:
                cand = avail
                p = rem
                while p and cand:
                    lsb = p & -p
                    cand &= cov_t[lsb.bit_length() - 1]
                    p ^= lsb
                if cand:
                    return True
                memo[orig_rem] = orig_b + 1
                return False

        # Fast inline b == 2 check
        if b == 2:
            c = best_c
            av = avail
            while c:
                lsb = c & -c
                c ^= lsb
                av ^= lsb
                rem2 = rem & ~smasks_t[lsb.bit_length() - 1]
                if not rem2:
                    return True
                cand = av
                p = rem2
                while p and cand:
                    el = p & -p
                    cand &= cov_t[el.bit_length() - 1]
                    p ^= el
                if cand:
                    return True
            memo[orig_rem] = orig_b + 1
            return False

        # Tier 0: static volume bound
        rem_cnt = rem.bit_count()
        if rem_cnt > b * max_k:
            memo[orig_rem] = orig_b + 1
            return False

        # Tier 1: fast bitmask packing bound
        pk = rem
        lb = 0
        while pk:
            lb += 1
            if lb > b:
                memo[orig_rem] = orig_b + 1
                return False
            lsb = pk & -pk
            pk &= ~nbr_t[lsb.bit_length() - 1]

        # Tier 2: dynamic residual size bound + dual 1/max_size bound + avail pruning
        # Collect non-empty residual subsets and max residual size
        max_r = 0
        # Bucket by size (up to max_k) or collect (sz, s_mask)
        res_list = []
        av_new = 0
        a = avail
        while a:
            lsb = a & -a
            a ^= lsb
            s = smasks_t[lsb.bit_length() - 1]
            ov = s & rem
            if ov:
                av_new |= lsb
                sz = ov.bit_count()
                if sz > max_r:
                    max_r = sz
                res_list.append((sz, ov))
        avail = av_new

        if rem_cnt > b * max_r:
            memo[orig_rem] = orig_b + 1
            return False

        if max_r <= 2:
            # Exact solve via matching!
            # Compact rem to 0..rem_cnt-1
            emap = {}
            idx_e = 0
            p = rem
            while p:
                lsb = p & -p
                emap[lsb] = idx_e
                idx_e += 1
                p ^= lsb
            adj = [[] for _ in range(rem_cnt)]
            seen_e = set()
            for sz, ov in res_list:
                if sz == 2 and ov not in seen_e:
                    seen_e.add(ov)
                    lsb = ov & -ov
                    u1 = emap[lsb]
                    u2 = emap[ov ^ lsb]
                    adj[u1].append(u2)
                    adj[u2].append(u1)
            need = rem_cnt - max_matching_size(rem_cnt, adj)
            if need <= b:
                return True
            memo[orig_rem] = orig_b + 1
            return False

        # Sort res_list descending by residual size for top-b sum and dual bound
        res_list.sort(key=lambda t: t[0], reverse=True)
        # Top-b sum bound
        top_sum = 0
        lim_b = b if b < len(res_list) else len(res_list)
        for i in range(lim_b):
            top_sum += res_list[i][0]
        if top_sum < rem_cnt:
            memo[orig_rem] = orig_b + 1
            return False

        # Dual 1/max_size(i) bound
        unassigned = rem
        y_sum = 0
        b_scaled = b << 20
        for sz, ov in res_list:
            newly = unassigned & ov
            if newly:
                y_sum += newly.bit_count() * inv[sz]
                if y_sum > b_scaled:
                    memo[orig_rem] = orig_b + 1
                    return False
                unassigned ^= newly
                if not unassigned:
                    break

        # Branch on subsets in best_c, ordered by descending residual size
        cands = []
        c = best_c & avail
        while c:
            lsb = c & -c
            c ^= lsb
            si = lsb.bit_length() - 1
            s = smasks_t[si]
            cands.append(((s & rem).bit_count(), lsb, s))
        cands.sort(reverse=True)

        av = avail
        nb = b - 1
        for _, lsb, s in cands:
            av ^= lsb
            if can_cover(rem & ~s, nb, av):
                return True

        memo[orig_rem] = orig_b + 1
        return False

    for limit in range(root_lb, ub):
        if can_cover(full, limit, all_avail):
            return limit
    return ub


def solve_instance(u, raw_masks):
    bit = BIT
    full = (1 << u) - 1
    union = 0
    seen = set()
    masks = []
    for m in raw_masks:
        if m:
            if m == full:
                return 1
            union |= m
            if m not in seen:
                seen.add(m)
                masks.append(m)
    if union != full:
        return -1

    alive_u = full
    forced = 0

    # Exact Reduction Loop: Essential elements, Subset Dominance, Element Dominance
    while alive_u:
        # Check if any subset covers all alive_u
        m = len(masks)
        # Build cov[e]
        cov = [0] * u
        for i, s in enumerate(masks):
            sb = bit[i]
            x = s
            while x:
                lsb = x & -x
                cov[lsb.bit_length() - 1] |= sb
                x ^= lsb

        # 1. Essential elements (degree 1)
        forced_any = False
        p = alive_u
        while p:
            lsb = p & -p
            c = cov[lsb.bit_length() - 1]
            if not (c & (c - 1)):
                si = c.bit_length() - 1
                alive_u &= ~masks[si]
                forced += 1
                if not alive_u:
                    return forced
                p &= alive_u
                forced_any = True
                continue
            p ^= lsb

        if forced_any:
            seen = set()
            nmasks = []
            for s in masks:
                ns = s & alive_u
                if ns:
                    if ns == alive_u:
                        return forced + 1
                    if ns not in seen:
                        seen.add(ns)
                        nmasks.append(ns)
            masks = nmasks
            continue

        # 2. Subset Dominance (column dominance) via cov
        nmasks = []
        dropped_s = False
        for i, s in enumerate(masks):
            sb = bit[i]
            x = s
            lsb = x & -x
            sup = cov[lsb.bit_length() - 1]
            x ^= lsb
            while x and sup != sb:
                lsb = x & -x
                sup &= cov[lsb.bit_length() - 1]
                x ^= lsb
            if sup == sb:
                nmasks.append(s)
            else:
                dropped_s = True

        if dropped_s:
            masks = nmasks
            continue

        # 3. Element Dominance (row dominance) via masks
        dropped_e = False
        p = alive_u
        while p:
            lsb = p & -p
            p ^= lsb
            if not (alive_u & lsb):
                continue
            e = lsb.bit_length() - 1
            c = cov[e]
            sb = c & -c
            inter = masks[sb.bit_length() - 1] & alive_u
            c ^= sb
            while c and inter != lsb:
                sb = c & -c
                inter &= masks[sb.bit_length() - 1]
                c ^= sb
            if inter != lsb:
                dom = inter ^ lsb
                alive_u ^= dom
                p &= alive_u
                dropped_e = True

        if dropped_e:
            seen = set()
            nmasks = []
            for s in masks:
                ns = s & alive_u
                if ns:
                    if ns == alive_u:
                        return forced + 1
                    if ns not in seen:
                        seen.add(ns)
                        nmasks.append(ns)
            masks = nmasks
            continue

        break

    if not alive_u:
        return forced

    # Connected component decomposition
    total = forced
    rem_u = alive_u
    while rem_u:
        comp = rem_u & -rem_u
        while True:
            nxt = comp
            for s in masks:
                if s & comp:
                    nxt |= s
            if nxt == comp:
                break
            comp = nxt
        rem_u ^= comp
        if rem_u or total != forced:
            cmasks = [s for s in masks if s & comp]
            total += solve_component(comp, cmasks)
        else:
            total += solve_component(comp, masks)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        return

    in_path = os.path.join(in_dir, in_name)
    out_path = os.path.join(out_dir, in_name[:-3] + ".out")

    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))

    bit = BIT
    t = nums[0]
    idx = 1
    out = []
    for _ in range(t):
        u = nums[idx]
        m = nums[idx + 1]
        idx += 2
        raw_masks = []
        for _ in range(m):
            k = nums[idx]
            idx += 1
            end = idx + k
            mask = 0
            for e in nums[idx:end]:
                mask |= bit[e]
            idx = end
            raw_masks.append(mask)
        out.append(str(solve_instance(u, raw_masks)))

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(("\n".join(out) + "\n").encode("ascii"))


if __name__ == "__main__":
    main()
