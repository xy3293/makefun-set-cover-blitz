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
    # Compact elements of alive_u and order by (deg, nbr_deg) in a single remap pass
    elems = []
    x = alive_u
    while x:
        lsb = x & -x
        elems.append(lsb)
        x ^= lsb
    u = len(elems)
    if u == 0:
        return 0
    if u == 1:
        return 1

    full = (1 << u) - 1
    deg_b = {eb: 0 for eb in elems}
    nbr_b_raw = {eb: 0 for eb in elems}
    active_masks = []
    for s in masks:
        ms = s & alive_u
        if ms:
            if ms == alive_u:
                return 1
            active_masks.append(ms)
            x = ms
            while x:
                lsb = x & -x
                deg_b[lsb] += 1
                nbr_b_raw[lsb] |= ms
                x ^= lsb

    elems.sort(key=lambda eb: (deg_b[eb], nbr_b_raw[eb].bit_count()))
    eb_to_new_bit = {}
    eb_to_inv_d = {}
    for idx, eb in enumerate(elems):
        eb_to_new_bit[eb] = bit[idx]
        eb_to_inv_d[eb] = SCALE // deg_b[eb]

    # Re-encode masks directly into final sorted element order, sort by descending (size, rarity)
    smasks_scored = []
    for ms in active_masks:
        nm = 0
        w = 0
        x = ms
        while x:
            lsb = x & -x
            nm |= eb_to_new_bit[lsb]
            w += eb_to_inv_d[lsb]
            x ^= lsb
        smasks_scored.append((nm.bit_count(), w, nm))
    smasks_scored.sort(reverse=True)
    smasks = [t[2] for t in smasks_scored]
    m = len(smasks)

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

    # Build cov[e] (bitmask of subset indices covering e) and nbr[e] (conflicting elements)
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

    cov_b = {bit[e]: cov[e] for e in range(u)}
    nbr_b = {bit[e]: nbr[e] for e in range(u)}
    smask_b = {bit[i]: smasks[i] for i in range(m)}
    all_avail = (1 << m) - 1

    # --- Root Lower Bound (computed first so UB can stop early when ub == root_lb) ---
    root_lb = (u + max_k - 1) // max_k

    # Static packing bound
    pk = full
    lb_pk = 0
    while pk:
        lb_pk += 1
        pk &= ~nbr_b[pk & -pk]
    if lb_pk > root_lb:
        root_lb = lb_pk

    # Dynamic min-degree packing at root
    pk = full
    lb_pk2 = 0
    while pk:
        lb_pk2 += 1
        best_eb = 0
        best_nd = 99
        x = pk
        while x:
            lsb = x & -x
            nd = (nbr_b[lsb] & pk).bit_count()
            if nd < best_nd:
                best_nd = nd
                best_eb = lsb
                if nd == 1:
                    break
            x ^= lsb
        pk &= ~nbr_b[best_eb]
    if lb_pk2 > root_lb:
        root_lb = lb_pk2

    # Integer dual feasible bound (y_i = SCALE // max_size(i) + greedy slack raising)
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

    # --- Fast Deterministic Upper Bounds + Bitmask Local Search (2->1 and 3->2) ---
    def prune_cover(chosen):
        if len(chosen) <= 2:
            return chosen
        c1 = c2 = 0
        for s in chosen:
            c2 |= c1 & s
            c1 |= s
        only1 = c1 & ~c2
        kept = list(chosen)
        i = len(kept) - 1
        while i >= 0:
            if not (kept[i] & only1):
                kept.pop(i)
                c1 = c2 = 0
                for s in kept:
                    c2 |= c1 & s
                    c1 |= s
                only1 = c1 & ~c2
            i -= 1
        return kept

    def greedy_min_deg(rem_init, init_chosen):
        rem = rem_init
        ch = list(init_chosen)
        while rem:
            c_mask = cov_b[rem & -rem]
            best_s = 0
            best_c = 0
            while c_mask:
                sb = c_mask & -c_mask
                s = smask_b[sb]
                cnt = (s & rem).bit_count()
                if cnt > best_c:
                    best_c = cnt
                    best_s = s
                c_mask ^= sb
            ch.append(best_s)
            rem &= ~best_s
        return prune_cover(ch)

    def ls_2to1(cover):
        stop_k = root_lb if root_lb > 2 else 2
        while len(cover) > stop_k:
            k = len(cover)
            c1 = c2 = c3 = 0
            for s in cover:
                c3 |= c2 & s
                c2 |= c1 & s
                c1 |= s
            o1 = c1 & ~c2
            o2 = c2 & ~c3
            u1 = [s & o1 for s in cover]
            u1c = [v.bit_count() for v in u1]
            improved = False
            for i in range(k):
                ci = u1c[i]
                if ci > max_k:
                    continue
                si = cover[i]
                u1i = u1[i]
                for j in range(i + 1, k):
                    if ci + u1c[j] > max_k:
                        continue
                    sj = cover[j]
                    rem = u1i | u1[j] | (si & sj & o2)
                    if rem.bit_count() > max_k:
                        continue
                    cand = all_avail
                    p = rem
                    while p and cand:
                        el = p & -p
                        cand &= cov_b[el]
                        p ^= el
                    if cand:
                        cover = prune_cover(
                            [cover[t] for t in range(k) if t != i and t != j]
                            + [smask_b[cand & -cand]]
                        )
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return cover

    def ls_3to2(cover):
        two_k = 2 * max_k
        stop_k = root_lb if root_lb > 2 else 2
        while len(cover) > stop_k:
            cover = ls_2to1(cover)
            if len(cover) <= stop_k:
                break
            k = len(cover)
            c1 = c2 = c3 = c4 = 0
            for s in cover:
                c4 |= c3 & s
                c3 |= c2 & s
                c2 |= c1 & s
                c1 |= s
            o1 = c1 & ~c2
            o2 = c2 & ~c3
            o3 = c3 & ~c4
            u1 = [s & o1 for s in cover]
            u1c = [v.bit_count() for v in u1]
            improved = False
            for i in range(k):
                ci = u1c[i]
                if ci > two_k:
                    continue
                si = cover[i]
                u1i = u1[i]
                for j in range(i + 1, k):
                    if ci + u1c[j] > two_k:
                        continue
                    sj = cover[j]
                    sij_u1 = u1i | u1[j] | (si & sj & o2)
                    sij_cnt = sij_u1.bit_count()
                    if sij_cnt > two_k:
                        continue
                    sij_or = si | sj
                    sij_and = si & sj
                    for l in range(j + 1, k):
                        if sij_cnt + u1c[l] > two_k:
                            continue
                        sl = cover[l]
                        rem = sij_u1 | u1[l] | (sij_or & sl & o2) | (sij_and & sl & o3)
                        if rem.bit_count() > two_k:
                            continue
                        c = cov_b[rem & -rem]
                        found = None
                        while c:
                            sb = c & -c
                            c ^= sb
                            s1 = smask_b[sb]
                            rem2 = rem & ~s1
                            if not rem2:
                                found = [s1]
                                break
                            if rem2.bit_count() > max_k:
                                continue
                            cand = all_avail
                            p = rem2
                            while p and cand:
                                el = p & -p
                                cand &= cov_b[el]
                                p ^= el
                            if cand:
                                found = [s1, smask_b[cand & -cand]]
                                break
                        if found:
                            cover = prune_cover(
                                [cover[t] for t in range(k) if t != i and t != j and t != l]
                                + found
                            )
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if not improved:
                break
        return cover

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
    best_cov = prune_cover(chosen)

    # Greedy 2: rarest element first
    if len(best_cov) > root_lb:
        ch2 = greedy_min_deg(full, [])
        if len(ch2) < len(best_cov):
            best_cov = ch2

    # Multi-start over subsets covering rarest element 0 + fast 2->1
    if len(best_cov) > root_lb:
        c0 = cov[0]
        while c0 and len(best_cov) > root_lb:
            sb = c0 & -c0
            c0 ^= sb
            s0 = smask_b[sb]
            ch = ls_2to1(greedy_min_deg(full & ~s0, [s0]))
            if len(ch) < len(best_cov):
                best_cov = ch

    # 3->2 local search on best cover
    if len(best_cov) > root_lb:
        best_cov = ls_3to2(best_cov)

    ub = len(best_cov)
    if root_lb >= ub:
        return ub

    # --- Exact IDA* Search with Incremental Size Buckets ---
    # Precompute conflict_b[sb]: subsets intersecting smasks[i] (only when search is needed)
    conflict_b = {}
    root_absz = [0] * (max_k + 1)
    for i, s in enumerate(smasks):
        sb = bit[i]
        root_absz[s.bit_count()] |= sb
        cf = 0
        x = s
        while x:
            lsb = x & -x
            cf |= cov_b[lsb]
            x ^= lsb
        conflict_b[sb] = cf

    def can_cover(rem, b, avail, p_absz, cur_max_r, touched):
        while True:
            if not rem:
                return True
            if b == 0:
                return False
            rem_cnt = rem.bit_count()
            if rem_cnt > b * cur_max_r:
                return False

            # Fast b == 1 check
            if b == 1:
                cand = avail
                p = rem
                while p and cand:
                    lsb = p & -p
                    cand &= cov_b[lsb]
                    p ^= lsb
                return bool(cand)

            # Unit propagation (essential subsets) + find min-degree uncovered element
            while True:
                best_deg = 99
                best_c = 0
                forced_any = False
                p = rem
                while p:
                    lsb = p & -p
                    c = cov_b[lsb] & avail
                    if not c:
                        return False
                    if not (c & (c - 1)):
                        rem &= ~smask_b[c]
                        avail ^= c
                        touched |= conflict_b[c]
                        b -= 1
                        if not rem:
                            return True
                        if b == 0:
                            return False
                        p &= rem
                        forced_any = True
                        continue
                    if best_deg > 2:
                        d = c.bit_count()
                        if d < best_deg:
                            best_deg = d
                            best_c = c
                    p ^= lsb
                if not forced_any:
                    break
                rem_cnt = rem.bit_count()
                if rem_cnt > b * cur_max_r:
                    return False
                if b == 1:
                    cand = avail
                    p = rem
                    while p and cand:
                        lsb = p & -p
                        cand &= cov_b[lsb]
                        p ^= lsb
                    return bool(cand)

            # Fast inline b == 2 check
            if b == 2:
                c = best_c
                av = avail
                while c:
                    lsb = c & -c
                    c ^= lsb
                    av ^= lsb
                    rem2 = rem & ~smask_b[lsb]
                    if not rem2:
                        return True
                    if rem2.bit_count() > cur_max_r:
                        continue
                    cand = av
                    p = rem2
                    while p and cand:
                        el = p & -p
                        cand &= cov_b[el]
                        p ^= el
                    if cand:
                        return True
                return False

            # Tier 1: fast bitmask packing bound
            pk = rem
            lb = 0
            while pk:
                lb += 1
                if lb > b:
                    return False
                pk &= ~nbr_b[pk & -pk]

            # Tier 2: incremental residual size bucketing (only recompute touched subsets)
            untouched = avail & ~touched
            avail_by_sz = [ab & untouched for ab in p_absz]
            av_new = untouched
            a = avail & touched
            while a:
                lsb = a & -a
                a ^= lsb
                ov = smask_b[lsb] & rem
                if ov:
                    av_new |= lsb
                    avail_by_sz[ov.bit_count()] |= lsb
            avail = av_new

            max_r = cur_max_r
            while max_r > 0 and not avail_by_sz[max_r]:
                max_r -= 1
            cur_max_r = max_r

            if rem_cnt > b * max_r:
                return False

            if max_r <= 2:
                # Exact solve via maximum matching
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
                e2 = avail_by_sz[2]
                while e2:
                    lsb = e2 & -e2
                    e2 ^= lsb
                    ov = smask_b[lsb] & rem
                    if ov not in seen_e:
                        seen_e.add(ov)
                        b1 = ov & -ov
                        u1 = emap[b1]
                        u2 = emap[ov ^ b1]
                        adj[u1].append(u2)
                        adj[u2].append(u1)
                return (rem_cnt - max_matching_size(rem_cnt, adj)) <= b

            # Compute top-b sum, b-th size, and (b+1)-th size from size buckets
            need = b
            top_b = 0
            sz_b = 0
            sz_bp1 = 0
            for sz in range(max_r, 0, -1):
                ab = avail_by_sz[sz]
                if ab:
                    cnt = ab.bit_count()
                    if need > 0:
                        if cnt <= need:
                            top_b += cnt * sz
                            need -= cnt
                            sz_b = sz
                        else:
                            top_b += need * sz
                            sz_b = sz
                            sz_bp1 = sz
                            need = 0
                            break
                    else:
                        sz_bp1 = sz
                        break

            if top_b < rem_cnt:
                return False

            slack_r = top_b - rem_cnt
            # If omitting a max_r subset drops the top-b sum below rem_cnt, it is forced
            if max_r > sz_bp1 + slack_r:
                lsb = avail_by_sz[max_r] & -avail_by_sz[max_r]
                rem &= ~smask_b[lsb]
                avail ^= lsb
                p_absz = avail_by_sz[: max_r + 1]
                touched = conflict_b[lsb]
                b -= 1
                continue

            # Exact slack filtering: drop subsets too small to complete a b-cover
            min_sz = sz_b - slack_r
            lo_sz = 1
            if min_sz > 1:
                kept = 0
                for sz in range(min_sz, max_r + 1):
                    kept |= avail_by_sz[sz]
                lo_sz = min_sz
                if kept != avail:
                    avail = kept
                    best_deg = 99
                    best_c = 0
                    forced_any = False
                    p = rem
                    while p:
                        lsb = p & -p
                        c = cov_b[lsb] & avail
                        if not c:
                            return False
                        if not (c & (c - 1)):
                            rem &= ~smask_b[c]
                            avail ^= c
                            p_absz = avail_by_sz[: max_r + 1]
                            touched = conflict_b[c]
                            b -= 1
                            forced_any = True
                            break
                        if best_deg > 2:
                            d = c.bit_count()
                            if d < best_deg:
                                best_deg = d
                                best_c = c
                        p ^= lsb
                    if forced_any:
                        continue

            # Branch on subsets in best_c ordered by descending residual size, skipping subsumed
            av = avail
            nb = b - 1
            child_absz = avail_by_sz[: max_r + 1]
            tried = []
            for sz in range(max_r, lo_sz - 1, -1):
                c = best_c & avail_by_sz[sz]
                while c:
                    lsb = c & -c
                    c ^= lsb
                    av ^= lsb
                    s = smask_b[lsb]
                    ov = s & rem
                    if tried:
                        skip = False
                        for prev_ov in tried:
                            if not (ov & ~prev_ov):
                                skip = True
                                break
                        if skip:
                            continue
                    tried.append(ov)
                    if can_cover(rem & ~s, nb, av, child_absz, max_r, conflict_b[lsb]):
                        return True
            return False

    for limit in range(root_lb, ub):
        if can_cover(full, limit, all_avail, root_absz, max_k, 0):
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
