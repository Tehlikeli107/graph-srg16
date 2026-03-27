"""
SRG(16,6,2,2): Shrikhande Graph vs Rook(4x4)
==============================================
The SECOND famous SRG pair after Paley(9) vs Rook(3x3).

Both are SRG(16, 6, 2, 2):
- 16 vertices, 6-regular
- Any two adjacent vertices have exactly 2 common neighbors
- Any two non-adjacent vertices have exactly 2 common neighbors

Question: Do our 12 counting invariants distinguish them?
Memory says: YES (counting invariants CAN distinguish Shrikhande vs Rook(4)).

This would mean:
- Paley(9) vs Rook(3): quantum isomorphic (NO invariant works)
- Shrikhande vs Rook(4): NOT quantum isomorphic (counting invariants suffice)

Let's verify.
"""

import numpy as np
from collections import Counter, defaultdict
from itertools import combinations
import time


# ================================================
# BUILD THE TWO SRG(16,6,2,2) GRAPHS
# ================================================

def build_rook4():
    """4x4 Rook graph = L_2(4) = K_4 box K_4.
    Vertices (i,j) for i,j in {0,1,2,3}.
    Two vertices adjacent iff same row OR same column.
    """
    n = 16
    A = np.zeros((n, n), dtype=np.int32)
    for r in range(4):
        for c in range(4):
            v = r * 4 + c
            # Same row
            for c2 in range(4):
                if c2 != c:
                    u = r * 4 + c2
                    A[v, u] = 1
            # Same column
            for r2 in range(4):
                if r2 != r:
                    u = r2 * 4 + c
                    A[v, u] = 1
    return A


def build_shrikhande():
    """Shrikhande graph on Z_4 x Z_4.
    Two vertices (a,b) and (c,d) are adjacent iff
    (a-c, b-d) in {(1,0),(3,0),(0,1),(0,3),(1,1),(3,3)} mod 4.

    This is the standard construction.
    """
    n = 16
    A = np.zeros((n, n), dtype=np.int32)
    # Neighbors: differences (mod 4) that are in the neighbor set
    diffs = {(1,0),(3,0),(0,1),(0,3),(1,1),(3,3)}
    for a in range(4):
        for b in range(4):
            v = a * 4 + b
            for da, db in diffs:
                c = (a + da) % 4
                d = (b + db) % 4
                u = c * 4 + d
                A[v, u] = 1
    return A


def verify_srg(A, params):
    """Verify SRG parameters (v,k,lambda,mu)."""
    v, k, lam, mu = params
    n = A.shape[0]
    assert n == v, f"Expected {v} vertices, got {n}"
    degrees = A.sum(1)
    assert np.all(degrees == k), f"Not {k}-regular: {degrees}"
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            common = int((A[i] * A[j]).sum())
            if A[i, j] == 1:  # adjacent
                assert common == lam, f"Adjacent ({i},{j}): {common} common neighbors, expected {lam}"
            else:  # non-adjacent
                assert common == mu, f"Non-adjacent ({i},{j}): {common} common neighbors, expected {mu}"
    return True


# ================================================
# 12 COUNTING INVARIANTS (from Graph Counting Revolution)
# ================================================

def induced_subgraph_signature(A, k):
    """Count induced k-vertex subgraph isomorphism types.
    Returns: Counter mapping adjacency-tuple -> count
    """
    n = A.shape[0]
    type_counts = Counter()
    for verts in combinations(range(n), k):
        # Extract induced subgraph as sorted edge-tuple
        sub = tuple(
            A[verts[i], verts[j]]
            for i in range(k) for j in range(i+1, k)
        )
        type_counts[sub] += 1
    return type_counts


def degree_sequence(A):
    return tuple(sorted(A.sum(1).tolist()))


def triangle_count(A):
    """Number of triangles."""
    return int((A @ A @ A).trace()) // 6


def four_cycle_count(A):
    """Number of 4-cycles (C4)."""
    A2 = A @ A
    # tr(A^4) = sum of closed walks of length 4
    # C4 count = (tr(A^4) - 2*m*(2m-1) - ... ) / 8  (complex formula)
    # Simpler: count directly from A^2
    n = A.shape[0]
    # C4: choose 4 vertices i,j,k,l with edges i-j,j-k,k-l,l-i
    # Via A^2: C4 = (sum_{i<j} C(A2[i,j], 2)) - triangles * (n-2) - something
    # Use: #C4 = (1/2) * (sum_{i!=j} C(A2[i,j],2)) - (3/2)*#triangles...
    # Actually simplest: brute force for small n
    count = 0
    for i, j, k, l in combinations(range(n), 4):
        verts = [i, j, k, l]
        sub = [[A[verts[a], verts[b]] for b in range(4)] for a in range(4)]
        # Count C4 induced cycles in this 4-set
        # All orderings of the 4 vertices as a cycle
        for perm in [(0,1,2,3),(0,1,3,2),(0,2,1,3)]:  # 3 distinct cycle types on 4 vertices
            a,b,c,d = perm
            if (sub[a][b] and sub[b][c] and sub[c][d] and sub[d][a] and
                not sub[a][c] and not sub[b][d]):
                count += 1
    return count


def path_count(A, length):
    """Count paths of given length (via matrix power, approximate)."""
    An = np.linalg.matrix_power(A.astype(float), length)
    return int(An.sum()) - int(np.diag(An).sum())


def eigenvalue_signature(A):
    """Sorted eigenvalues rounded to 4 decimal places."""
    eigs = np.linalg.eigvalsh(A.astype(float))
    return tuple(round(e, 4) for e in sorted(eigs))


def local_clustering(A):
    """Average local clustering coefficient."""
    n = A.shape[0]
    coeffs = []
    for v in range(n):
        nbrs = [u for u in range(n) if A[v, u]]
        k = len(nbrs)
        if k < 2:
            coeffs.append(0.0)
            continue
        edges_in_nbrhd = sum(A[u, w] for u, w in combinations(nbrs, 2))
        coeffs.append(2 * edges_in_nbrhd / (k * (k - 1)))
    return round(sum(coeffs) / n, 6)


def chromatic_poly_at(A, k):
    """Chromatic polynomial evaluated at k via deletion-contraction.
    Memoized by adjacency fingerprint.
    """
    memo = {}

    def edges(adj):
        n = len(adj)
        return [(i, j) for i in range(n) for j in range(i+1, n) if adj[i][j]]

    def chrompoly(adj_list):
        key = tuple(tuple(row) for row in adj_list)
        if key in memo:
            return memo[key]
        n = len(adj_list)
        elist = edges(adj_list)
        if not elist:
            val = k ** n
        else:
            i, j = elist[0]
            # Delete edge
            del_adj = [list(row) for row in adj_list]
            # Contract edge: merge vertex j into i
            con_adj = [list(row) for row in adj_list]
            del_adj[i][j] = del_adj[j][i] = 0
            # Deletion
            del_val = chrompoly(del_adj)
            # Contraction: merge j into i
            con = []
            for r in range(n):
                if r == j:
                    continue
                new_row = []
                for c in range(n):
                    if c == j:
                        continue
                    v = con_adj[r][c]
                    if r == i or c == i:
                        # i inherits j's edges
                        v = max(con_adj[r][c], con_adj[r][j] if c != j else 0,
                                con_adj[j][c] if r != j else 0)
                        v = min(v, 1)  # no self-loops
                    new_row.append(v)
                con.append(new_row)
            # Remove self-loop on i after contraction
            new_i = sum(1 for r in range(n) if r < j and r != i)
            if new_i < len(con):
                con[new_i][new_i] = 0
            con_val = chrompoly(con)
            val = del_val - con_val
        memo[key] = val
        return val

    adj_list = [list(A[i]) for i in range(A.shape[0])]
    return chrompoly(adj_list)


def independence_poly_coeffs(A):
    """Count independent sets by size."""
    n = A.shape[0]
    coeffs = [0] * (n + 1)
    coeffs[0] = 1  # empty set
    for size in range(1, n + 1):
        for verts in combinations(range(n), size):
            # Check if independent
            is_indep = all(A[verts[i], verts[j]] == 0
                          for i in range(size) for j in range(i+1, size))
            if is_indep:
                coeffs[size] += 1
        if coeffs[size] == 0 and size > 2:
            break
    return tuple(coeffs)


def count_k_cliques(A, k):
    """Count k-cliques."""
    n = A.shape[0]
    count = 0
    for verts in combinations(range(n), k):
        if all(A[verts[i], verts[j]] == 1
               for i in range(k) for j in range(i+1, k)):
            count += 1
    return count


def count_induced_subgraph_types(A, k):
    """Return dict of induced k-subgraph isomorphism types -> count."""
    n = A.shape[0]
    type_counts = Counter()
    for verts in combinations(range(n), k):
        sub = tuple(A[verts[i], verts[j]] for i in range(k) for j in range(i+1, k))
        type_counts[sub] += 1
    return dict(type_counts)


# ================================================
# k-WL
# ================================================

def wl_1(A, max_iters=100):
    n = A.shape[0]
    colors = tuple(A.sum(1).tolist())
    for _ in range(max_iters):
        new_colors = []
        for v in range(n):
            nbr_colors = sorted([colors[u] for u in range(n) if A[v, u]])
            new_colors.append((colors[v], tuple(nbr_colors)))
        color_map = {}
        next_id = [0]
        def get_id(c):
            if c not in color_map:
                color_map[c] = next_id[0]; next_id[0] += 1
            return color_map[c]
        new_int = tuple(get_id(c) for c in new_colors)
        if new_int == colors:
            break
        colors = new_int
    return tuple(sorted(colors))


def wl_2(A, max_iters=100):
    n = A.shape[0]
    color_map = {}
    next_id = [0]
    def get_id(c):
        if c not in color_map:
            color_map[c] = next_id[0]; next_id[0] += 1
        return color_map[c]
    C = {(i,j): get_id((int(A[i,j]), int(i==j))) for i in range(n) for j in range(n)}
    for _ in range(max_iters):
        new_C = {}
        new_map = {}
        nid = [0]
        def get_new(c):
            if c not in new_map:
                new_map[c] = nid[0]; nid[0] += 1
            return new_map[c]
        for i in range(n):
            for j in range(n):
                nbr = tuple(sorted((C[(i,k)], C[(k,j)]) for k in range(n)))
                new_C[(i,j)] = get_new((C[(i,j)], nbr))
        if new_C == C:
            break
        C = new_C
    return tuple(sorted(C.values()))


def wl_3(A, max_iters=50):
    n = A.shape[0]
    N3 = n*n*n
    def idx(i,j,k): return i*n*n + j*n + k
    color_map = {}
    next_id = [0]
    def get_id(c):
        if c not in color_map:
            color_map[c] = next_id[0]; next_id[0] += 1
        return color_map[c]
    C = [0]*N3
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[idx(i,j,k)] = get_id((int(A[i,j]),int(A[i,k]),int(A[j,k]),
                                        int(i==j),int(i==k),int(j==k)))
    for _ in range(max_iters):
        new_C = [0]*N3
        new_map = {}
        nid = [0]
        def get_new(c):
            if c not in new_map:
                new_map[c] = nid[0]; nid[0] += 1
            return new_map[c]
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    cur = C[idx(i,j,k)]
                    nbr = tuple(sorted(
                        (C[idx(i,l,k)], C[idx(j,i,l)], C[idx(k,l,j)])
                        for l in range(n)))
                    new_C[idx(i,j,k)] = get_new((cur, nbr))
        if new_C == C:
            break
        C = new_C
    return tuple(sorted(C))


# ================================================
# MAIN ANALYSIS
# ================================================

if __name__ == "__main__":
    print("Building SRG(16,6,2,2) graphs...")
    A_rook = build_rook4()
    A_shrik = build_shrikhande()

    print("Verifying SRG parameters (16,6,2,2)...")
    verify_srg(A_rook, (16,6,2,2))
    verify_srg(A_shrik, (16,6,2,2))
    print("  Both verified: SRG(16,6,2,2) confirmed")

    print(f"\nRook(4x4): {A_rook.sum()//2} edges")
    print(f"Shrikhande: {A_shrik.sum()//2} edges")

    print("\n" + "="*65)
    print("INVARIANT ANALYSIS: Shrikhande vs Rook(4x4)")
    print("="*65)

    results = {}

    # 1. Degree sequence
    ds_r = degree_sequence(A_rook)
    ds_s = degree_sequence(A_shrik)
    eq = ds_r == ds_s
    results['degree_sequence'] = eq
    print(f"\n[1] Degree sequence: {'SAME' if eq else 'DIFFERENT'}")
    print(f"    Rook: {Counter(ds_r)}")
    print(f"    Shrik: {Counter(ds_s)}")

    # 2. Eigenvalues
    eig_r = eigenvalue_signature(A_rook)
    eig_s = eigenvalue_signature(A_shrik)
    eq = eig_r == eig_s
    results['eigenvalues'] = eq
    print(f"\n[2] Eigenvalues: {'SAME' if eq else 'DIFFERENT'}")
    print(f"    Rook:  {eig_r[:5]}...{eig_r[-3:]}")
    print(f"    Shrik: {eig_s[:5]}...{eig_s[-3:]}")

    # 3. Triangle count
    t_r = triangle_count(A_rook)
    t_s = triangle_count(A_shrik)
    eq = t_r == t_s
    results['triangles'] = eq
    print(f"\n[3] Triangle count: {'SAME' if eq else 'DIFFERENT'}")
    print(f"    Rook: {t_r},  Shrikhande: {t_s}")

    # 4. Local clustering
    cc_r = local_clustering(A_rook)
    cc_s = local_clustering(A_shrik)
    eq = abs(cc_r - cc_s) < 1e-4
    results['clustering'] = eq
    print(f"\n[4] Clustering coefficient: {'SAME' if eq else 'DIFFERENT'}")
    print(f"    Rook: {cc_r},  Shrikhande: {cc_s}")

    # 5. Chromatic polynomial at k=3,4,5
    print(f"\n[5] Chromatic polynomial P(G,k):")
    for kk in [3, 4]:
        t0 = time.time()
        p_r = chromatic_poly_at(A_rook, kk)
        p_s = chromatic_poly_at(A_shrik, kk)
        t1 = time.time()
        eq = p_r == p_s
        results[f'chromatic_{kk}'] = eq
        print(f"    k={kk}: Rook={p_r}, Shrikhande={p_s} -> {'SAME' if eq else 'DIFFERENT'} ({(t1-t0):.1f}s)")

    # 6. Independence polynomial (first few coefficients)
    print(f"\n[6] Independence polynomial:")
    t0 = time.time()
    ip_r = independence_poly_coeffs(A_rook)
    ip_s = independence_poly_coeffs(A_shrik)
    t1 = time.time()
    eq = ip_r == ip_s
    results['independence_poly'] = eq
    print(f"    Rook:  {ip_r[:8]}")
    print(f"    Shrik: {ip_s[:8]}")
    print(f"    -> {'SAME' if eq else 'DIFFERENT'} ({(t1-t0):.1f}s)")

    # 7. k-clique counts
    print(f"\n[7] Clique counts:")
    for kk in [2, 3, 4]:
        t0 = time.time()
        c_r = count_k_cliques(A_rook, kk)
        c_s = count_k_cliques(A_shrik, kk)
        t1 = time.time()
        eq = c_r == c_s
        results[f'clique_{kk}'] = eq
        print(f"    K_{kk}: Rook={c_r}, Shrikhande={c_s} -> {'SAME' if eq else 'DIFFERENT'} ({(t1-t0)*1000:.0f}ms)")

    # 8. Induced subgraph type counts (k=3,4)
    print(f"\n[8] Induced subgraph type distribution:")
    for kk in [3, 4]:
        t0 = time.time()
        types_r = count_induced_subgraph_types(A_rook, kk)
        types_s = count_induced_subgraph_types(A_shrik, kk)
        t1 = time.time()
        eq = types_r == types_s
        results[f'induced_{kk}'] = eq
        nr = len(types_r)
        ns = len(types_s)
        print(f"    k={kk}: Rook={nr} types, Shrikhande={ns} types -> {'SAME' if eq else 'DIFFERENT'} ({(t1-t0):.1f}s)")
        if not eq:
            print(f"    Rook types: {sorted(types_r.values())}")
            print(f"    Shrik types: {sorted(types_s.values())}")

    # 9. 1-WL
    print(f"\n[9] 1-WL color refinement:")
    t0 = time.time()
    w1_r = wl_1(A_rook)
    w1_s = wl_1(A_shrik)
    t1 = time.time()
    eq = w1_r == w1_s
    results['1-WL'] = eq
    print(f"    Rook:  {len(set(w1_r))} color classes")
    print(f"    Shrik: {len(set(w1_s))} color classes")
    print(f"    -> {'SAME (fails to distinguish)' if eq else 'DIFFERENT (distinguishes)'} ({(t1-t0)*1000:.1f}ms)")

    # 10. 2-WL
    print(f"\n[10] 2-WL pair refinement:")
    t0 = time.time()
    w2_r = wl_2(A_rook)
    w2_s = wl_2(A_shrik)
    t1 = time.time()
    eq = w2_r == w2_s
    results['2-WL'] = eq
    print(f"    Rook:  {len(set(w2_r))} pair-color classes, dist={dict(sorted(Counter(w2_r).items()))}")
    print(f"    Shrik: {len(set(w2_s))} pair-color classes, dist={dict(sorted(Counter(w2_s).items()))}")
    print(f"    -> {'SAME (fails to distinguish)' if eq else 'DIFFERENT (distinguishes)'} ({(t1-t0)*1000:.1f}ms)")

    # 11. 3-WL (warning: n=16 -> 4096 triples, expensive)
    print(f"\n[11] 3-WL triple refinement (n^3=4096 triples):")
    print(f"    Computing... (may take a few minutes)")
    t0 = time.time()
    w3_r = wl_3(A_rook)
    w3_s = wl_3(A_shrik)
    t1 = time.time()
    eq = w3_r == w3_s
    results['3-WL'] = eq
    print(f"    Rook:  {len(set(w3_r))} triple-color classes")
    print(f"    Shrik: {len(set(w3_s))} triple-color classes")
    print(f"    -> {'SAME (fails to distinguish)' if eq else 'DIFFERENT (distinguishes)'} ({(t1-t0):.1f}s)")

    # ================================================
    # SUMMARY
    # ================================================
    print("\n" + "="*65)
    print("SUMMARY: Shrikhande vs Rook(4x4) — SRG(16,6,2,2)")
    print("="*65)

    same = [k for k, v in results.items() if v]
    diff = [k for k, v in results.items() if not v]

    print(f"\nInvariants that are SAME ({len(same)}):")
    for k in same:
        print(f"  = {k}")

    print(f"\nInvariants that DIFFER ({len(diff)}):")
    for k in diff:
        print(f"  X {k}")

    if diff:
        print(f"\nCONCLUSION: Shrikhande and Rook(4x4) ARE DISTINGUISHABLE!")
        print(f"  First distinguishing invariant: {diff[0]}")
        print(f"\n  CONTRAST with n=9 pair:")
        print(f"  - Paley(9) vs Rook(3x3): quantum isomorphic (ALL invariants same)")
        print(f"  - Shrikhande vs Rook(4x4): NOT quantum isomorphic (some differ)")
        print(f"\n  The Counting Revolution extends to SRG(16,6,2,2)!")
    else:
        print(f"\nCONCLUSION: ALL tested invariants are SAME!")
        print(f"  Shrikhande and Rook(4x4) may also be quantum isomorphic.")
        print(f"  This would be a new discovery beyond the known theory.")

    print("\nDone.")
