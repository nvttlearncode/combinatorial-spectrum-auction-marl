"""Economic Spectrum Auction Market Generator.

Models regional spectrum license markets with:
  - Spatial adjacency graphs (e.g., 2x2 or rectangular regional grids)
  - Superadditive synergy / complementarity across contiguous spectrum bands
  - Local substitutability / diminishing returns and hard budget caps
  - Canonical economic structures:
      1. ``local_global_synergy``: Regional local bidders vs. a national global
         bidder with strong nationwide complementarity (Ausubel-Milgrom /
         Day-Cramton structure that induces VCG core failures & shill risk).
      2. ``symmetric_complementary``: Symmetric regional carriers with spatial
         adjacency synergy across contiguous licenses.
      3. ``asymmetric_budget_constrained``: Mix of large incumbents (broad
         synergy) and budget-constrained regional challengers (subadditive caps).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np


def bundle_to_mask(bundle: Sequence[int]) -> int:
    """Convert an iterable of item indices into an integer bitmask."""
    mask = 0
    for item in bundle:
        mask |= 1 << int(item)
    return mask


def mask_to_bundle(mask: int, num_items: int) -> Tuple[int, ...]:
    """Convert an integer bitmask into a sorted tuple of item indices."""
    return tuple(i for i in range(num_items) if (mask >> i) & 1)


def all_nonempty_masks(num_items: int) -> List[int]:
    """Return all 2^M - 1 non-empty bundle bitmasks in canonical order 1..2^M-1."""
    return list(range(1, 1 << num_items))


def build_grid_adjacency(num_items: int) -> List[Tuple[int, int]]:
    """Build a 2D spatial adjacency graph for M regional spectrum licenses."""
    if num_items <= 1:
        return []
    cols = int(math.ceil(math.sqrt(num_items)))
    edges: List[Tuple[int, int]] = []
    for idx in range(num_items):
        r, c = divmod(idx, cols)
        # Right neighbor
        if c + 1 < cols and idx + 1 < num_items:
            edges.append((idx, idx + 1))
        # Bottom neighbor
        if idx + cols < num_items:
            edges.append((idx, idx + cols))
    return edges


def count_internal_edges(mask: int, edges: Sequence[Tuple[int, int]]) -> int:
    """Count spatial adjacency edges whose endpoints are both inside ``mask``."""
    cnt = 0
    for u, v in edges:
        if ((mask >> u) & 1) and ((mask >> v) & 1):
            cnt += 1
    return cnt


def is_connected_mask(mask: int, num_items: int, edges: Sequence[Tuple[int, int]]) -> bool:
    """Check whether the licenses in ``mask`` form a single connected component."""
    if mask == 0:
        return False
    items = mask_to_bundle(mask, num_items)
    if len(items) <= 1:
        return True
    adj: Dict[int, List[int]] = {i: [] for i in items}
    for u, v in edges:
        if ((mask >> u) & 1) and ((mask >> v) & 1):
            adj[u].append(v)
            adj[v].append(u)
    visited = set()
    stack = [items[0]]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        for nxt in adj[node]:
            if nxt not in visited:
                stack.append(nxt)
    return len(visited) == len(items)


@dataclass
class AuctionInstance:
    """Single combinatorial spectrum auction instance in XOR bidding language.

    Attributes:
        num_items: Number of spectrum licenses M.
        num_bidders: Number of participating bidders N.
        bids: List of length N; ``bids[i]`` maps bundle bitmask -> valuation/bid (>= 0).
        bidder_roles: Human-readable role tag for each bidder (e.g. 'local', 'global').
        scenario: Name of the market scenario.
        adjacency: Spatial adjacency edges between licenses.
        budgets: Optional budget cap per bidder (None if unconstrained).
        metadata: Additional diagnostic information.
    """

    num_items: int
    num_bidders: int
    bids: List[Dict[int, float]]
    bidder_roles: List[str] = field(default_factory=list)
    scenario: str = "custom"
    adjacency: List[Tuple[int, int]] = field(default_factory=list)
    budgets: Optional[List[Optional[float]]] = None
    metadata: Dict[str, float] = field(default_factory=dict)

    def valuation(self, bidder: int, mask: int) -> float:
        """Return bidder's value for bundle ``mask`` (0.0 for empty or unlisted)."""
        if mask == 0:
            return 0.0
        return float(self.bids[bidder].get(mask, 0.0))

    def to_dense_matrix(self) -> np.ndarray:
        """Convert XOR bids into a dense (N, 2^M - 1) array ordered by mask 1..2^M-1."""
        num_bundles = (1 << self.num_items) - 1
        mat = np.zeros((self.num_bidders, num_bundles), dtype=np.float64)
        for i, bdict in enumerate(self.bids):
            for mask, val in bdict.items():
                if 1 <= mask <= num_bundles and val > 0.0:
                    mat[i, mask - 1] = float(val)
        return mat

    @classmethod
    def from_dense_matrix(
        cls,
        matrix: np.ndarray,
        num_items: int,
        bidder_roles: Optional[List[str]] = None,
        scenario: str = "custom",
        adjacency: Optional[List[Tuple[int, int]]] = None,
    ) -> "AuctionInstance":
        """Reconstruct an AuctionInstance from a dense (N, 2^M - 1) valuation matrix."""
        arr = np.asarray(matrix, dtype=np.float64)
        num_bidders, num_bundles = arr.shape
        expected_bundles = (1 << num_items) - 1
        if num_bundles != expected_bundles:
            raise ValueError(
                f"Expected {expected_bundles} bundles for M={num_items}, got {num_bundles}"
            )
        bids: List[Dict[int, float]] = []
        for i in range(num_bidders):
            bdict: Dict[int, float] = {}
            for k in range(num_bundles):
                val = float(arr[i, k])
                if val > 1e-12:
                    bdict[k + 1] = val
            bids.append(bdict)
        return cls(
            num_items=num_items,
            num_bidders=num_bidders,
            bids=bids,
            bidder_roles=bidder_roles or [f"bidder_{i}" for i in range(num_bidders)],
            scenario=scenario,
            adjacency=adjacency if adjacency is not None else build_grid_adjacency(num_items),
        )

    def with_modified_bids(self, new_bids: List[Dict[int, float]]) -> "AuctionInstance":
        """Create a copy of this instance with replaced bids (preserving metadata)."""
        return AuctionInstance(
            num_items=self.num_items,
            num_bidders=len(new_bids),
            bids=new_bids,
            bidder_roles=list(self.bidder_roles[: len(new_bids)]),
            scenario=self.scenario,
            adjacency=list(self.adjacency),
            budgets=list(self.budgets) if self.budgets is not None else None,
            metadata=dict(self.metadata),
        )

    def enforce_free_disposal(self) -> "AuctionInstance":
        """Ensure monotonicity v_i(S) <= v_i(T) for S subset T on dense markets."""
        if self.num_items > 10:
            return self
        mat = self.to_dense_matrix()
        num_bundles = mat.shape[1]
        for mask in range(1, num_bundles + 1):
            for m in range(self.num_items):
                if (mask >> m) & 1:
                    sub = mask ^ (1 << m)
                    if sub > 0:
                        mat[:, mask - 1] = np.maximum(mat[:, mask - 1], mat[:, sub - 1])
        return AuctionInstance.from_dense_matrix(
            mat,
            num_items=self.num_items,
            bidder_roles=self.bidder_roles,
            scenario=self.scenario,
            adjacency=self.adjacency,
        )


class SpectrumMarketGenerator:
    """Configurable generator for economic combinatorial spectrum auction instances."""

    SUPPORTED_SCENARIOS = (
        "local_global_synergy",
        "symmetric_complementary",
        "asymmetric_budget_constrained",
    )

    def __init__(
        self,
        scenario: str = "local_global_synergy",
        num_items: int = 4,
        num_bidders: int = 4,
        synergy_strength: float = 1.0,
        seed: int = 42,
    ) -> None:
        if scenario not in self.SUPPORTED_SCENARIOS:
            raise ValueError(
                f"Unknown scenario '{scenario}'. Choose from {self.SUPPORTED_SCENARIOS}"
            )
        self.scenario = scenario
        self.num_items = num_items
        self.num_bidders = num_bidders
        self.synergy_strength = synergy_strength
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.adjacency = build_grid_adjacency(num_items)

    def _enumerate_candidate_masks(self, max_sparse_bundles: int = 24) -> List[int]:
        """Return full bundle set for M <= 6, or structured sparse bundles for larger M."""
        if self.num_items <= 6:
            return all_nonempty_masks(self.num_items)
        # For large M stress tests, generate economically meaningful singletons,
        # adjacent pairs/triples, regional corridors, and the grand bundle.
        masks = set()
        for m in range(self.num_items):
            masks.add(1 << m)
        for u, v in self.adjacency:
            masks.add((1 << u) | (1 << v))
        # Connected triples and quads via random walks on adjacency
        adj_map: Dict[int, List[int]] = {m: [] for m in range(self.num_items)}
        for u, v in self.adjacency:
            adj_map[u].append(v)
            adj_map[v].append(u)
        for start in range(self.num_items):
            cur_mask = 1 << start
            frontier = list(adj_map[start])
            for _ in range(min(3, self.num_items - 1)):
                if not frontier:
                    break
                nxt = int(self.rng.choice(frontier))
                cur_mask |= 1 << nxt
                masks.add(cur_mask)
                for nb in adj_map[nxt]:
                    if not ((cur_mask >> nb) & 1):
                        frontier.append(nb)
        # Half-market packages and full grand bundle
        half = self.num_items // 2
        masks.add((1 << half) - 1)
        masks.add(((1 << self.num_items) - 1) ^ ((1 << half) - 1))
        masks.add((1 << self.num_items) - 1)
        ordered = sorted(masks)
        if len(ordered) > max_sparse_bundles and self.num_items > 6:
            # Always keep all singletons, adjacency pairs, and grand bundle
            must_keep = [1 << m for m in range(self.num_items)] + [(1 << self.num_items) - 1]
            extras = [m for m in ordered if m not in must_keep]
            chosen = list(
                self.rng.choice(
                    extras,
                    size=max(0, max_sparse_bundles - len(must_keep)),
                    replace=False,
                )
            )
            ordered = sorted(set(must_keep + [int(x) for x in chosen]))
        return ordered

    def sample_instance(self) -> AuctionInstance:
        """Sample a single AuctionInstance from the configured economic scenario."""
        if self.scenario == "local_global_synergy":
            return self._sample_local_global()
        if self.scenario == "symmetric_complementary":
            return self._sample_symmetric_complementary()
        if self.scenario == "asymmetric_budget_constrained":
            return self._sample_asymmetric_budget()
        raise RuntimeError(f"Unhandled scenario: {self.scenario}")

    def sample_batch(self, n_instances: int) -> List[AuctionInstance]:
        """Sample ``n_instances`` i.i.d. auction instances."""
        return [self.sample_instance() for _ in range(n_instances)]

    def sample_dense_tensor(self, n_instances: int) -> np.ndarray:
        """Sample ``n_instances`` as a (n_instances, N, 2^M - 1) float32 array."""
        if self.num_items > 8:
            raise ValueError("Dense tensor generation only supported for M <= 8.")
        instances = self.sample_batch(n_instances)
        return np.stack([inst.to_dense_matrix() for inst in instances], axis=0).astype(
            np.float32
        )

    def _enforce_free_disposal_dict(
        self, bdict: Dict[int, float], masks: List[int]
    ) -> Dict[int, float]:
        """Ensure monotonicity on full-enumeration markets (M <= 6)."""
        if self.num_items > 6:
            return {k: round(float(v), 6) for k, v in bdict.items() if v > 1e-9}
        # masks are ordered 1..2^M-1, so every strict subset appears earlier
        out = dict(bdict)
        for mask in masks:
            best = out.get(mask, 0.0)
            for m in range(self.num_items):
                if (mask >> m) & 1:
                    sub = mask ^ (1 << m)
                    if sub > 0 and out.get(sub, 0.0) > best:
                        best = out[sub]
            out[mask] = round(float(best), 6)
        return out

    def _sample_local_global(self) -> AuctionInstance:
        """Local vs. Global bidder structure (Ausubel-Milgrom / Day-Cramton).

        - First N - 1 bidders are regional/local carriers: high value on a
          contiguous local footprint (1-2 licenses) with local adjacency synergy,
          then strong substitutability (diminishing marginal value) beyond 2 licenses.
        - Last bidder (index N - 1) is a national/global carrier: modest standalone
          value on single licenses, strong superadditive synergy for large
          connected packages and especially the full nationwide package.
        """
        M = self.num_items
        N = self.num_bidders
        masks = self._enumerate_candidate_masks()
        grand_mask = (1 << M) - 1
        bids: List[Dict[int, float]] = []
        roles: List[str] = []

        # Partition licenses into regional territories for local bidders
        n_locals = max(1, N - 1)
        # Build preferred contiguous regions (pairs/corridors) so locals can form
        # high-value disjoint winning coalitions that trigger VCG core violations.
        preferred_regions: List[int] = []
        half = max(1, M // 2)
        region_a = (1 << half) - 1
        region_b = grand_mask ^ region_a
        for i in range(n_locals):
            if i == 0:
                preferred_regions.append(region_a)
            elif i == 1 and region_b > 0:
                preferred_regions.append(region_b)
            else:
                # Pick a random adjacent pair or single license
                if self.adjacency:
                    u, v = self.adjacency[int(self.rng.integers(0, len(self.adjacency)))]
                    preferred_regions.append((1 << u) | (1 << v))
                else:
                    preferred_regions.append(1 << (i % M))

        for i in range(n_locals):
            roles.append(f"local_{i}")
            pref = preferred_regions[i]
            base_vals = self.rng.uniform(0.35, 0.75, size=M)
            # Boost bidder's home territory licenses
            for m in range(M):
                if (pref >> m) & 1:
                    base_vals[m] = self.rng.uniform(1.6, 2.8)
            bdict: Dict[int, float] = {}
            for mask in masks:
                overlap = mask & pref
                outside = mask & (~pref)
                k_in = overlap.bit_count()
                k_out = outside.bit_count()
                if k_in == 0:
                    # Very weak interest outside home region
                    val = 0.25 * sum(base_vals[m] for m in range(M) if (mask >> m) & 1)
                else:
                    raw_in = sum(base_vals[m] for m in range(M) if (overlap >> m) & 1)
                    # Local complementarity if capturing entire home territory
                    syn_bonus = (
                        0.45 * self.synergy_strength * raw_in
                        if overlap == pref and pref.bit_count() >= 2
                        else 0.15 * self.synergy_strength * count_internal_edges(overlap, self.adjacency)
                    )
                    # Strong substitutability (saturation) outside home region
                    extra_out = 0.15 * sum(
                        base_vals[m] for m in range(M) if (outside >> m) & 1
                    )
                    if k_out > 0:
                        extra_out = extra_out / (1.0 + 0.6 * k_out)
                    val = raw_in + syn_bonus + extra_out
                bdict[mask] = float(val)
            bids.append(self._enforce_free_disposal_dict(bdict, masks))

        # Global national bidder (index N - 1)
        roles.append("global_national")
        global_base = self.rng.uniform(0.65, 1.15, size=M)
        global_scale = self.rng.uniform(0.95, 1.35)
        gdict: Dict[int, float] = {}
        for mask in masks:
            k = mask.bit_count()
            lin_val = sum(global_base[m] for m in range(M) if (mask >> m) & 1)
            edges_in = count_internal_edges(mask, self.adjacency)
            connected = is_connected_mask(mask, M, self.adjacency)
            if k == 1:
                val = 0.35 * lin_val
            elif mask == grand_mask:
                # Superadditive nationwide package synergy (creates strong blocking coalition)
                val = global_scale * (
                    lin_val * (1.0 + 1.15 * self.synergy_strength)
                    + 0.65 * self.synergy_strength * edges_in
                )
            else:
                conn_mult = 1.0 + (0.35 if connected else 0.08) * self.synergy_strength * (k - 1) / max(1, M - 1)
                val = global_scale * lin_val * conn_mult + 0.18 * self.synergy_strength * edges_in
            gdict[mask] = float(val)
        bids.append(self._enforce_free_disposal_dict(gdict, masks))

        return AuctionInstance(
            num_items=M,
            num_bidders=N,
            bids=bids,
            bidder_roles=roles,
            scenario=self.scenario,
            adjacency=list(self.adjacency),
            metadata={"synergy_strength": self.synergy_strength},
        )

    def _sample_symmetric_complementary(self) -> AuctionInstance:
        """Symmetric regional carriers with spatial adjacency complementarity."""
        M = self.num_items
        N = self.num_bidders
        masks = self._enumerate_candidate_masks()
        bids: List[Dict[int, float]] = []
        roles: List[str] = [f"carrier_{i}" for i in range(N)]

        for _ in range(N):
            base_vals = self.rng.uniform(1.0, 2.5, size=M)
            carrier_affinity = self.rng.uniform(0.85, 1.25)
            bdict: Dict[int, float] = {}
            for mask in masks:
                k = mask.bit_count()
                lin_val = sum(base_vals[m] for m in range(M) if (mask >> m) & 1)
                edges_in = count_internal_edges(mask, self.adjacency)
                connected = is_connected_mask(mask, M, self.adjacency)
                # Superadditive spatial synergy on contiguous bundles
                synergy_factor = 1.0 + 0.32 * self.synergy_strength * (edges_in / max(1, M - 1))
                if connected and k >= 3:
                    synergy_factor += 0.22 * self.synergy_strength
                # Mild organizational capacity drag at full market for realism
                val = carrier_affinity * lin_val * synergy_factor
                bdict[mask] = float(val)
            bids.append(self._enforce_free_disposal_dict(bdict, masks))

        return AuctionInstance(
            num_items=M,
            num_bidders=N,
            bids=bids,
            bidder_roles=roles,
            scenario=self.scenario,
            adjacency=list(self.adjacency),
            metadata={"synergy_strength": self.synergy_strength},
        )

    def _sample_asymmetric_budget(self) -> AuctionInstance:
        """Asymmetric incumbents (broad synergy) + budget-constrained challengers."""
        M = self.num_items
        N = self.num_bidders
        masks = self._enumerate_candidate_masks()
        n_incumbents = max(1, N // 2)
        bids: List[Dict[int, float]] = []
        roles: List[str] = []
        budgets: List[Optional[float]] = []

        for i in range(N):
            is_incumbent = i < n_incumbents
            if is_incumbent:
                roles.append(f"incumbent_{i}")
                budget_cap: Optional[float] = None
                base_vals = self.rng.uniform(1.1, 2.3, size=M)
                bdict: Dict[int, float] = {}
                for mask in masks:
                    k = mask.bit_count()
                    lin_val = sum(base_vals[m] for m in range(M) if (mask >> m) & 1)
                    edges_in = count_internal_edges(mask, self.adjacency)
                    syn = 1.0 + 0.38 * self.synergy_strength * (edges_in / max(1, M - 1))
                    if k == M:
                        syn += 0.25 * self.synergy_strength
                    bdict[mask] = float(lin_val * syn)
                bids.append(self._enforce_free_disposal_dict(bdict, masks))
                budgets.append(budget_cap)
            else:
                roles.append(f"challenger_{i - n_incumbents}")
                # Challengers have strong local valuation on 1-2 regions but hard budget cap
                cap = float(self.rng.uniform(3.4, 5.2))
                budgets.append(cap)
                base_vals = self.rng.uniform(0.8, 1.6, size=M)
                focus_a = (i * 2) % M
                focus_b = (focus_a + 1) % M
                base_vals[focus_a] = self.rng.uniform(2.2, 3.2)
                base_vals[focus_b] = self.rng.uniform(2.0, 3.0)
                bdict = {}
                for mask in masks:
                    k = mask.bit_count()
                    lin_val = sum(base_vals[m] for m in range(M) if (mask >> m) & 1)
                    # Local complementarity on focus pair, then concave saturation + budget cap
                    if ((mask >> focus_a) & 1) and ((mask >> focus_b) & 1):
                        lin_val *= 1.0 + 0.25 * self.synergy_strength
                    if k > 2:
                        # Substitutability / diminishing returns
                        lin_val = lin_val * (2.0 / k) ** 0.35
                    val = min(cap, lin_val)
                    bdict[mask] = float(val)
                bids.append(self._enforce_free_disposal_dict(bdict, masks))

        return AuctionInstance(
            num_items=M,
            num_bidders=N,
            bids=bids,
            bidder_roles=roles,
            scenario=self.scenario,
            adjacency=list(self.adjacency),
            budgets=budgets,
            metadata={"synergy_strength": self.synergy_strength},
        )
