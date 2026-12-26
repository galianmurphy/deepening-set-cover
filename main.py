#!/usr/bin/env python3
"""Exact set cover benchmark entry (Python, standard library only).

Reads T cases from stdin; each case is "U M" followed by M lines
"k e1 ... ek". Prints, per case, the smallest number of subsets
whose union is {0..U-1}, or -1 when some element is in no subset.

Approach: iterative deepening on the answer. For a budget k we ask
"can k subsets cover everything?" with a bounded exact search that
branches on a chosen uncovered element and prunes with a packing
lower bound (a set of uncovered elements no one subset covers two
of needs one subset each). k starts at that bound for the full
universe, so the first budget that succeeds is the optimum and no
smaller cover is ever missed. Dominated subsets are removed first.
"""
import sys
sys.setrecursionlimit(10000)


def minimum_cover(universe, subsets):
    full = (1 << universe) - 1
    unique = {}
    for s in subsets:
        mask = 0
        for e in s:
            mask |= 1 << e
        if mask:
            unique[mask] = True
    masks = list(unique)
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    # A subset inside another is dead weight for a minimum cover.
    masks.sort(key=lambda m: bin(m).count("1"), reverse=True)
    useful = []
    for mask in masks:
        if all(mask & other != mask for other in useful):
            useful.append(mask)
    masks = useful
    by_element = [[] for _ in range(universe)]
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            by_element[bit.bit_length() - 1].append(mask)
            rest ^= bit

    def packing(uncovered):
        """Lower bound: elements pairwise not co-coverable."""
        forbidden = 0
        bound = 0
        rest = uncovered
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            if not forbidden & bit:
                bound += 1
                for mask in by_element[element]:
                    forbidden |= mask
            rest ^= bit
        return bound

    failed = set()

    def can_cover(uncovered, budget):
        if uncovered == 0:
            return True
        if budget == 0 or packing(uncovered) > budget:
            return False
        # Coverage bound: budget copies of the largest subset must
        # still be able to cover every uncovered element.
        largest = max(bin(m & uncovered).count("1") for m in masks)
        if largest * budget < bin(uncovered).count("1"):
            return False
        key = (uncovered, budget)
        if key in failed:
            return False
        # Pick the uncovered element contained in the fewest subsets;
        # one of those subsets must be in every cover.
        chosen = None
        rest = uncovered
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            if chosen is None or len(by_element[element]) < len(by_element[chosen]):
                chosen = element
            rest ^= bit
        # Largest fresh coverage first finds a cover sooner.
        for mask in sorted(
            by_element[chosen],
            key=lambda m: bin(m & uncovered).count("1"),
            reverse=True,
        ):
            if can_cover(uncovered & ~mask, budget - 1):
                return True
        failed.add(key)
        return False

    answer = packing(full)
    while not can_cover(full, answer):
        answer += 1
    return answer


def main():
    numbers = [int(x) for x in sys.stdin.buffer.read().split()]
    if not numbers:
        return
    cursor = 1
    lines = []
    for _ in range(numbers[0]):
        universe, count = numbers[cursor], numbers[cursor + 1]
        cursor += 2
        subsets = []
        for _ in range(count):
            size = numbers[cursor]
            cursor += 1
            subsets.append(numbers[cursor:cursor + size])
            cursor += size
        lines.append(str(minimum_cover(universe, subsets)))
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
