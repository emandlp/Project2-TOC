#!/usr/bin/env python3
"""
traceTM_<team>.py

Program 1: Trace NTM behavior with breadth-first exploration.

Usage:
    python traceTM_solo.py machine.csv input_string \
        --max_depth 200 --max_steps 100000

If you omit the flags, defaults are used.
"""

import csv
import argparse
from typing import Dict, List, Tuple, Optional, Any


BLANK = "_"  # underscore represents blank as in the handout


class Config:
    """
    Single-tape configuration, represented as:
        left:  string of cells strictly left of the head
        head:  character under the head
        right: string of cells strictly right of the head
        state: current state name
    """

    __slots__ = ("left", "head", "right", "state")

    def __init__(self, left: str, head: str, right: str, state: str):
        self.left = left
        self.head = head
        self.right = right
        self.state = state

    def copy(self) -> "Config":
        return Config(self.left, self.head, self.right, self.state)

    def tuple_view(self) -> Tuple[str, str, str, str]:
        """Return (left, state, head, right) for printing."""
        return self.left, self.state, self.head, self.right


def read_tm_csv(path: str):
    """
    Read a 1-tape TM/NTM from CSV in the format described in the handout.

    Header:
        1: machine name
        2: list of states          (ignored)
        3: list of Sigma chars     (ignored)
        4: list of Gamma chars     (ignored)
        5: start state
        6: accept state
        7: reject state

    Transitions (one per line):
        current_state, read_char, next_state, write_char, direction(L/R)
    """
    with open(path, newline="") as f:
        reader = csv.reader(f)

        # Header lines
        try:
            machine_name = next(reader)[0].strip()
            _states_line = next(reader)  # ignored
            _sigma_line = next(reader)   # ignored
            _gamma_line = next(reader)   # ignored
            start_state = next(reader)[0].strip()
            accept_state = next(reader)[0].strip()
            reject_state = next(reader)[0].strip()
        except StopIteration:
            raise ValueError("TM file does not contain the required 7 header lines")

        # Transitions: map (state, read_char) -> list of (next_state, write_char, dir)
        transitions: Dict[Tuple[str, str], List[Tuple[str, str, str]]] = {}

        for row in reader:
            if not row:
                continue
            if len(row) < 5:
                raise ValueError(f"Bad transition line (need 5 items): {row}")

            cur_state = row[0].strip()
            read_char = row[1].strip()
            next_state = row[2].strip()
            write_char = row[3].strip()
            direction = row[4].strip().upper()

            if direction not in ("L", "R"):
                raise ValueError(
                    f"Direction must be 'L' or 'R', got '{direction}' in row {row}"
                )

            key = (cur_state, read_char)
            transitions.setdefault(key, []).append((next_state, write_char, direction))

    return machine_name, start_state, accept_state, reject_state, transitions


def initial_config(input_string: str, start_state: str) -> Config:
    """Build the starting configuration from the input string."""
    if input_string:
        head = input_string[0]
        right = input_string[1:]
    else:
        head = BLANK
        right = ""
    left = ""
    return Config(left, head, right, start_state)


def apply_transition_single(
    cfg: Config, next_state: str, write_char: str, direction: str
) -> Config:
    """
    Apply a single transition to a configuration,
    returning a NEW configuration.
    """
    left = cfg.left
    head = write_char  # write first
    right = cfg.right

    if direction == "R":
        # move head right: current head joins left; new head comes from right or blank
        new_left = left + head
        if right:
            new_head = right[0]
            new_right = right[1:]
        else:
            new_head = BLANK
            new_right = ""
    elif direction == "L":
        # move head left: current head joins right; new head from left or blank
        new_right = head + right
        if left:
            new_head = left[-1]
            new_left = left[:-1]
        else:
            new_head = BLANK
            new_left = ""
    else:
        raise ValueError(f"Unknown direction {direction}")

    return Config(new_left, new_head, new_right, next_state)


def expand_config(
    cfg: Config,
    accept_state: str,
    reject_state: str,
    transitions: Dict[Tuple[str, str], List[Tuple[str, str, str]]],
) -> List[Config]:
    """
    Produce children of cfg according to the NTM transition function.

    - If cfg.state is accept or reject -> leaf, no children.
    - If there is no defined transition, go to reject_state (implicit reject, leaf).
    - Otherwise, one child for each transition (nondeterminism).
    """
    if cfg.state == accept_state or cfg.state == reject_state:
        return []

    key = (cfg.state, cfg.head)
    trans = transitions.get(key)

    # implicit transition to reject if undefined
    if not trans:
        child = cfg.copy()
        child.state = reject_state
        return [child]

    children: List[Config] = []
    for (next_state, write_char, direction) in trans:
        children.append(
            apply_transition_single(cfg, next_state, write_char, direction)
        )

    return children


def run_trace(
    machine_path: str,
    input_string: str,
    max_depth: Optional[int],
    max_steps: Optional[int],
):
    (
        machine_name,
        start_state,
        accept_state,
        reject_state,
        transitions,
    ) = read_tm_csv(machine_path)

    print(f"Machine: {machine_name}")
    print(f"Input string: {input_string}")
    print()

    # BFS tree: levels[level_index] = list of Configs
    levels: List[List[Config]] = []
    parents: List[List[Optional[int]]] = []  # parent index in previous level

    root = initial_config(input_string, start_state)
    levels.append([root])
    parents.append([None])

    total_transitions_simulated = 0  # count of edges in explored part of tree
    total_nonleaves = 0             # configs (non-accept/reject) that had >=1 child

    accept_location: Optional[Tuple[int, int]] = None
    step_limit_hit = False

    # BFS over configuration levels
    while True:
        current_level_index = len(levels) - 1
        current_level = levels[current_level_index]

        # Check if any config in this level is already accepting
        for idx, cfg in enumerate(current_level):
            if cfg.state == accept_state:
                accept_location = (current_level_index, idx)
                break
        if accept_location is not None:
            break

        # Prepare next level
        next_level: List[Config] = []
        next_parents: List[Optional[int]] = []

        # Generate children
        for idx, cfg in enumerate(current_level):
            children = expand_config(cfg, accept_state, reject_state, transitions)

            if cfg.state not in (accept_state, reject_state) and children:
                total_nonleaves += 1
                total_transitions_simulated += len(children)

            for child in children:
                next_level.append(child)
                next_parents.append(idx)

            # Step limit?
            if max_steps is not None and total_transitions_simulated >= max_steps:
                step_limit_hit = True
                break

        # No children at all -> all paths ended (accept/reject); if no accept, it's reject
        if not next_level:
            break

        levels.append(next_level)
        parents.append(next_parents)

        # Depth limit? (depth = index of level)
        if max_depth is not None and len(levels) - 1 >= max_depth:
            step_limit_hit = True
            break

        if step_limit_hit:
            break

    tree_depth = len(levels) - 1
    print(f"Tree depth (levels of configurations): {tree_depth}")
    print(f"Total transitions simulated: {total_transitions_simulated}")

    if total_nonleaves > 0:
        avg_nondet = total_transitions_simulated / total_nonleaves
    else:
        avg_nondet = 0.0
    print(f"Average nondeterminism: {avg_nondet:.3f}")
    print()

    if step_limit_hit and accept_location is None:
        print("Execution stopped after reaching step/depth limit.")
        return

    # If we found an accept state
    if accept_location is not None:
        level_idx, cfg_idx = accept_location
        steps_to_accept = level_idx
        print(f"String accepted in {steps_to_accept} transitions.")
        print("Accepting path (left_of_head, state, head_char, right_of_head):")

        # Reconstruct path from root to accepting configuration
        path: List[Config] = []
        li, ci = level_idx, cfg_idx
        while li >= 0:
            cfg = levels[li][ci]
            path.append(cfg)
            parent_idx = parents[li][ci]
            if parent_idx is None:
                break
            li -= 1
            ci = parent_idx

        path.reverse()
        for cfg in path:
            left, state, head, right = cfg.tuple_view()
            print(f"{left} , {state} , {head} , {right}")
    else:
        # No accepting configuration, and search ended naturally: reject
        print(f"String rejected in {tree_depth} transitions (max depth reached).")


def main():
    parser = argparse.ArgumentParser(
        description="Trace all computation paths of a (non)deterministic TM/NTM."
    )
    parser.add_argument("machine", help="Path to TM/NTM CSV file")
    parser.add_argument("input", help="Input string for the tape")
    parser.add_argument(
        "--max_depth",
        type=int,
        default=None,
        help="Maximum depth of configuration tree (levels).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum number of transitions to simulate.",
    )
    args = parser.parse_args()

    run_trace(args.machine, args.input, args.max_depth, args.max_steps)


if __name__ == "__main__":
    main()
