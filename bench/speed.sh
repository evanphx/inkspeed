#!/bin/sh
# End-to-end speed on the two benchmark prompts (512 new tokens, greedy).
PC="Write a Python implementation of an LRU cache class with get/put in O(1), using a dict and a doubly linked list. Include docstrings and a short usage example."
PP="Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit, fast recovery) in about 400 words."
B=${B:-./build/inkspeed}
for name in code prose; do
  [ $name = code ] && P="$PC" || P="$PP"
  printf "%-5s generate: %s\n" $name "$($B generate "$P" -n 512 2>&1 | grep -oE '[0-9.]+ tok/s' | tail -1)"
  for d in ${DEPTHS:-2 3 4}; do
    printf "%-5s speculate d%s: %s\n" $name $d "$($B speculate "$P" -n 512 -d $d -q 2>&1 | grep -oE '[0-9.]+ tok/s.*' | tail -1)"
  done
done
