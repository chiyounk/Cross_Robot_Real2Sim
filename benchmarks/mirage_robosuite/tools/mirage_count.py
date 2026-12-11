"""Print 'succ / n' for a finished Mirage target.txt (n_rollouts reached), else PARTIAL."""
import json, sys
t = open(sys.argv[1]).read()
t = t[:t.index('}{') + 1] if '}{' in t else t
d = json.loads(t)
need = int(sys.argv[2]) if len(sys.argv) > 2 else 10
print(f"{int(sum(d['Num_Success']))} / {d['Num Rollouts']}" if d['Num Rollouts'] >= need else "PARTIAL")
