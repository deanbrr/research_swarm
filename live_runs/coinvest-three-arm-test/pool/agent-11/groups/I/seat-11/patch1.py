import io
s = open("body.py", encoding="utf-8").read()
old_a = '''            if CFG.get("clamp"):
                edge = bounds * sd
                lo = np.minimum(0.0, edge)
                hi = np.maximum(0.0, edge)
                m_start = np.clip(m, lo, hi)
            else:
                lo = np.full(m.shape, -np.inf)
                hi = np.full(m.shape, np.inf)
                m_start = m
            a, b = _map_fit(Zk, y, m_start if CFG.get("clamp") else m, float(CFG["prior_sd"]), lo, hi)
        p = _sigmoid(a + Zc @ b)
    except Exception:
        p = np.full(n, float(y.mean()) if y.shape[0] else 0.5)
'''
new_a = '''            if CFG.get("clamp"):
                edge = bounds * sd            # the note at face value, per SD
                lo = np.minimum(0.0, edge)
                hi = np.maximum(0.0, edge)
            else:
                lo = np.full(m.shape, -np.inf)
                hi = np.full(m.shape, np.inf)
            a, b = _map_fit(Zk, y, m, float(CFG["prior_sd"]), lo, hi)
        p = _sigmoid(a + Zc @ b)
    except Exception:
        _FALLBACKS[0] += 1
        p = np.full(n, float(y.mean()) if y.shape[0] else 0.5)
'''
assert old_a in s
s = s.replace(old_a, new_a)
old_b = '''_CYCLICAL = (1, 4, 6)      # the sectors of note N05's sample
'''
new_b = '''_CYCLICAL = (1, 4, 6)      # the sectors of note N05's sample
_FALLBACKS = [0]           # calls that fell back to the running loss rate (expected: none)
'''
assert old_b in s
s = s.replace(old_b, new_b)
open("body.py", "w", encoding="utf-8", newline="\n").write(s)
print("patched")
