import json
import sys
import math


def compare_json(a, b, path="", float_tol=1e-6):
    if type(a) != type(b):
        print(f"Type mismatch at {path}: {type(a).__name__} vs {type(b).__name__}")
        return False

    if isinstance(a, dict):
        ok = True
        for k in a.keys() | b.keys():
            if k not in a:
                print(f"Missing key {path}/{k} in first JSON")
                ok = False
            elif k not in b:
                print(f"Missing key {path}/{k} in second JSON")
                ok = False
            else:
                if not compare_json(a[k], b[k], f"{path}/{k}", float_tol):
                    ok = False
        return ok

    if isinstance(a, list):
        ok = True
        if len(a) != len(b):
            print(f"Length mismatch at {path}: {len(a)} vs {len(b)}")
            return False
        for i, (x, y) in enumerate(zip(a, b)):
            if not compare_json(x, y, f"{path}[{i}]", float_tol):
                ok = False
        return ok

    if isinstance(a, float):
        if not math.isclose(a, b, rel_tol=float_tol, abs_tol=float_tol):
            print(f"Float mismatch at {path}: {a} vs {b}")
            return False
        return True

    if a != b:
        print(f"Value mismatch at {path}: {a} vs {b}")
        return False

    return True


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} file1.json file2.json")
        sys.exit(1)

    with open(sys.argv[1]) as f1, open(sys.argv[2]) as f2:
        j1, j2 = json.load(f1), json.load(f2)

    if compare_json(j1, j2, float_tol=1e-2):
        print("✅ JSONs are equal (within tolerance)")
    else:
        print("❌ JSONs differ")
