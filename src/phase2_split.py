"""Allocate one representative per linked group, with old test groups isolated."""
import hashlib
import random
from collections import Counter

from phase2_inventory import OUT, read_rows, write_rows


def clusters(pages, pairs):
    parent = {r["file"]: r["file"] for r in pages}

    def root(name):
        while parent[name] != name:
            name = parent[name]
        return name

    for pair in pairs:
        x, y = root(pair["left"]), root(pair["right"])
        parent[max(x, y)] = min(x, y)
    groups = {}
    for row in pages:
        groups.setdefault(root(row["file"]), []).append(row)
    return groups


def assign(groups):
    rng = random.Random(20261217)
    representatives = []
    for name, members in sorted(groups.items()):
        protected = any(r["source"] == "locked" for r in members)
        for row in members:
            row["group"] = name
            row["role"] = "protected" if protected else "sibling"
            if row["source"] == "locked":
                row["role"] = "legacy_test"
        if not protected:
            representatives.append(rng.choice(members))

    # Six equal strata: sharpness thirds, then brightness halves within each third.
    if len(representatives) != 126:
        raise ValueError("Group count changed. Review the allocation before rebuilding.")
    representatives.sort(key=lambda r: float(r["sharpness"]))
    for start in range(0, 126, 42):
        block = sorted(representatives[start:start + 42], key=lambda r: float(r["brightness"]))
        for offset in (0, 21):
            batch = block[offset:offset + 21]
            rng.shuffle(batch)
            roles = (["seed_train"] * 4 + ["seed_val"] + ["extra_val"] * 3
                     + ["pool1"] * 4 + ["pool2"] * 4 + ["pool3"] * 4 + ["reserve"])
            for row, role in zip(batch, roles, strict=True):
                row["role"] = role


def main():
    pages = read_rows(OUT / "inventory.csv")
    pairs = read_rows(OUT / "pairs.csv")
    groups = clusters(pages, pairs)
    assign(groups)
    if len({r["sha256"] for r in pages}) != len(pages):
        raise ValueError("Repeated image digest")
    for members in groups.values():
        active = [r for r in members if r["role"] not in {"protected", "legacy_test", "sibling"}]
        if len(active) > 1 or (active and any(r["legacy"] == "test" for r in members)):
            raise ValueError("Overlapping partitions")
    path = OUT / "allocation.csv"
    write_rows(path, pages, list(pages[0]))
    for role in ("seed_train", "seed_val", "extra_val", "pool1", "pool2", "pool3", "reserve"):
        subset = [r for r in pages if r["role"] == role]
        write_rows(OUT / f"{role}.csv", subset, list(pages[0]))
    files = ["inventory", "pairs", "allocation", "seed_train", "seed_val", "extra_val",
             "pool1", "pool2", "pool3", "reserve"]
    with (OUT / "SHA256SUMS").open("w", encoding="utf-8") as stream:
        for name in files:
            digest = hashlib.sha256((OUT / f"{name}.csv").read_bytes()).hexdigest()
            stream.write(f"{digest}  {name}.csv\n")
    print(len(groups), Counter(r["role"] for r in pages))
    print(Counter(r["source"] for r in pages if r["role"].startswith("pool")))


if __name__ == "__main__":
    main()
