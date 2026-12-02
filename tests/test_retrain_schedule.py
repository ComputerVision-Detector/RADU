import unittest

from src.training.retrain import DIAGRAMS, FORMULAS, TABLES, EpochOrder, public_order, team_order


class RetrainScheduleTests(unittest.TestCase):
    def test_exact_mixture_and_continuing_large_pools(self):
        pools = {}
        offset = 0
        for name in DIAGRAMS + FORMULAS + TABLES:
            length = 2 if name in DIAGRAMS or name == TABLES[0] else 100
            pools[name] = list(range(offset, offset + length))
            offset += length
        orders = public_order(pools, 3, (24, 20, 20), 42)
        self.assertEqual(public_order(pools, 3, (24, 20, 20), 42), orders)
        for group, count in zip((DIAGRAMS, FORMULAS, TABLES), (24, 20, 20)):
            inventory = set(i for s in group for i in pools[s])
            for epoch in orders:
                self.assertEqual(sum(i in inventory for i in epoch), count)
        for name in FORMULAS:
            drawn = [i for epoch in orders for i in epoch if i in pools[name]]
            self.assertEqual(len(drawn), len(set(drawn)))
        self.assertNotEqual(orders[0], orders[1])
        sampler = EpochOrder(orders)
        sampler.set_epoch(2)
        self.assertEqual(list(sampler)[5:], orders[2][5:])

    def test_team_once_per_epoch(self):
        team, public = list(range(9)), list(range(100, 130))
        epochs = team_order(team, public, 3, 42)
        for epoch in epochs:
            self.assertEqual(sorted(i for i in epoch if i in team), team)
            self.assertEqual(len(epoch), 14)
        self.assertEqual(len({i for epoch in epochs for i in epoch if i in public}), 15)

    def test_missing_source_refused(self):
        with self.assertRaises(ValueError):
            public_order({}, 3, (24, 20, 20), 42)


class PublicPreparationTests(unittest.TestCase):
    def test_exact_packed_input_and_reserved_image_exclusion(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from src.training.prepare import read_jsonl, sha256
        from src.training.retrain import prepare_run, read, write

        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "original"
            src.mkdir()
            train, val = [], []
            for source in DIAGRAMS + FORMULAS + TABLES:
                for n in range(9):
                    img = src / f"{source}-{n}"
                    img.write_bytes(img.name.encode())
                    row = {"id":img.name, "image":str(img), "dataset":source, "image_sha256":sha256(img),
                           "groups":[img.name], "split":"train" if n else "validation"}
                    (train if n else val).append(row)
            for name, rows in (("train", train), ("validation", val)):
                (src / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            # No public or team test.jsonl exists, so opening one would fail this test.
            digests = {k:sha256(src / f"{k}.jsonl") for k in ("train","validation")}
            write(src / "manifest.json", {"split_sha256":digests})
            write(src / "token_scan_100_200.json", {"model_revision":"abc", "max_pixels":100, "budget":200,
                   "excluded":{"failed":[]}, "max_tokens":199, "split_sha256":digests})
            pages = [{"id":f"p{k}", "split":name, "image_sha256":train[k]["image_sha256"], "groups":[]}
                     for k, name in enumerate(("train","validation","test"))]
            write(root / "reservation.json", {"pages":pages})
            (root / "reservation.sha256").write_text(sha256(root / "reservation.json"))
            write(root / "base.json", {"seed":42, "model_revision":"abc", "max_pixels":100, "max_sequence_tokens":200})
            with patch("src.training.retrain.public_order",
                       side_effect=lambda pools, seed: public_order(pools, budgets=(12,10,10), seed=seed)):
                prepare_run("public", src, root/"reservation.json", root/"result", root/"base.json")
            packed = list(read_jsonl(root/"result/train.jsonl"))
            self.assertTrue(set(r["image_sha256"] for r in packed).isdisjoint(p["image_sha256"] for p in pages))
            orders = read(root/"result/order.json")
            self.assertEqual(list(map(len, orders)), [32,32,32])
            self.assertTrue(all(0 <= i < len(packed) for e in orders for i in e))
            self.assertEqual(read(root/"result/manifest.json")["order_sha256"], sha256(root/"result/order.json"))
