import json
import secrets
from importlib.util import find_spec

from sn120_v2.sampling import rollout_seed, train_seed, uniform_draw


def draw(out, k):
    if find_spec("sn120_v2.catalog_view"):
        from sn120_v2.catalog_view import LiveCatalog

        catalog = LiveCatalog(allow_retired=False).catalog()
    else:
        from sn120_v2.envs.reserve import load_reserve

        _, catalog = load_reserve(with_catalog=True, allow_retired=False)
    pool = catalog.active or catalog
    excluded = {"swe_patch_v1": "requires remote sealed rooms"}
    if not find_spec("sn120_v2.envs.mixed_grader"):
        excluded["if_verify_v1"] = "mixed grader absent"
    # Catalog also retains archived v2.0 rows for replay of historical draws.
    from sn120_v2.envs.math_pool import (
        POOL_V2_0_FILE,
        POOL_V2_0_SHA256,
        load_pool,
        pool_for_draw,
    )

    current = pool_for_draw((), "current")
    archive_only = set(load_pool(POOL_V2_0_FILE, POOL_V2_0_SHA256).task_ids) - set(current.task_ids)
    ids = [i for i in pool.task_ids if i not in archive_only and pool.task(i).slice not in excluded]
    if k > len(ids):
        raise ValueError("not enough eligible tasks")
    seed = secrets.token_bytes(32).hex()
    (out / "private.seed").write_text(seed)
    tasks = []
    for i in uniform_draw(ids, pool.sha256, seed, k).task_ids:
        t = pool.task(i)
        tasks.append(
            {
                "task_id": i,
                "kind": t.slice,
                "problem": t.problem,
                "answer": t.answer,
                "seed": rollout_seed(seed, i, 0),
            }
        )
    (out / "tasks.json").write_text(
        json.dumps({"tasks": tasks, "train_seed": train_seed(seed, ""), "excluded": excluded})
    )
    return excluded
