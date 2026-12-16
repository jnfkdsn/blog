"""Exact token prefixes, full-page reuse, branching and a forced next query."""

import argparse
import json
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from engine.device_pages import Store, append
from engine.pages import reuse
from measure import MIB, load
from page_device import tv

DOCUMENT = (
    "请根据下面的公告回答问题。\n"
    "市图书馆从下周一起延长开放时间。周一至周五，阅览室开放到晚上九点，借书处提前半小时关闭。"
    "周六和周日，两个区域都在下午五点关闭。法律规定的节假日，开放时间以门口的公告为准。"
    "归还图书可以使用入口右侧的自助还书箱。读者需要进入阅览室时，请在前台出示有效证件。\n"
    "自习区不接受电话预约。需要使用讨论室的读者，可以在图书馆网站预约一小时，"
    "凭预约号在前台领取钥匙。请按时归还。\n"
)
BRANCH = (
    "阅读下列材料并回答问题。\n这是一份给新同学的校园指南。\n"
    "请从下面的两座城市中选择一个介绍。\n我想了解"
)


def prefix(net, encode, workspace):
    original = encode(DOCUMENT + "问题：周五几点停止借书？")
    variants = {
        "exact128": original[:-1],
        "exact129": original,
        "saturday": encode(DOCUMENT + "问题：周六几点停止借书？"),
    }
    assert len(original) == 129
    store = Store(net, range(24))
    pool = store.pool
    pool.open("cached")
    append(net, store, workspace, ["cached"], [original])
    print("tokens", original)
    cases = []
    for name, ids in variants.items():
        common, pages, keep = reuse(original, ids, 16)
        record = dict(
            key=name,
            ids=ids,
            common=common,
            matching=pages,
            kept=keep,
            inputs=len(ids) - keep,
        )
        times = {"cold": [], "warm": []}
        outputs = {}
        for i in range(9):
            for path in ("cold", "warm") if i % 2 == 0 else ("warm", "cold"):
                pool.fork("cached", "r", keep if path == "warm" else 0)
                torch.cuda.synchronize()
                start = time.perf_counter()
                y = append(net, store, workspace, ["r"], [ids])
                elapsed = (time.perf_counter() - start) * 1e3
                if i >= 2:
                    times[path].append(elapsed)
                outputs[path] = y
                pool.drop("r")
        cases.append(
            dict(
                **record,
                append_wall_ms=times,
                tv=tv(outputs["cold"], outputs["warm"]),
                top=[int(outputs[p].argmax()) for p in ("cold", "warm")],
            )
        )
    # The adapter change is only an identity test. No second adapter is loaded.
    first_target = 64
    return dict(
        document=DOCUMENT,
        original=original,
        cases=cases,
        score_target=first_target,
        score=reuse(original, original, 16, first_row=first_target - 1),
        adapter_changed=reuse(original, original, 16, same_identity=False),
        boundary={s: encode(s) for s in ("一个", "一个人")},
    )


def branches(net, encode, workspace):
    prefix = encode(BRANCH)
    children = {"B": "北京", "G": "广州"}
    ids = {k: encode(BRANCH + city + "的") for k, city in children.items()}
    assert len(prefix) == 31 and all(
        s[:-2] == prefix and len(s) == 33 and s[-1] == 9370 for s in ids.values()
    )
    store = Store(net, [3, 1, 5, 2, 0, 4, 6, 7])
    pool = store.pool
    # Compute and record independent histories, same input partitions as the fork.
    single = {}
    for name, token_ids in ids.items():
        pool.open(name)
        single[name] = [
            append(net, store, workspace, [name], [token_ids[:end]])
            for end in (31, 32, 33)
        ]
        pool.drop(name)

    records = []
    for order in ("BG", "GB"):
        pool.open("parent")
        append(net, store, workspace, ["parent"], [prefix])
        for k in order:
            pool.fork("parent", k)
        pool.drop("parent")
        store.copies.clear()
        latest = {}
        for k in order:
            latest[k] = append(net, store, workspace, [k], [ids[k][:32]])
            torch.testing.assert_close(latest[k], single[k][1], atol=0, rtol=0)
        pages = {k: pool.current(k).pages for k in order}
        assert len(store.copies) == 1 and store.copies[0][-1] == 15
        assert pages[order[0]][0] == pages[order[1]][0]
        assert pages[order[0]][1] != pages[order[1]][1]
        got = {}
        for k in order:
            # Simulate the stale last-writer value after both previous outputs exist.
            # Only replace the earlier writer's new slot, then restore the good value.
            other = order[-1]
            dst, src = pages[k][1], pages[other][1]
            tail = store.kv[:, dst, :, 15]
            saved = tail.clone()
            tail.copy_(store.kv[:, src, :, 15])
            pool.fork(k, "bad")
            bad = append(net, store, workspace, ["bad"], [ids[k]])
            pool.drop("bad")
            tail.copy_(saved)
            good = append(net, store, workspace, [k], [ids[k]])
            torch.testing.assert_close(good, single[k][2], atol=0, rtol=0)
            got[k] = dict(
                after_city=int(latest[k].argmax()),
                after_next=int(good.argmax()),
                bad_top=int(bad.argmax()),
                bad_tv=tv(bad, good),
            )
        assert got[order[0]]["bad_tv"] > 0 and got[order[-1]]["bad_tv"] == 0
        records.append(
            dict(order=order, copies=list(store.copies), pages=pages, results=got)
        )
        for k in order:
            pool.drop(k)
        assert len(pool.free()) == 8
    return dict(prompt=BRANCH, ids=ids, records=records)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x", encoding="utf-8") as out:
        net, _, info = load(args.folder)
        tok = AutoTokenizer.from_pretrained(args.folder, local_files_only=True)

        def encode(text):
            return tok.encode(text, add_special_tokens=False)

        workspace = torch.empty(128 * MIB, device="cuda", dtype=torch.uint8)
        print(json.dumps(info, ensure_ascii=False), file=out, flush=True)
        for case in (prefix, branches):
            r = case(net, encode, workspace)
            print(
                json.dumps(r, ensure_ascii=False, allow_nan=False), file=out, flush=True
            )
            print(case.__name__, "ok")


if __name__ == "__main__":
    main()
