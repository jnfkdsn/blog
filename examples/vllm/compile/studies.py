"""Independent comparisons. The published summaries need only the standard library."""

CASES = {
    "reuse": ("cold", "warm"),
    "fusion": ("on", "heads"),
    "padding": ("cold", "wide"),
    "history": ("copy", "foreign"),
    "cross": ("on", "heads", "cross-on", "cross-heads"),
}


def successor(tag, step, num):
    # The emitted token comes from the engine. argmax is an offline reduction.
    hit, answer, done = step["answers"]["append"]
    assert hit == 16 and done and len(answer) == 1
    assert step["ids"] == [6602] and step["pos"] == [16]
    within = num["within"]
    for first, group in zip(within["top"], within["joint_max"], strict=True):
        assert group and group == sorted(set(group)) and first == group[0]
    assert step["top"] == [within["top"][1]]
    winners = within["joint_max"][1]
    values = num["next_scores"]
    assert answer[0] in winners  # greedy, no logits processors in this experiment
    (a, first), (b, second) = num["next_top2"]
    assert a == winners[0] and a != b and first >= second
    assert set(values) == {"11", "220", "323"}
    assert all(v <= (first if int(k) in winners else second) for k, v in values.items())
    assert (first == second) == (len(winners) > 1)
    if len(winners) > 1:
        assert b == winners[1]
    for k, v in ((a, first), (b, second)):
        if str(k) in values:
            assert values[str(k)] == v
    assert set(winners).intersection(map(int, values)) == {
        int(k) for k, v in values.items() if v == first
    }
    print(
        tag,
        "引擎返回",
        answer[0],
        "最高分集合",
        winners,
        "三列分数",
        values,
        "前两名间隔",
        first - second,
    )
    print("  对照本次原解码", within)
    return winners, values


def check_history(tag, steps):
    # The intervention changes the payload at A's address, never the lookup.
    pair, original, step = (steps[k] for k in ("pair0", "pair1", "next0"))
    assert all(original[k] == step[k] for k in ("ids", "pos", "starts", "take"))
    assert pair["pages"][0][0] == original["pages"][0][0] == step["pages"][0][0]
    assert pair["pages"][0][0] != pair["pages"][1][0]
    if tag in ("copy", "foreign"):
        source = 0 if tag == "copy" else 1
        assert step["injected"] == pair["pages"][source][0]


def compare(case, runs, nums):
    tags = CASES[case]
    assert set(runs) == set(tags)
    steps = {t: {s["name"]: s for s in r["steps"]} for t, r in runs.items()}
    base = runs[tags[0]]
    for t in tags:
        r = runs[t]
        assert r["mode"] == t and r["vllm"] == "0.36.0"
        assert all(r[k] == base[k] for k in ("device", "torch", "cuda"))
        for key in ("pair0", "next0"):
            assert all(
                steps[t][key][k] == steps[tags[0]][key][k]
                for k in ("ids", "pos", "starts", "take")
            )
        assert steps[t]["next0"]["ids"] == [6602] and steps[t]["next0"]["pos"] == [16]
        prompt = steps[t]["pair0"]
        assert prompt["starts"] == [0, 16, 33] and prompt["take"] == [15, 32]
        if case != "padding":
            assert r["requested"] == base["requested"]
        print(
            t,
            "首批规格",
            prompt["desc"][:2],
            "重放",
            prompt["replays"],
            "B 的 12095、26081 两列",
            nums[t]["B"],
            "B 的输出",
            prompt["answers"]["B"][1],
        )
    if case == "reuse":
        for t in tags:
            c = runs[t]["counters"]
            print(
                t,
                "编译、保存子产物、装载子产物、装载 AOT、捕获",
                c["num_inductor_compiles"],
                c["num_compiled_artifacts_saved"],
                c["num_compiled_artifacts_loaded"],
                c["num_aot_artifacts_loaded"],
                c["num_cudagraph_captured"],
            )
        print(
            "重启命中 AOT",
            runs["warm"]["counters"]["num_aot_artifacts_loaded"] > 0,
            "两行相对 cold",
            nums["warm"]["pair0"],
        )
    elif case == "fusion":
        for t in tags:
            assert runs[t]["requested"]["pass_config"]["enable_qk_norm_rope_fusion"]
            print(t, "每次 Pass 的匹配数", runs[t]["passes"])
        print("两组各用自己的历史，后继差异", nums["on/heads"])
        print("匹配次数只描述编译过程。设备调用数另看 trace-on、trace-heads。")
    elif case == "padding":
        field = "prefill_cudagraph_capture_token_sizes"
        config = dict(base["requested"])
        config[field] = [n for n in config[field] if n != 64]
        assert config == runs["wide"]["requested"]
        print("wide 首批 A、B 相对 cold", nums["wide"]["pair0"])
    elif case == "history":
        for t in tags:
            check_history(t, steps[t])
            step = steps[t]["next0"]
            before, after = nums[t]["page_hash"]
            if t == "copy":
                assert before == after
            print(t, "A 的前缀页内容保持不变", before == after)
            successor(t, step, nums[t])
    elif case == "cross":
        for now in ("on", "heads"):
            for history in ("on", "heads"):
                t = now if now == history else "cross-" + now
                if now != history:
                    assert steps[t]["next0"]["injected"] == history
                assert nums[t]["page_hash"][1] == nums[history]["page_hash"][0]
                print(
                    t,
                    "当前计算",
                    now,
                    "前缀来源",
                    history,
                    "返回",
                    steps[t]["next0"]["answers"]["append"][1],
                )
        for question, pairs in (
            ("固定当前计算，换历史", ("on/cross-on", "cross-heads/heads")),
            ("固定历史，换当前计算", ("on/cross-heads", "cross-on/heads")),
        ):
            for key in pairs:
                print(question, key, nums[key])
