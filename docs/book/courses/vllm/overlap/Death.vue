<script setup>
import './overlap.css'
import {ref} from 'vue'
const n=ref(1)
const rows=[
 ['两条请求提交','10–14','登记了 faultA 和 faultB。','8–11','两条请求的第二批进入 Worker，第一批仍在队列。','按两端内部编号匹配，不能拿事件号比较早晚。'],
 ['局部异常','14','两位调用者都已订阅。','12–13','第二批抛出异常，核心开始发送终止通知。','注入前检查了前端就绪标记。没有给第一批伪造正常输出。'],
 ['错误传播','15–18','收到终止帧，两个生成任务抛出 EngineDeadError。','13–14','发送通知并等待发送线程结束。','发送先于接收。两端后续清理的相对次序不能凭行号推断。'],
 ['新请求被拒绝','19–21','later 在前端失败，旧核心进程仍存活。','无新增请求','进程已不可用，即使系统中还看得到它。','前端没有 later 的发送记录。'],
 ['等待退出','22–24','join 后不再存活，退出码 1。关闭时还可查到两条登记。','15–16','核心进入并返回 shutdown。','核心侧的关闭记录和前端观察到进程退出，是两项证据。']
]
</script>

<template>
<figure class="ve" data-demo="Death">
<div class="controls"><button v-for="(r,i) in rows" :key="i" :aria-pressed="i===n" @click="n=i">{{r[0]}}</button></div>
<div aria-live="polite">
<div class="split path">
<div class="box"><b class="head focus">前端 · {{rows[n][1]}}</b>{{rows[n][2]}}</div>
<div class="box"><b class="head label">核心 · {{rows[n][3]}}</b>{{rows[n][4]}}</div>
</div>
<div class="note hint">{{rows[n][5]}}</div>
</div>
<figcaption>前端与核心各自从事件 0 开始编号。按钮按因果关系选取观察片段，两栏不表示在同一时刻拍下的快照。</figcaption>
</figure>
</template>
