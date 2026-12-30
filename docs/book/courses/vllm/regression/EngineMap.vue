<script setup>
import {computed, ref} from 'vue'
import './regression.css'

const paths = [
  {
    title:'普通生成', focus:['front','plan','runner','sample','commit'],
    line:'请求 A 的下一项从哪里来',
    steps:['前端登记本次请求', '调度器安排提示末行', 'Runner 选择最后一个位置的分数', '采样结果交回核心'],
    outcome:'请求仍活动时，选出的编号既可以交给前端，也可以成为下一批输入。两条路径各有进度。'
  },
  {
    title:'图分派', focus:['plan','runner','compute','sample'],
    line:'为什么有三种行数',
    steps:['计划给 A、B 共 33 行', 'Runner 建立两条请求的行映射', '主干按 64 行分段图重放', '只取两个位置做词表投影'],
    outcome:'改变图规格会改变主干工作量和可能的数值误差。它不应把填充行变成真实请求的历史。'
  },
  {
    title:'草稿被拒', focus:['runner','sample','draft','commit'],
    line:'A 的 504 被拒绝之后',
    steps:['Runner 在槽 2 找到 A', '验证器用 A 的两套分数改选 7468', '草稿模型补入 7468', '目标模型下一批从位置 12 读入'],
    outcome:'B 从第一条换到第二条。即使两条都只前进一项，错用批内行号仍会改变采样结果。'
  },
  {
    title:'前缀复用', focus:['cache','plan','compute','commit'],
    line:'一张写满的页何时可供别人读取',
    steps:['后端已写入一整页', '调度器确认实际进度', '缓存管理器给可发布的完整块建立索引', '后继请求查找该前缀'],
    outcome:'同一条 17 项探测提示，先前确认到 17 项时命中 16 项，截止到 15 项时命中零项。'
  },
  {
    title:'断流重试', focus:['front','queue','commit','cache'],
    line:'同名的重试能接收旧结果吗',
    steps:['前端关闭旧订阅', '核心按旧内部编号撤销', '新请求进入队列', '旧批迟到的结果没有接收者'],
    outcome:'要按批中的内部身份核对每次交付。页归还、设备执行结束和订阅关闭也可能发生在不同时间。'
  },
]
const cursor=ref(0)
const route=computed(()=>paths[cursor.value])
const on = node => route.value.focus.includes(node)
</script>

<template>
<figure class="ve vc gen rgx eng" data-demo="EngineMap">
  <div class="controls"><button v-for="(p,i) in paths" :key="p.title" :aria-pressed="cursor===i" @click="cursor=i">{{p.title}}</button></div>
  <div class="arch">
    <section class="area" :class="{focus:on('front')}">
      <div class="unit">前端 · 离线 LLMEngine 或在线 AsyncLLM</div>
      <div class="directions"><span>提交、取消 ↓</span><span>↑ 订阅与流式返回</span></div>
    </section>
    <div class="bridge">EngineCoreClient · 直接调用或消息传输</div>
    <section class="area">
      <div class="unit">EngineCore · 请求进度与资源</div>
      <div class="level">
        <div :class="{focus:on('plan')}"><b>Scheduler</b>预算与调度</div>
        <div :class="{focus:on('cache')}"><b>KVCacheManager</b>块表与前缀索引</div>
        <div :class="{focus:on('commit')}"><b>调度器确认</b>停止与可交付输出</div>
      </div>
      <div class="queue" :class="{focus:on('queue')}">异步时，下一批可先提交，上一批仍待确认</div>
    </section>
    <div class="bridge"><span>↓ 调度决定</span> <span>Executor → Worker</span> <span>执行反馈 ↑</span></div>
    <section class="area">
      <div class="unit" :class="{focus:on('runner')}">GPU Model Runner V2 · 状态槽与批内映射</div>
      <div class="level">
        <div :class="{focus:on('compute')}"><b>模型前向</b>即时或编译执行<br>图分派与 KV 读写</div>
        <div :class="{focus:on('sample')}"><b>预测与采样</b>取行与词表投影<br>可选语法和验证</div>
        <div :class="{focus:on('draft')}"><b>下一轮输入</b>更新已计算位置<br>可选起草与缓存</div>
      </div>
    </section>
  </div>
  <div class="readout" aria-live="polite">
    <strong>{{ route.line }}</strong>
    <div>{{route.steps.join(' → ')}}</div>
    <div class="outcome">{{route.outcome}}</div>
  </div>
  <figcaption>单卡引擎的职责与数据流。选择一条路径，高亮相关组件。各例分别取自不同实验。图中的上下层次不表示进程数，编译与图捕获也无需逐批重做。</figcaption>
</figure>
</template>

<style scoped>
.eng .arch {text-align:center;line-height:1.55}
.eng .area {background:var(--panel);border:1px solid var(--edge);border-radius:10px;padding:10px}
.eng .area .unit {margin:0;padding:4px;font-size:14px;font-weight:600;line-height:1.55;letter-spacing:normal;border-radius:6px;color:var(--ink)}
.eng .directions {display:flex;justify-content:space-around;flex-wrap:wrap;gap:4px 12px}
.eng .bridge {padding:6px 0;color:var(--blue);font-size:13px}
.eng .bridge span {display:inline-block;margin:0 4px}
.eng .level {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin-top:7px}
.eng .level div,.eng .queue {border-radius:7px;padding:7px 4px;background:var(--paper);font-size:13px}
.eng b {display:block;color:var(--ink)}
.eng .queue {margin-top:7px}
.eng .arch .focus {color:var(--teal);background:color-mix(in srgb,var(--teal) 8%,var(--paper));box-shadow:inset 0 0 0 1.35px var(--teal)}
.eng .focus b,.eng .focus .unit,.eng .readout strong {color:var(--teal)}
.eng .outcome {padding-top:5px}
@media (max-width:630px) {
  .eng .area {padding:7px}
  .eng .level {grid-template-columns:1fr;gap:4px}
  .eng .level div {display:flex;align-items:center;justify-content:space-between;text-align:right;gap:6px;padding:5px 8px}
  .eng .level b {text-align:left;white-space:nowrap}
}
@media (max-width:374px) {
  .eng .level div {display:block;text-align:center}
  .eng .level b {text-align:center}
  .eng .bridge span:nth-child(2) {display:block}
}
</style>
