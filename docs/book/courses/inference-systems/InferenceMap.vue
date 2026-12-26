<script setup>
import { ref } from 'vue'
import './recovery/trace.css'

const focus = ref(0)
const questions = ['下一轮要算什么', '哪些工作放得下', '交付结果是否合格']
const stages = [
  ['1–4','一次请求怎样执行',
    '根据已有 KV 和待输入的词元，构造下一次模型调用。',
    '把长短不同的请求合批，每行只能读取自己的历史。',
    '模型选出一个词元后，还要等到客户端收到它。'],
  ['5–20','多个请求如何共享一台机器',
    '根据到达、完成与抢占，决定本轮成员和各自的输入行。',
    '结合计算量、访存和空闲页，判断哪些请求能一起前进。',
    '总吞吐相同，首词延迟、输出停顿和租户等待仍可能不同。'],
  ['21–31','保存的状态能否继续使用',
    '从窗口、缓存与快照确定恢复点，找出要补算的历史。',
    '压缩能省下多少空间？设备还在读取的旧页何时才能复用？',
    '对齐同一前缀，区分近似计算、执行次序和状态损坏。'],
  ['32–51','生成策略如何影响成本与答案',
    '根据候选、通过的前缀和停止规则决定下一步验证什么。',
    '把验证行、临时页和截止时间一起纳入计算预算。',
    '分清生成概率、答案出现与选中，再检验不同任务是否按时完成。']
]
</script>

<template>
  <figure class="restore-fig map">
    <strong>沿一个问题读完四段课程</strong>
    <div class="opts" role="group" aria-label="切换贯穿全课的问题">
      <button v-for="(q,i) in questions" :key="i" :aria-pressed="focus===i" @click="focus=i">{{ q }}</button>
    </div>
    <div aria-live="polite">
      <div v-for="s in stages" :key="s[0]" class="stage">
        <span class="teal">{{ s[0] }} 章</span>
        <div><b>{{ s[1] }}</b><div>{{ s[focus+2] }}</div></div>
      </div>
    </div>
  </figure>
</template>

<style scoped>
.stage{position:relative;display:grid;grid-template-columns:5.2rem 1fr;gap:.8rem;padding:.5rem 0}
.stage span{text-align:center;border-radius:.42rem;align-self:start;padding:.17rem 0}
.stage b{color:var(--vp-c-text-1)}
.stage:not(:last-child)::after{content:"";position:absolute;border-left:2px solid var(--sea);left:2.6rem;top:2.5rem;bottom:-.15rem;opacity:.5}
@media(max-width:500px){.stage{grid-template-columns:4rem 1fr;gap:.5rem;font-size:.84rem}.stage:not(:last-child)::after{left:2rem}}
</style>
