<script setup>
import "./context.css"
import { computed, ref } from "vue"

const steps = ref(3)
const length = computed(() => 27 + steps.value)
const ranks = computed(() => [0, 1].map(r => ({
  rank: r,
  heads: length.value * 4,
  positions: Math.floor((length.value + 1 - r) / 2) * 8,
  once: [52, 56][r] * 28672,
  recurring: (steps.value * (4096 + 4128) + Math.floor((steps.value + 1 - r) / 2) * 4096) * 28
})))
const number = n => n.toLocaleString("en-US")
const total = computed(() => ranks.value.reduce((s, r) => s + r.once + r.recurring, 0))
</script>

<template>
  <figure class="di cp" data-demo="MoveCost">
    <div class="choose move-stage">
      <button v-for="n in [0, 1, 2, 3]" :key="n" :aria-pressed="steps === n"
        @click="steps = n">{{ n ? '走 ' + n + ' 步' : '刚迁完' }}</button>
    </div>
    <div class="legend">历史长度 {{ length }} · 满格为 128 个单位</div>
    <div class="wide">
      <div v-for="r in ranks" :key="r.rank" class="rank">
        <strong>秩 {{ r.rank }}</strong>
        <div>按头 {{ r.heads }}</div>
        <div class="bar"><i :style="{width: r.heads / 128 * 100 + '%'}" /></div>
        <div>按位置 {{ r.positions }}</div>
        <div class="bar"><i class="extra" :style="{width: r.positions / 128 * 100 + '%'}" /></div>
      </div>
    </div>
    <div class="legend">改用按位置分片，多向对端发送多少字节</div>
    <div class="wide">
      <div v-for="r in ranks" :key="r.rank" class="rank">
        <strong>秩 {{ r.rank }} → {{ 1 - r.rank }}</strong>
        <div>一次迁移</div>
        <b>{{ number(r.once) }}</b>
        <div>后续累计</div>
        <b class="hot">{{ number(r.recurring) }}</b>
      </div>
    </div>
    <div class="readout" aria-live="polite">
      有效 KV 均为 {{ length * 8 }} 个单位。<br>
      全组累计多发 <strong>{{ number(total) }} B</strong>。
    </div>
    <figcaption>每个单位计一个位置、一个 KV 头的全部层。按位置的页池每秩留出 128 个单位，按头的连续张量按实际长度增长。下排统计两个方向各自发出的载荷，未再累加接收量。</figcaption>
  </figure>
</template>

<style scoped>
.di .move-stage {display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
@container (max-width:370px) { .di .move-stage {grid-template-columns:1fr 1fr} }
.rank { min-width:0; padding:8px 3px; border:1px solid var(--line); border-radius:7px; font-variant-numeric:tabular-nums }
.rank .bar { margin:4px 5px 8px }
@container (max-width:345px) { .rank {font-size:13px} }
</style>
