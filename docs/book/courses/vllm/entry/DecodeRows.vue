<script setup>
import { ref } from 'vue'
import './entry.css'
const step = ref(0)
const order = [16, 17]
const ids = [785,1156,2421,2849,315,279,2003,525,7014,11,7589,11,7920,11,7794,11,6602,11]
</script>

<template>
  <figure class="ve" aria-label="两次模型调用的输入行、已缓存历史和刚生成的词元">
    <div class="controls">
      <button v-for="(n,i) in order" :key="n" type="button" :aria-pressed="step===i" @click="step=i">第 {{ i+1 }} 次前向</button>
    </div>
    <div class="dim">每格一个位置，上方是位置，下方是词元编号</div>
    <div class="cells">
      <div v-for="(id,i) in ids" :key="i" :class="[i===order[step] ? 'pending extra': i>order[step] ? 'future' : step && i<16 ? 'old label' : 'tint']">
        <small>{{ i }}</small><span class="mono">{{ i>order[step] ? '·' : id }}</span>
      </div>
    </div>
    <div class="pair" aria-live="polite">
      <div class="box"><b class="label">复用 {{ step?16:0 }} 项</b><br><b class="focus">本次输入 {{ step?1:16 }} 项</b><br>取本批第 {{ step?0:15 }} 行预测</div>
      <div class="box"><b class="extra">选出 {{ ids[order[step]] }}</b><br>已知 {{ order[step]+1 }} 项<br>已算 K/V 共 {{ order[step] }} 项</div>
    </div>
    <figcaption>{{ step?'刚生成的逗号位于 17。本次在这里停止，没有把这个逗号送回模型。':'虚线框中的 6602 已被选出，下一次前向才会为它计算键和值。' }}</figcaption>
  </figure>
</template>

<style scoped>
.cells { display:grid; grid-template-columns:repeat(9,minmax(0,1fr)); gap:4px; margin:8px 0 14px; }
.cells div { display:grid; text-align:center; padding:4px 0; border-radius:6px; border:1px solid transparent; }
.cells small { color:var(--muted); }
.cells .old { background:color-mix(in srgb,var(--teal) 10%,transparent); }
.cells .pending { border:1px dashed currentColor; }
.cells .future { color:var(--muted); }
@media(max-width:640px) { .cells { grid-template-columns:repeat(6,minmax(0,1fr)); } .cells .mono {font-size:12px;} }
@media(max-width:350px) { .cells {grid-template-columns:repeat(3,minmax(0,1fr));} }
</style>
