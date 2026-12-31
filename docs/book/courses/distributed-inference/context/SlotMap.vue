<script setup>
import "./context.css"
import { ref, computed } from "vue"
import run from "../../../../../examples/distributed-inference/context/results/qwen.json"
const i=ref(0)
const t=computed(()=>27+i.value)
const rec=computed(()=>run.writes.find(r=>r[0]===t.value))
const table=computed(()=>[[2,0,3,1],[1,3,0,2]][rec.value[1]])
</script>

<template>
  <figure class="di cp" data-demo="SlotMap">
    <div class="choose"><button v-for="(s,j) in ['位置 27','位置 28','位置 29']" :key="s" :aria-pressed="j===i" @click="i=j">{{s}}</button></div>
    <div class="path"><span>进程 {{rec[1]}}</span>→<span>本地 {{Math.floor(t/2)}}</span>→<span>逻辑页 3</span></div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)">
    <span v-for="p in 4" :key="p">逻辑 {{p-1}}</span>
    <span v-for="(k,j) in table" :key="'p'+j" :class="{blue:j===3}">物理 {{k}}</span>
    </div>
    <div class="legend">物理页 {{rec[2]}} 的 4 个槽，按池内编号</div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)">
    <span v-for="j in [0,1,2,3]" :key="j" :class="{orange:j===rec[3]}">{{rec[2]*4+j}}</span>
    </div>
    <div class="readout" aria-live="polite">进程 {{rec[1]}} 的物理页 {{rec[2]}}，偏移 {{rec[3]}}，写入槽 {{4*rec[2]+rec[3]}}。</div>
    <figcaption>根据 28 层 Qwen3 实验的实际追加记录。图中各层使用相同的页表，各有自己的存储空间。</figcaption>
  </figure>
</template>
