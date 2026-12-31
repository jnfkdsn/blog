<script setup>
import "./context.css"
import { ref, computed } from "vue"
const step=ref(0)
const old=[[24,26],[25]]
function after(r){return step.value>1-r?[...old[r],28-r]:old[r]}
const cost=computed(()=>[0,1,3][step.value])
</script>

<template>
  <figure class="di cp" data-demo="BranchPage">
    <div class="choose"><button v-for="(s,i) in ['共享 27 项','A 写 27','A 再写 28']" :key="s" :aria-pressed="i===step" @click="step=i">{{s}}</button></div>
    <div class="pair"><div v-for="r in [0,1]" :key="r"><b>进程 {{r}} · 尾页</b>
    <div class="legend">公共页，B 继续读取</div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)"><span v-for="k in [0,1,2,3]" :key="k" :class="{blue:k<old[r].length}">{{old[r][k]??'·'}}</span></div>
    <div class="legend">A {{step>1-r?'专用页':'引用公共页'}}</div>
    <div class="matrix" style="grid-template-columns:repeat(4,1fr)"><span v-for="k in [0,1,2,3]" :key="k" :class="k<old[r].length?'blue':k<after(r).length?'orange':''">{{after(r)[k]??'·'}}</span></div>
    </div></div>
    <div class="readout" aria-live="polite">{{step?'A 的两个进程共复制 '+cost+' 项旧内容。':'两个分支仍然共用尾页。'}}</div>
    <figcaption>只数有效项。两行若都引用同一公共页，物理上只有一份。点号代表尚未写入。</figcaption>
  </figure>
</template>
