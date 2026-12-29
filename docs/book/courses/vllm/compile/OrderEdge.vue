<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const locked=ref(true)
const first=ref(false)
const stale=computed(()=>first.value&&!locked.value)
const order=computed(()=>stale.value ? ['读槽 48','写槽 48']:['写槽 48','读槽 48'])
</script>

<template>
<figure class="ve vc" data-demo="OrderEdge">
<div class="controls">
 <button :aria-pressed="locked" @click="locked=!locked">{{locked?'去掉返回值依赖':'恢复返回值依赖'}}</button>
 <button :aria-pressed="first" @click="first=!first">优先尝试读</button>
</div>
<div class="box">
 <div class="dim">仅考虑可见的数据依赖 · 旧值 2，新值 8</div>
 <div class="tags"><span class="chip">K、V 已就绪</span><span class="chip mark">{{locked?'写入 → dep → 注意力':'两个调用都能取到 K、V'}}</span></div>
 <div class="grid" aria-live="polite">
 <div class="lane" v-for="(s,j) in order" :key="s"><strong>{{j+1}}　{{s}}</strong>
 <span class="metric">{{s[0]==='写'?'更新为 8':stale?'读到 2':'读到 8'}}</span></div></div>
 <div class="lane" :class="stale?'warn':'safe'">{{stale?'写后读关系被破坏。最后检查槽内的值仍是 8。':first?'读还在等待更新的返回值，只能先写。':locked?'写入完成后再读新值。':'本次顺序恰好满足要求，换一种合法拓扑序再看。'}}</div>
</div>
<figcaption>用只读一个位置的注意力演示依赖。图中故意省去其他排序约束，没有改动引擎。</figcaption>
</figure>
</template>
