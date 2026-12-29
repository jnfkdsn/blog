<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const n=ref(2)
const k=computed(()=>n.value===0?0:n.value===56?2:1)
const names=['首段','中间段','末段']
const sizes=['1,449,324','1,443,939','921,460']
const hashes=['05be7f19','7d580765','1eec12e1']
</script>

<template>
<figure class="ve vc" data-demo="Pieces">
<div class="dim">选择父图中一个普通段的编号</div>
<div class="segments"><button v-for="(_,j) in 29" :key="j" :class="{related:j*2!==n&&(k===1&&j>0&&j<28)}" :aria-pressed="j*2===n" @click="n=j*2">{{j*2}}</button></div>
<div class="box" aria-live="polite">
 <div class="code">submod_{{n}}_(1, 192) → {{hashes[k]}}…</div>
 <span class="metric">{{names[k]}} · {{sizes[k]}} 字节</span>
 <div>{{k===1?'27 处调用使用这一份程序。绿色标出其余 26 处。':'只有当前一个入口引用这份产物。'}}</div>
</div>
<figcaption>奇数段为单独处理的注意力。括号中的两个数给出本次编译支持的行数范围。</figcaption>
</figure>
</template>

<style scoped>
.segments{display:grid;grid-template-columns:repeat(auto-fit,minmax(38px,1fr));gap:5px;margin:8px 0}.segments button {min-height:33px;border:1px solid var(--edge);border-radius:6px}.segments .related{border-color:var(--teal);color:var(--teal)}.segments [aria-pressed=true]{background:var(--blue);color:var(--paper)}
</style>
