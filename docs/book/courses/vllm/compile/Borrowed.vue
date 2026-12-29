<script setup>
import './compile.css'
import { ref, computed } from 'vue'
const i=ref(0)
const changed=computed(()=>i.value===2)
const state=['A 的单行解码刚刚完成。','D 的提示走分段路径，这次未覆盖 A 的输出。','D 的单行解码再次使用同一个 FULL 输出区。']
</script>

<template>
<figure class="ve vc" data-demo="Borrowed">
<div class="controls"><button v-for="(s,j) in ['第一次 FULL','中间的分段执行','第二次 FULL']" :key="s" :aria-pressed="i===j" @click="i=j">{{s}}</button></div>
<div class="box">
 {{state[i]}}
 <div class="grid" aria-live="polite"><div class="lane" :class="changed?'warn':'safe'">第一次返回的视图<span class="metric">{{changed?'D 的结果':'A 的结果'}}</span></div><div class="lane safe">第一次的独立副本<span class="metric">A 的结果</span></div></div>
 <div class="stack"><span v-if="changed" class="accent" style="flex:2044"/><span class="history" :style="{flex:changed?4:2048}"/></div>
 相差 {{changed?2044:0}} / 2048 项，最大绝对差 {{changed?'20.6875':'0'}}
</div>
<figcaption>两次取到的视图首地址相同。颜色比较第一份视图当前的内容和第一次返回时保存的副本。</figcaption>
</figure>
</template>
