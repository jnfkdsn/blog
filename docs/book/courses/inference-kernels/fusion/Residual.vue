<script setup>
import {computed,ref} from 'vue'
import '../gpu/panels.css'
const path=ref(1)
const modes=['分开计算','融合并保留','只交付归一化结果']
const blurb=['相加写 z，归一化重读 z。后面的加法也能读到 z。','归一化读取寄存器里的 z。现在仍需写出 z，供跨过 MLP 的支路使用。','MLP 的输入没有变化，最终的加法却少了 z。若不重算，这条路径无法完成本层。']
const cost=computed(()=>[5,4,3][path.value])
</script>
<template>
<figure class="ker"><div class="panel">
<div class="top">一个残差值的两次使用<span class="label">固定 r、x 和增益</span></div>
<div class="options"><button v-for="(label,i) of modes" @click="path=i" :aria-pressed="path===i">{{ label }}</button></div>
<div class="graph">
<b>z = r + x</b>
<div class="branches"><div><em>↓</em><span>{{path?'块内复用':'重读 z'}}</span><b>RMSNorm</b><em>↓ y</em><b>MLP</b><em>↓</em></div>
<div :class="{missing:path===2}"><em>↓</em><span>{{path===2?'没有写出':'写出 z'}}</span><div class="bridge"></div><em>{{path===2?'缺失':'↓ z'}}</em></div></div>
<b :class="{missing:path===2}">MLP(y) + z</b>
</div>
<div class="answer" aria-live="polite">归一化结束时累计 {{cost}}A + G。{{blurb[path]}}</div>
</div><figcaption>A 表示一份激活，G 表示一份增益。这里只计算交付给两条支路之前的最低读写量。下方的 MLP 和末次加法用于标出消费者。</figcaption></figure>
</template>
<style scoped>
.graph{display:grid;text-align:center;max-width:360px;margin:14px auto;font-size:14px}.graph b{display:block;background:var(--tile);padding:7px;border-radius:7px}
.branches{display:grid;grid-template-columns:1fr 1fr;gap:12px}.branches>div{display:flex;flex-direction:column}
.graph em{font-style:normal;font-size:16px}.branches span{font-size:13px;margin:0 0 5px}.bridge{width:1px;background:var(--ac);flex:1;margin:auto}
.graph .missing{background:var(--vp-c-danger-soft);color:var(--vp-c-danger-1)}.missing .bridge{background:none}
</style>
