<script setup>
import '../schedule/schedule.css'
import {ref,computed} from 'vue'
const k=ref(1)
const m=computed(()=>k.value+1)
</script>

<template>
<figure class="ve" data-demo="Take">
<div class="controls"><button v-for="n in [0,1,2,3]" :key="n" @click="k=n" :aria-pressed="k===n">{{n}} 项草稿</button></div>
<div aria-live="polite">
<div class="subtitle"><b>D 验证后接 T 的 4 行提示</b><span>输入偏移 [0, {{m}}, {{m+4}}]</span></div>
<div class="tiles" style="grid-template-columns:repeat(4,1fr)"><span v-for="j in m+4" :key="j" :class="{used:j<=m||j===m+4}">{{j-1}} · {{j===1?'x':j<=m?'d'+(j-1):'T'+(j-m)}}</span></div>
<div class="box"><b>预测偏移 [0, {{m}}, {{m+1}}]</b>
<div v-for="i in m+1" :key="i" class="line">输入行 {{i<=m?i-1:m+3}} → 分数行 {{i-1}} · 槽 {{i<=m?3:1}}<br/><span class="label">{{i<=k?'给草稿 d'+i+' 计分':i===m?'D 的下一项预测':'T 的提示末行预测'}}</span></div></div></div>
<figcaption>推演一条线性草稿。绿色表示需要投影的输入行。T 的前三行只参与模型主干。此处尚未决定 D 接受几项。</figcaption>
</figure>
</template>
