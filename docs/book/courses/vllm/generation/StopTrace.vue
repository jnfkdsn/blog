<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const pick=ref(1)
const cases=[
 {title:'上限 7',raw:'234',out:'234',why:'继续',base:20,flight:3},
 {title:'上限 2',raw:'234',out:'2',why:'length',base:17,flight:0},
 {title:'自由续写',raw:'230',out:'230',why:'继续',base:20,flight:3},
 {title:'遇 2 停止',raw:'230',out:'2',why:'stop',base:20,flight:3}]
const r=computed(()=>cases[pick.value])
const cut=computed(()=>3-r.value.out.length)
</script>

<template>
<figure class="ve vc gen" data-demo="StopTrace">
<div class="controls"><button v-for="(x,i) in cases" :key="i" :aria-pressed="pick===i" @click="pick=i">{{x.title}}</button></div>
<div aria-live="polite"><b>{{pick<2?'固定语法':'重复串，无语法'}} · 第二轮接受两个草稿</b>
<div class="trace"><span v-for="(x,i) in r.raw" :key="i" :class="['slot',i<r.out.length?'ok':'cut']">{{x}} · {{i<r.out.length?'交付':'截断'}}</span></div>
<div class="flow"><div class="lane">第三轮{{r.flight?'已提交':'没有 A'}}　{{r.why}}</div>
<div class="lane safe">可发布长度　{{r.base}} − {{cut}} − {{r.flight}} = {{r.base-cut-r.flight}}</div>
<div class="box" v-if="pick===3">第三轮的 123 迟到，全部忽略。</div></div>
</div>
<figcaption>算式从主机预订长度中减去截断数量和仍在途的输入数。两组中的停止都发生在第二轮的第一项。</figcaption>
</figure>
</template>
