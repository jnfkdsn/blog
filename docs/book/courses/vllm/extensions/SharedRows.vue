<script setup>
import { computed, ref } from 'vue'
import './extensions.css'
const steps = [
  [['C', 11, 1, 2, 334], ['B', 22, 7, 1, 501], ['A', 22, 13, 1, 72852]],
  [['C', 11, 1, 3, 16141], ['A', 22, 1, 2, 37166], ['B', 22, 1, 2, 1616]],
  [['C', 11, 1, 4, 1019], ['A', 22, 1, 3, 271]]
]
const step = ref(0), stale = ref(false)
const batch = computed(() => steps[step.value])
const owners = computed(() => (step.value === 1 && stale.value ? steps[0] : batch.value).map(x=>x[0]))
</script>
<template>
<figure class="ve vc gen ext" data-demo="SharedRows">
<div class="controls">
<button v-for="(s,i) in ['A、B 加入','三条都解码','B 已结束']" :key="s" :aria-pressed="i===step" @click="step=i;stale=false">{{s}}</button>
</div>
<b>适配器序列 [{{batch.map(x=>x[1]).join(', ')}}]</b>
<div class="coords" :style="{'--columns':batch.length}">
<span v-for="x in batch" :key="x[0]">{{x[0]}} · {{x[2]}} 行<br>预测第 {{x[3]}} 项</span>
<b v-for="(x,i) in batch" :key="'out'+i" :class="x[0]===owners[i]?'live':'off'">{{x[4]}}<br>送给 {{owners[i]}}</b>
</div>
<div class="controls"><button :aria-pressed="stale" @click="step=1;stale=!stale">解码时沿用上轮行序</button></div>
<div class="detail" aria-live="polite">{{stale?'A 收到 B 的 1616，B 收到 A 的 37166。两个适配器编号都是 22。':['C 已生成一项，B 比 A 少算 6 个位置。','A 和 B 对调了行。B 在这一轮完成。','剩下的两条请求各自再生成一项。'][step]}}</div>
<figcaption>选取同一条执行记录的三轮。错发是根据记录构造的对照。</figcaption>
</figure>
</template>
