<script setup>
import './generation.css'
import { ref, computed } from 'vue'
const pick=ref(0)
const target=[4,6,6],keep=[4,4,4]
const extra=computed(()=>pick.value?[1,1.5,1.5]:[0,2,2])
</script>

<template>
<figure class="ve vc gen" data-demo="MassTable">
<div class="controls"><button :aria-pressed="pick===0" @click="pick=0">按缺口补足</button><button :aria-pressed="pick===1" @click="pick=1">按目标重抽</button></div>
<div aria-live="polite">
<div class="flow"><div v-for="(x,j) in extra" :key="j" :class="['lane',pick?'warn':'safe']">
<b>{{'ABC'[j]}}</b>　目标 {{target[j]}}/16　实际 {{keep[j]+x}}/16
<div class="stack"><span style="background:var(--teal)" :style="{width:keep[j]*12.5+'%'}"/><span :style="{width:x*12.5+'%',background:pick?'var(--warm)':'var(--blue)'}"/></div>
</div></div>
<div class="box">{{pick?'A 的概率多出 1/16。B 和 C 各少 1/32。':'A 已足额。B 和 C 各补 2/16。'}}</div></div>
<figcaption>每条按同一尺度绘制，满宽表示 8/16。左段是直接接受的概率，右段来自拒绝后的重采样。</figcaption>
</figure>
</template>
