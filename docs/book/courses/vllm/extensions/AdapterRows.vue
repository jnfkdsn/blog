<script setup>
import './extensions.css'
import { ref, computed } from 'vue'
const second=ref(false), stale=ref(false)
const step=computed(()=>second.value?[[3,11,1],[1,0,1],[2,22,1]]:[[1,0,7],[2,22,17],[3,11,33]])
const pick=computed(()=>second.value&&stale.value?[0,22,11]:step.value.map(s=>s[1]))
const which=id=>id===0?'跳过':'槽 '+[22,11].indexOf(id)
</script>

<template>
<figure class="ve vc gen ext" data-demo="AdapterRows">
<div class="controls"><button :aria-pressed="!second" @click="second=false">提示 57 行</button><button :aria-pressed="second" @click="second=true">解码 3 行</button><button :disabled="!second" :aria-pressed="second&&stale" @click="stale=!stale">错用上一轮映射</button></div>
<b>设备权重槽 0 → 22　槽 1 → 11</b>
<div class="coords" style="--columns:3"><span v-for="s in step" :key="s[0]">请求槽 {{s[0]}}<br>应选 {{s[1]}}</span></div>
<div class="coords" style="--columns:3"><b v-for="(s,k) in step" :key="s[0]" :class="pick[k]===s[1]?'live':'off'">{{pick[k]}} · {{which(pick[k])}}</b></div>
每种选择覆盖的主干行数
<div class="strip"><i v-for="(s,k) in step" :key="s[0]" :class="pick[k]!==s[1]?'err':s[1]===0?'idle':s[1]===22?'alt':''" :style="{flex:s[2]}">{{s[2]}}</i></div>
<div class="detail" aria-live="polite">输出头映射 [{{pick.join(', ')}}]<br>{{second&&stale?'三行全部配错':'与本轮请求相符'}}</div>
<figcaption>取即时执行记录 length。解码时可以模拟沿用前一轮的三项输出映射。</figcaption>
</figure>
</template>
