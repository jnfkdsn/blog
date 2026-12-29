<script setup>
import './hybrid.css'
import { ref, computed } from 'vue'
const at=ref(20)
const start=computed(()=>Math.max(0,at.value-5))
</script>

<template>
<figure class="ve hy" data-demo="Histories">
<div class="controls"><button v-for="i in [20,19,12]" :key="i" :aria-pressed="i===at" @click="at=i">从 {{i}} 继续</button></div>
<div aria-live="polite">
<div class="hy-row"><strong>全注意力 · 已存 20 行</strong><span class="label">可用前 {{at}} 行</span></div>
<div class="hy-grid hy-twenty"><b v-for="i in 20" :key="i" :class="{'hy-ok':i<=at}">{{i-1}}</b></div>
<div class="hy-row"><strong>滑窗 · 只留 15–19</strong><span>需要 {{start}}–{{at-1}}</span></div>
<div class="hy-grid hy-twenty"><b v-for="i in 20" :key="i" :class="{'hy-ok':i>15,'hy-active':i>start && i<=at,'hy-lost':i>start && i<=at && i<=15}">{{i-1}}</b></div>
<div :class="['hy-note',start<15?'warn':'ok']">{{start<15?'缺少位置 '+start+(at===12?'–11':''):'五行旧 KV 齐全'}}</div>
<div class="hy-row"><strong>递推 · 两个快照</strong><span>{{at===19?'没有长度 19 的状态':'可读长度 '+at+' 的状态'}}</span></div>
<div class="hy-grid"><b v-for="t in [12,20]" :key="t" :class="{'hy-active':t===at,'hy-ok':true}">长度 {{t}}</b></div>
</div>
<figcaption>上两排的数字是词元位置，蓝框圈出所需窗口，橙色标出缺失。底下按处理过的长度标记快照。三种表示分别判断。</figcaption>
</figure>
</template>
