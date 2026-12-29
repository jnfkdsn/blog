<script setup>
import './overlap.css'
import {computed,ref} from 'vue'
const k=ref(1), old=ref(false)
const ids=[24,55,23,56], word='9X8Y'
const pos=computed(()=>k.value-(old.value?1:0))
</script>

<template>
<figure class="ve" data-demo="DelayedMask">
<div class="controls"><button v-for="i in [1,2,3]" :key="i" :aria-pressed="k===i" @click="k=i">决定 {{6+i}}</button></div>
<div class="box">前向消费 {{word[k-1]}} · 输入编号 {{ids[k-1]}}</div>
<div class="controls note"><button :aria-pressed="!old" @click="old=false">等前批确认</button><button :aria-pressed="old" @click="old=true">试用旧掩码</button></div>
<div aria-live="polite">
<div class="rack"><span>已接受</span><span class="cell">{{word.slice(0,pos)||'空'}}</span><span>→ 允许</span>
<span class="cell" :class="old?'past':'active'">{{word[pos]}} · {{ids[pos]}}</span></div>
<div class="hint"><b>{{word.slice(0,k)+word[pos]}}</b>　{{old?'按旧状态会重复上一个字符，排除本次所需的 '+word[k]:'满足 9X8Y 的前缀约束'}}</div>
</div>
<figcaption>各行掩码来自 alternate 中记录的真实允许编号。切换到旧掩码是把实测掩码挪用到下一行的推演，实际引擎没有返回这个错误前缀。</figcaption>
</figure>
</template>
