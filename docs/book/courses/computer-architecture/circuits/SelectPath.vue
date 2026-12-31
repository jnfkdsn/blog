<script setup>
import {ref,computed} from 'vue'
import './circuit.css'
const words=['1000','0101','1110','0011'], n=ref(1), enable=ref(true)
const pick=computed(()=>n.value%2)
</script>
<template>
<div class="ckt">
 <div class="top">编号 s₁s₀ <label><input type="checkbox" v-model="enable"> 总写使能 E</label></div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <button v-for="i in [0,1,2,3]" :key="i" :aria-pressed="i===n" @click="n=i">{{i.toString(2).padStart(2,'0')}}</button>
 </div>
 <div class="small" style="margin:12px 0 4px">读通路 · 四个位置原有的内容</div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <div class="tile" v-for="(word,i) in words" :key="word" :class="{hot:i%2===pick}">{{word}}</div>
 </div>
 <div class="small" style="text-align:center">↓　每对选{{pick?'右':'左'}}边　↓</div>
 <div class="grid" style="grid-template-columns:1fr 1fr">
  <div v-for="i in [0,1]" :key="i" class="tile" :class="{hot:i===(n>>1)}">{{words[i*2+pick]}}</div>
 </div>
 <div class="small" style="text-align:center">↓　再选{{n>=2?'右':'左'}}半　↓</div>
 <div class="tile hot">Y = {{ words[n] }}</div>
 <div class="small" style="margin:12px 0 4px">写通路 · 各位置收到的写使能</div>
 <div class="grid" style="grid-template-columns:repeat(4,1fr)">
  <div class="tile" v-for="i in [0,1,2,3]" :key="i" :class="{hot:enable&&i===n}">w{{i}}={{Number(enable&&i===n)}}</div>
 </div>
 <div class="answer" aria-live="polite">从位置 {{n}} 读出 {{words[n]}}。{{enable?'只有位置 '+n+' 允许写入。':'没有位置允许写入。'}}图中未接写入数据。</div>
</div>
</template>
