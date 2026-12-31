<script setup>
import {computed,ref} from 'vue'
import '../circuits/circuit.css'
const word=ref(5)
const groups=[['矩阵行',5],['缓存行',4],['一次突发',2],['DRAM 行',8]]
const base=computed(()=>4*Math.floor(word.value/4))
const hex=a=>'0x'+(8192+4*a).toString(16)
</script>
<template>
<figure class="ckt ranges">
  <div class="top"><span>同一段 64 B 空间</span><b>{{hex(word)}}</b></div>
  <div class="bar"><label>字节偏移 {{4*word}}<input type="range" min="0" max="15" v-model.number="word"></label></div>
  <div class="tape ruler"><span v-for="i in [0,16,32,48]" :key="i">{{i}}</span></div>
  <div v-for="[name,n] in groups" :key="name" class="tape">
    <b>{{name}} · {{4*n}} B</b>
    <div class="blocks">
      <i v-for="i in 16" :key="i" :class="{edge:(i-1)%n===0,inside:Math.floor((i-1)/n)===Math.floor(word/n),here:i-1===word}"></i>
    </div>
  </div>
  <div class="answer" aria-live="polite">深色为选中的 4 B，浅色为同一单位内的其他字。缓存需要字节 {{4*base}}–{{4*base+15}}，可由偏移 {{4*base}} 与 {{4*base+8}} 起的两次突发传回。</div>
</figure>
</template>
<style scoped>
.tape{font-size:12px;margin-top:5px}
.blocks,.ruler{display:grid;grid-template-columns:repeat(16,1fr)}
.ruler span{grid-column:span 4;border-left:1px solid var(--mute);padding-left:3px}
.blocks i{height:20px;background:var(--vp-c-bg);border-left:1px solid var(--wire)}
.blocks .edge{border-left:2px solid var(--mute)}
.blocks .inside{background:var(--tint)}
.blocks .here{background:var(--sel)}
</style>
