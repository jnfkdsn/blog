<script setup>
import { computed, ref } from 'vue'
import './schedule.css'
const n=ref(32)
const h=computed(()=>Math.min(32,Math.floor((n.value-1)/16)*16))
</script>
<template>
  <figure class="ve" aria-label="固定两张完整缓存页，改变需要续写的输入长度">
    <div class="controls">
      <button v-for="s in [16,17,32,33]" :key="s" type="button" :aria-pressed="s===n" @click="n=s">{{s}} 项</button>
    </div>
    <label>已知输入 {{n}} 项，缓存中有前 32 项
      <input type="range" min="1" max="48" v-model.number="n" />
    </label>
    <div class="ruler">
      <div v-for="j in 3" :key="j">
        <div class="dim">{{(j-1)*16}}–{{j*16-1}}</div>
        <div class="strip" aria-hidden="true">
          <span v-for="i in 16" :key="i" style="flex:1" :class="(j-1)*16+i<=h?'history':(j-1)*16+i<n?'solid':(j-1)*16+i===n?'accent':''"></span>
        </div>
      </div>
    </div>
    <div class="subtitle" aria-live="polite"><b class="label">跳过 {{h}} 项</b><b class="focus">输入 {{n-h}} 行</b><b class="extra">取位置 {{n-1}} 预测</b></div>
    <figcaption>绿色可跳过，蓝色和橙色都要计算，灰色在输入以外。{{n===32||n===33?'这个长度在实测中出现。':'此处按同一规则推算。'}}</figcaption>
  </figure>
</template>
<style scoped>
.ruler {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;}
.ruler .strip {gap:1px;}
</style>
